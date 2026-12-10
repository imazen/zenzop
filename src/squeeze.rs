//! The squeeze functions do enhanced LZ77 compression by optimal parsing with a
//! cost model, rather than greedily choosing the longest length or using a single
//! step of lazy matching like regular implementations.
//!
//! Since the cost model is based on the Huffman tree that can only be calculated
//! after the LZ77 data is generated, there is a chicken and egg problem, and
//! multiple runs are done with updated cost models to converge to a better
//! solution.

use alloc::vec::Vec;
use core::cmp;

#[cfg(feature = "std")]
use log::{debug, trace};

use enough::{Stop, StopReason};

use crate::{
    cache::Cache,
    deflate::{
        calculate_block_cost_from_frequencies, calculate_block_size_dynamic_with_scratch,
        optimize_huffman_for_rle,
    },
    hash::ZopfliHash,
    katajainen::{HuffmanScratch, length_limited_code_lengths_into},
    lz77::{
        LitLen, Lz77Store, STOP_POS_STRIDE, STOP_WARMUP_STRIDE, STOP_WORK_BUDGET,
        find_longest_match_stop,
    },
    symbols::{
        get_dist_extra_bits, get_dist_symbol, get_dist_symbol_extra_bits, get_length_extra_bits,
        get_length_symbol, get_length_symbol_extra_bits,
    },
    util::{ZOPFLI_MAX_MATCH, ZOPFLI_NUM_D, ZOPFLI_NUM_LL, ZOPFLI_WINDOW_MASK, ZOPFLI_WINDOW_SIZE},
};

#[cfg(not(feature = "std"))]
#[allow(unused_imports)] // False-positive
use crate::math::F64MathExt;

/// Cost model which should exactly match fixed tree.
fn get_cost_fixed(litlen: usize, dist: u16) -> f64 {
    let result = if dist == 0 {
        if litlen <= 143 { 8 } else { 9 }
    } else {
        let dbits = get_dist_extra_bits(dist);
        let lbits = get_length_extra_bits(litlen);
        let lsym = get_length_symbol(litlen);
        // Every dist symbol has length 5.
        7 + u32::from(lsym > 279) + 5 + dbits + lbits
    };
    f64::from(result)
}

/// Precomputed cost lookup tables for the stat-based cost model.
/// Keeps full f64 precision (matching upstream Zopfli) while eliminating
/// per-symbol symbol-lookup and conversion overhead in the inner DP loop.
struct CostModel {
    /// Cost of literal byte i (entropy only).
    ll_literal: [f64; 256],
    /// Cost of match length i (entropy + extra bits). Only indices 3..=258 are valid.
    ll_length: [f64; ZOPFLI_MAX_MATCH + 1],
    /// Cost of distance symbol d (entropy + extra bits).
    d_cost: [f64; ZOPFLI_NUM_D],
}

impl CostModel {
    fn from_stats(stats: &SymbolStats) -> Self {
        let mut ll_literal = [0.0f64; 256];
        ll_literal.copy_from_slice(&stats.ll_symbols[..256]);

        let mut ll_length = [0.0f64; ZOPFLI_MAX_MATCH + 1];
        for (i, cost) in ll_length.iter_mut().enumerate().skip(3) {
            let lsym = get_length_symbol(i);
            *cost = stats.ll_symbols[lsym] + f64::from(get_length_symbol_extra_bits(lsym));
        }

        let mut d_cost = [0.0f64; ZOPFLI_NUM_D];
        // Only 30 of 32 dist symbols are used in DEFLATE
        for (dsym, cost) in d_cost.iter_mut().enumerate().take(30) {
            *cost = stats.d_symbols[dsym] + f64::from(get_dist_symbol_extra_bits(dsym));
        }

        Self {
            ll_literal,
            ll_length,
            d_cost,
        }
    }

    #[inline(always)]
    fn cost(&self, litlen: usize, dist: u16) -> f64 {
        if dist == 0 {
            self.ll_literal[litlen]
        } else {
            self.ll_length[litlen] + self.d_cost[get_dist_symbol(dist) as usize]
        }
    }
}

#[derive(Default)]
struct RanState {
    m_w: u32,
    m_z: u32,
}

impl RanState {
    const fn new() -> Self {
        Self { m_w: 1, m_z: 2 }
    }

    /// Get random number: "Multiply-With-Carry" generator of G. Marsaglia
    fn random_marsaglia(&mut self) -> u32 {
        self.m_z = 36969 * (self.m_z & 65535) + (self.m_z >> 16);
        self.m_w = 18000 * (self.m_w & 65535) + (self.m_w >> 16);
        (self.m_z << 16).wrapping_add(self.m_w) // 32-bit result.
    }
}

#[derive(Copy, Clone)]
struct SymbolStats {
    /* The literal and length symbols. */
    litlens: [usize; ZOPFLI_NUM_LL],
    /* The 32 unique dist symbols, not the 32768 possible dists. */
    dists: [usize; ZOPFLI_NUM_D],

    /* Length of each lit/len symbol in bits. */
    ll_symbols: [f64; ZOPFLI_NUM_LL],
    /* Length of each dist symbol in bits. */
    d_symbols: [f64; ZOPFLI_NUM_D],
}

impl Default for SymbolStats {
    fn default() -> Self {
        Self {
            litlens: [0; ZOPFLI_NUM_LL],
            dists: [0; ZOPFLI_NUM_D],
            ll_symbols: [0.0; ZOPFLI_NUM_LL],
            d_symbols: [0.0; ZOPFLI_NUM_D],
        }
    }
}

impl SymbolStats {
    fn randomize_stat_freqs(&mut self, state: &mut RanState) {
        fn randomize_freqs(freqs: &mut [usize], state: &mut RanState) {
            let n = freqs.len();
            let mut i = 0;
            let end = n;

            while i < end {
                if (state.random_marsaglia() >> 4).is_multiple_of(3) {
                    let index = state.random_marsaglia() as usize % n;
                    freqs[i] = freqs[index];
                }
                i += 1;
            }
        }
        randomize_freqs(&mut self.litlens, state);
        randomize_freqs(&mut self.dists, state);
        self.litlens[256] = 1; // End symbol.
    }

    /// Calculates the entropy of each symbol, based on the counts of each symbol. The
    /// result is similar to the result of `length_limited_code_lengths`, but with the
    /// actual theoretical bit lengths according to the entropy. Since the resulting
    /// values are fractional, they cannot be used to encode the tree specified by
    /// DEFLATE.
    fn calculate_entropy(&mut self) {
        fn calculate_and_store_entropy(count: &[usize], bitlengths: &mut [f64]) {
            let n = count.len();

            let sum = count.iter().sum();

            let log2sum = (if sum == 0 { n } else { sum } as f64).log2();

            for i in 0..n {
                // When the count of the symbol is 0, but its cost is requested anyway, it
                // means the symbol will appear at least once anyway, so give it the cost as if
                // its count is 1.
                if count[i] == 0 {
                    bitlengths[i] = log2sum;
                } else {
                    bitlengths[i] = log2sum - (count[i] as f64).log2();
                }
            }
        }

        calculate_and_store_entropy(&self.litlens, &mut self.ll_symbols);
        calculate_and_store_entropy(&self.dists, &mut self.d_symbols);
    }

    /// Appends the symbol statistics from the store.
    fn get_statistics(&mut self, store: &Lz77Store) {
        for &litlen in &store.litlens {
            match litlen {
                LitLen::Literal(lit) => self.litlens[lit as usize] += 1,
                LitLen::LengthDist(len, dist) => {
                    self.litlens[get_length_symbol(len as usize)] += 1;
                    self.dists[get_dist_symbol(dist) as usize] += 1;
                }
            }
        }
        self.litlens[256] = 1; /* End symbol. */

        self.calculate_entropy();
    }

    fn clear_freqs(&mut self) {
        self.litlens = [0; ZOPFLI_NUM_LL];
        self.dists = [0; ZOPFLI_NUM_D];
    }

    /// Set frequencies from pre-computed counts and calculate entropy.
    /// Avoids iterating the store when frequencies are already known.
    fn set_frequencies(
        &mut self,
        ll_counts: &[usize; ZOPFLI_NUM_LL],
        d_counts: &[usize; ZOPFLI_NUM_D],
    ) {
        self.litlens = *ll_counts;
        self.dists = *d_counts;
        self.litlens[256] = 1; // End symbol
        self.calculate_entropy();
    }

    /// Apply RLE smoothing to a copy of beststats frequencies, build Huffman
    /// code lengths, and set the symbol costs to those integer bit lengths.
    /// This "grounds truth" the cost model to match actual Huffman encoding,
    /// which is more accurate than entropy-based costs.
    fn calculate_huffman_costs(&mut self, beststats: &SymbolStats, scratch: &mut HuffmanScratch) {
        // Clone frequency counts and apply RLE smoothing
        let mut ll_counts = beststats.litlens;
        let mut d_counts = beststats.dists;
        optimize_huffman_for_rle(&mut ll_counts);
        optimize_huffman_for_rle(&mut d_counts);

        // Build Huffman code lengths from smoothed counts
        let mut ll_lengths = [0u32; ZOPFLI_NUM_LL];
        let mut d_lengths = [0u32; ZOPFLI_NUM_D];
        length_limited_code_lengths_into(&ll_counts, 15, scratch, &mut ll_lengths);
        length_limited_code_lengths_into(&d_counts, 15, scratch, &mut d_lengths);

        // Set symbol costs to integer code lengths
        for (i, &len) in ll_lengths.iter().enumerate() {
            self.ll_symbols[i] = f64::from(if len == 0 { 15 } else { len });
        }
        for (i, &len) in d_lengths.iter().enumerate() {
            self.d_symbols[i] = f64::from(if len == 0 { 15 } else { len });
        }
    }
}

fn add_weighed_stat_freqs(
    stats1: &SymbolStats,
    w1: f64,
    stats2: &SymbolStats,
    w2: f64,
) -> SymbolStats {
    let mut result = SymbolStats::default();

    for i in 0..ZOPFLI_NUM_LL {
        result.litlens[i] =
            (stats1.litlens[i] as f64 * w1 + stats2.litlens[i] as f64 * w2) as usize;
    }
    for i in 0..ZOPFLI_NUM_D {
        result.dists[i] = (stats1.dists[i] as f64 * w1 + stats2.dists[i] as f64 * w2) as usize;
    }
    result.litlens[256] = 1; // End symbol.
    result
}

/// Finds the minimum possible cost this cost model can return for valid length and
/// distance symbols.
fn get_cost_model_min_cost<F: Fn(usize, u16) -> f64>(costmodel: F) -> f64 {
    let mut bestlength = 0; // length that has lowest cost in the cost model
    let mut bestdist = 0; // distance that has lowest cost in the cost model

    // Table of distances that have a different distance symbol in the deflate
    // specification. Each value is the first distance that has a new symbol. Only
    // different symbols affect the cost model so only these need to be checked.
    // See RFC 1951 section 3.2.5. Compressed blocks (length and distance codes).

    const DSYMBOLS: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];

    let mut mincost = f64::INFINITY;
    for i in 3..259 {
        let c = costmodel(i, 1);
        if c < mincost {
            bestlength = i;
            mincost = c;
        }
    }

    mincost = f64::INFINITY;
    for dsym in DSYMBOLS {
        let c = costmodel(3, dsym);
        if c < mincost {
            bestdist = dsym;
            mincost = c;
        }
    }
    costmodel(bestlength, bestdist)
}

/// Performs the forward pass for "squeeze". Gets the most optimal length to reach
/// every byte from a previous byte, using cost calculations.
/// `s`: the `ZopfliBlockState`
/// `in_data`: the input data array
/// `instart`: where to start
/// `inend`: where to stop (not inclusive)
/// `costmodel`: function to calculate the cost of some lit/len/dist pair.
/// `length_array`: output array of size `(inend - instart)` which will receive the best
///     length to reach this byte from a previous byte.
/// returns the cost that was, according to the `costmodel`, needed to get to the end.
#[allow(clippy::too_many_arguments)] // Not feasible to refactor in a more readable way
fn get_best_lengths<F: Fn(usize, u16) -> f64, C: Cache>(
    lmc: &mut C,
    in_data: &[u8],
    instart: usize,
    inend: usize,
    costmodel: F,
    h: &mut ZopfliHash,
    costs: &mut Vec<f32>,
    length_array: &mut Vec<u16>,
    dist_array: &mut Vec<u16>,
    sublen: &mut Vec<u16>,
    mut skip_starts: Option<&mut Vec<usize>>,
    skip_hash: bool,
    stop: &dyn Stop,
) -> Result<f64, StopReason> {
    // Best cost to get here so far.
    let blocksize = inend - instart;
    length_array.clear();
    length_array.resize(blocksize + 1, 0);
    dist_array.clear();
    dist_array.resize(blocksize + 1, 0);
    if instart == inend {
        return Ok(0.0);
    }
    // Collapse to `None` for `Unstoppable` so the strided check is a
    // discriminant test, not a vtable call.
    let stop = stop.may_stop().then_some(stop);
    // Bound the span since the caller's last poll: the previous call's DP
    // tail plus the inter-iteration cost/statistics work can accumulate
    // tens of ms before this function's own cadence begins.
    stop.check()?;
    let windowstart = instart.saturating_sub(ZOPFLI_WINDOW_SIZE);

    let arr = &in_data[..inend];
    if !skip_hash {
        // Only iteration 0 (or non-complete-cache passes) needs full hash chain
        // setup. Record long-run skip positions so cached iterations replay the
        // exact same 258-byte jumps without consulting a stale hash table.
        if let Some(starts) = skip_starts.as_deref_mut() {
            starts.clear();
        }
        h.reset();
        h.warmup(arr, windowstart, inend);
        let mut next_warmup_check = windowstart.saturating_add(STOP_WARMUP_STRIDE);
        for i in windowstart..instart {
            h.update(arr, i);
            if i >= next_warmup_check {
                stop.check()?;
                next_warmup_check = i.saturating_add(STOP_WARMUP_STRIDE);
            }
        }
    }

    costs.resize(blocksize + 1, 0.0);
    stop.check()?;
    for cost in costs.iter_mut().take(blocksize + 1).skip(1) {
        *cost = f32::INFINITY;
    }
    costs[0] = 0.0; /* Because it's the start. */

    let mut i = instart;
    let mut skip_idx = 0usize;
    let mut leng;
    let mut next_check = instart.saturating_add(STOP_POS_STRIDE);
    let mut work = 0usize;
    sublen.resize(ZOPFLI_MAX_MATCH + 1, 0);
    let mincost = get_cost_model_min_cost(&costmodel);
    while i < inend {
        if i >= next_check {
            stop.check()?;
            next_check = i.saturating_add(STOP_POS_STRIDE);
        }
        let mut j = i - instart; // Index in the costs array and length_array.
        if skip_hash {
            // Replay the exact long-repetition 258-byte jumps recorded on the
            // uncached pass; those skipped positions were never stored in `lmc`.
            if skip_starts
                .as_deref()
                .and_then(|s| s.get(skip_idx).copied())
                == Some(i)
            {
                skip_idx += 1;
                let symbolcost = costmodel(ZOPFLI_MAX_MATCH, 1);
                for _ in 0..ZOPFLI_MAX_MATCH {
                    costs[j + ZOPFLI_MAX_MATCH] = costs[j] + symbolcost as f32;
                    length_array[j + ZOPFLI_MAX_MATCH] = ZOPFLI_MAX_MATCH as u16;
                    dist_array[j + ZOPFLI_MAX_MATCH] = 1;
                    i += 1;
                    j += 1;
                }
            }
        } else {
            h.update(arr, i);

            // If we're in a long repetition of the same character and have more than
            // ZOPFLI_MAX_MATCH characters before and after our position.
            if h.same[i & ZOPFLI_WINDOW_MASK] > ZOPFLI_MAX_MATCH as u16 * 2
                && i > instart + ZOPFLI_MAX_MATCH + 1
                && i + ZOPFLI_MAX_MATCH * 2 + 1 < inend
                && h.same[(i - ZOPFLI_MAX_MATCH) & ZOPFLI_WINDOW_MASK] > ZOPFLI_MAX_MATCH as u16
            {
                if let Some(starts) = skip_starts.as_deref_mut() {
                    starts.push(i);
                }
                let symbolcost = costmodel(ZOPFLI_MAX_MATCH, 1);
                // Set the length to reach each one to ZOPFLI_MAX_MATCH, and the cost to
                // the cost corresponding to that length. Doing this, we skip
                // ZOPFLI_MAX_MATCH values to avoid calling ZopfliFindLongestMatch.

                for _ in 0..ZOPFLI_MAX_MATCH {
                    costs[j + ZOPFLI_MAX_MATCH] = costs[j] + symbolcost as f32;
                    length_array[j + ZOPFLI_MAX_MATCH] = ZOPFLI_MAX_MATCH as u16;
                    dist_array[j + ZOPFLI_MAX_MATCH] = 1;
                    i += 1;
                    j += 1;
                    h.update(arr, i);
                }
            }
        }

        let (longest_match, steps) = find_longest_match_stop(
            lmc,
            h,
            arr,
            i,
            inend,
            instart,
            ZOPFLI_MAX_MATCH,
            &mut Some(sublen.as_mut_slice()),
            stop,
        )?;
        debug_assert!(
            !skip_hash || longest_match.from_cache || inend - i < crate::util::ZOPFLI_MIN_MATCH,
            "cached iteration missed MatchCache and queried stale ZopfliHash at pos {i}"
        );
        work += steps;
        if work >= STOP_WORK_BUDGET {
            stop.check()?;
            work = 0;
        }
        leng = longest_match.length;

        // Literal.
        if i < inend {
            let new_cost = costmodel(arr[i] as usize, 0) + f64::from(costs[j]);
            debug_assert!(new_cost >= 0.0);
            if new_cost < f64::from(costs[j + 1]) {
                costs[j + 1] = new_cost as f32;
                length_array[j + 1] = 1;
                dist_array[j + 1] = 0;
            }
        }
        // Lengths.
        let kend = cmp::min(leng as usize, inend - i);
        let mincostaddcostj = mincost + f64::from(costs[j]);

        for (k, &sublength) in sublen.iter().enumerate().take(kend + 1).skip(3) {
            // Calling the cost model is expensive, avoid this if we are already at
            // the minimum possible cost that it can return.
            if f64::from(costs[j + k]) <= mincostaddcostj {
                continue;
            }

            let new_cost = costmodel(k, sublength) + f64::from(costs[j]);
            debug_assert!(new_cost >= 0.0);
            if new_cost < f64::from(costs[j + k]) {
                debug_assert!(k <= ZOPFLI_MAX_MATCH);
                costs[j + k] = new_cost as f32;
                length_array[j + k] = k as u16;
                dist_array[j + k] = sublength;
            }
        }
        i += 1;
    }

    debug_assert!(costs[blocksize] >= 0.0);
    Ok(f64::from(costs[blocksize]))
}

/// Calculates the optimal path of lz77 lengths to use, from the calculated
/// `length_array` and `dist_array`. Returns (length, dist) pairs in reverse order
/// (from end to start).
fn trace(size: usize, length_array: &[u16], dist_array: &[u16], path: &mut Vec<(u16, u16)>) {
    path.clear();
    if size == 0 {
        return;
    }
    let mut index = size;

    while index > 0 {
        let lai = length_array[index];
        let dai = dist_array[index];
        let laiu = lai as usize;
        path.push((lai, dai));
        debug_assert!(laiu <= index);
        debug_assert!(laiu <= ZOPFLI_MAX_MATCH);
        debug_assert_ne!(lai, 0);
        index -= laiu;
    }
}

/// Compute symbol frequencies directly from a trace path, without building an Lz77Store.
/// The path is in reverse order (end to start). Returns (ll_counts, d_counts).
fn compute_frequencies_from_path(
    in_data: &[u8],
    instart: usize,
    path: &[(u16, u16)],
) -> ([usize; ZOPFLI_NUM_LL], [usize; ZOPFLI_NUM_D]) {
    let mut ll_counts = [0usize; ZOPFLI_NUM_LL];
    let mut d_counts = [0usize; ZOPFLI_NUM_D];
    let mut pos = instart;
    for &(length, dist) in path.iter().rev() {
        if length >= 3 {
            ll_counts[get_length_symbol(length as usize)] += 1;
            d_counts[get_dist_symbol(dist) as usize] += 1;
        } else {
            ll_counts[in_data[pos] as usize] += 1;
        }
        pos += length as usize;
    }
    ll_counts[256] = 1; // End symbol
    (ll_counts, d_counts)
}

/// Does a single run for `lz77_optimal`. For good compression, repeated runs
/// with updated statistics should be performed.
/// `s`: the block state
/// `in_data`: the input data array
/// `instart`: where to start
/// `inend`: where to stop (not inclusive)
/// `length_array`: array of size `(inend - instart)` used to store lengths
/// `costmodel`: function to use as the cost model for this squeeze run
/// `store`: place to output the LZ77 data
/// returns the cost that was, according to the `costmodel`, needed to get to the end.
///     This is not the actual cost.
#[allow(clippy::too_many_arguments)] // Not feasible to refactor in a more readable way
fn lz77_optimal_run<F: Fn(usize, u16) -> f64, C: Cache>(
    lmc: &mut C,
    in_data: &[u8],
    instart: usize,
    inend: usize,
    costmodel: F,
    store: &mut Lz77Store,
    h: &mut ZopfliHash,
    costs: &mut Vec<f32>,
    length_array: &mut Vec<u16>,
    dist_array: &mut Vec<u16>,
    sublen: &mut Vec<u16>,
    path_buf: &mut Vec<(u16, u16)>,
    skip_hash: bool,
    stop: &dyn Stop,
) -> Result<(), StopReason> {
    let cost = get_best_lengths(
        lmc,
        in_data,
        instart,
        inend,
        costmodel,
        h,
        costs,
        length_array,
        dist_array,
        sublen,
        None,
        skip_hash,
        stop,
    )?;
    trace(inend - instart, length_array, dist_array, path_buf);
    store.store_from_path(in_data, instart, path_buf);
    debug_assert!(cost < f64::INFINITY);
    Ok(())
}

/// Does the same as `lz77_optimal`, but optimized for the fixed tree of the
/// deflate standard.
/// The fixed tree never gives the best compression. But this gives the best
/// possible LZ77 encoding possible with the fixed tree.
/// This does not create or output any fixed tree, only LZ77 data optimized for
/// using with a fixed tree.
/// If `instart` is larger than `0`, it uses values before `instart` as starting
/// dictionary.
pub fn lz77_optimal_fixed<C: Cache>(
    lmc: &mut C,
    in_data: &[u8],
    instart: usize,
    inend: usize,
    store: &mut Lz77Store,
    stop: &dyn Stop,
) -> Result<bool, StopReason> {
    let mut costs = Vec::with_capacity(inend - instart);
    let mut length_array = Vec::new();
    let mut dist_array = Vec::new();
    let mut sublen = Vec::new();
    let mut path_buf = Vec::new();
    match lz77_optimal_run(
        lmc,
        in_data,
        instart,
        inend,
        get_cost_fixed,
        store,
        &mut ZopfliHash::new(),
        &mut costs,
        &mut length_array,
        &mut dist_array,
        &mut sublen,
        &mut path_buf,
        false,
        stop,
    ) {
        Ok(()) => Ok(true),
        Err(StopReason::Cancelled) => Err(StopReason::Cancelled),
        Err(_) => {
            // The interrupted DP has not emitted a path. Complete this fixed
            // block with a valid greedy parse, including its literal fallback.
            store.greedy(lmc, in_data, instart, inend, stop)?;
            Ok(false)
        }
    }
}

pub(super) struct OptimalParses {
    pub best: Lz77Store,
    pub standard: Option<Lz77Store>,
    pub fully_optimized: bool,
}

/// Calculates lit/len and dist pairs for given data.
/// If `instart` is larger than 0, it uses values before `instart` as starting
/// dictionary.
#[allow(clippy::too_many_arguments)]
pub fn lz77_optimal<C: Cache>(
    lmc: &mut C,
    in_data: &[u8],
    instart: usize,
    inend: usize,
    max_iterations: u64,
    max_iterations_without_improvement: u64,
    enhanced: bool,
    keep_standard: bool,
    stop: &dyn Stop,
) -> Result<OptimalParses, StopReason> {
    /* Dist to get to here with smallest cost. */
    let blocksize = inend - instart;
    let mut currentstore = Lz77Store::with_capacity(blocksize);
    let mut outputstore = Lz77Store::new();

    /* Initial run. */
    let greedy_complete = currentstore.greedy(lmc, in_data, instart, inend, stop)?;
    if !greedy_complete {
        return Ok(OptimalParses {
            best: currentstore,
            standard: None,
            fully_optimized: false,
        });
    }
    let mut stats = SymbolStats::default();
    stats.get_statistics(&currentstore);

    // Scratch buffer for Huffman code length calculation
    let mut huffman_scratch = HuffmanScratch::new();

    // Seed outputstore with the greedy result ONLY as a zero-iteration timeout
    // fallback. Start `standard_best = f64::INFINITY` (and `bestcost = f64::INFINITY`
    // in standard mode) so iteration 0 always updates outputstore/beststats,
    // matching upstream Zopfli byte-for-byte.
    outputstore.clone_from(&currentstore);
    let mut standard = keep_standard.then(|| currentstore.clone());
    let mut bestcost = if enhanced {
        calculate_block_size_dynamic_with_scratch(
            &currentstore,
            0,
            currentstore.size(),
            true,
            &mut huffman_scratch,
        )
    } else {
        f64::INFINITY
    };
    let mut standard_best = f64::INFINITY;

    let mut h = ZopfliHash::new();
    let mut costs = Vec::with_capacity(inend - instart + 1);
    let mut length_array = Vec::new();
    let mut dist_array = Vec::new();
    let mut sublen = Vec::new();
    let mut path_buf = Vec::new();
    let mut skip_starts = Vec::new();

    let mut beststats = stats;

    let mut lastcost = 0.0;
    /* Try randomizing the costs a bit once the size stabilizes. */
    let mut ran_state = RanState::new();
    let mut lastrandomstep = u64::MAX;

    let mut fully_optimized = greedy_complete;

    /* Do regular deflate, then loop multiple shortest path runs, each time using
    the statistics of the previous run. */
    /* Repeat statistics with each time the cost model from the previous stat
    run. */
    let mut current_iteration: u64 = 0;
    let mut iterations_without_improvement: u64 = 0;
    loop {
        match stop.check() {
            Ok(()) => {}
            Err(StopReason::Cancelled) => return Err(StopReason::Cancelled),
            Err(_) => {
                fully_optimized = false;
                break;
            }
        }

        let cost_model = CostModel::from_stats(&stats);
        // After the first iteration populates the match cache, skip hash chain
        // updates on subsequent iterations if the cache has complete sublen data.
        let skip_hash = current_iteration > 0 && lmc.is_sublen_complete();
        // Run DP forward pass + trace without building an Lz77Store.
        // Frequencies and block cost are computed directly from the path.
        match get_best_lengths(
            lmc,
            in_data,
            instart,
            inend,
            |a, b| cost_model.cost(a, b),
            &mut h,
            &mut costs,
            &mut length_array,
            &mut dist_array,
            &mut sublen,
            Some(&mut skip_starts),
            skip_hash,
            stop,
        ) {
            Ok(_) => {}
            Err(StopReason::Cancelled) => return Err(StopReason::Cancelled),
            Err(_) => {
                fully_optimized = false;
                break;
            }
        }
        match stop.check() {
            Ok(()) => {}
            Err(StopReason::Cancelled) => return Err(StopReason::Cancelled),
            Err(_) => {
                fully_optimized = false;
                break;
            }
        }
        trace(inend - instart, &length_array, &dist_array, &mut path_buf);
        let (ll_freq, d_freq) = compute_frequencies_from_path(in_data, instart, &path_buf);
        match stop.check() {
            Ok(()) => {}
            Err(StopReason::Cancelled) => return Err(StopReason::Cancelled),
            Err(_) => {
                fully_optimized = false;
                break;
            }
        }
        // Keep the Zopfli search trajectory. Score the same candidates with
        // the enhanced encoder when choosing the returned parse.
        let (standard_cost, cost) = calculate_block_cost_from_frequencies(
            &ll_freq,
            &d_freq,
            enhanced,
            &mut huffman_scratch,
        );

        if cost < bestcost {
            outputstore.reset();
            outputstore.store_from_path(in_data, instart, &path_buf);
            bestcost = cost;
            debug!("Iteration {current_iteration}: {cost} bit");
        } else {
            trace!("Iteration {current_iteration}: {cost} bit");
        }
        if standard_cost < standard_best {
            standard_best = standard_cost;
            if let Some(store) = &mut standard {
                store.reset();
                store.store_from_path(in_data, instart, &path_buf);
            }
            beststats = stats;
            iterations_without_improvement = 0;
        } else {
            iterations_without_improvement += 1;
            if iterations_without_improvement >= max_iterations_without_improvement {
                break;
            }
        }
        current_iteration += 1;
        if current_iteration >= max_iterations {
            // Enhanced: ultra mode — one additional pass with Huffman code-length
            // cost model derived from the best result.
            if enhanced && current_iteration > 4 {
                match stop.check() {
                    Ok(()) => {}
                    Err(StopReason::Cancelled) => return Err(StopReason::Cancelled),
                    Err(_) => {
                        fully_optimized = false;
                        break;
                    }
                }
                let mut selected_stats = SymbolStats::default();
                selected_stats.get_statistics(&outputstore);
                let mut ultra_stats = SymbolStats::default();
                ultra_stats.calculate_huffman_costs(&selected_stats, &mut huffman_scratch);
                let cost_model = CostModel::from_stats(&ultra_stats);
                match get_best_lengths(
                    lmc,
                    in_data,
                    instart,
                    inend,
                    |a, b| cost_model.cost(a, b),
                    &mut h,
                    &mut costs,
                    &mut length_array,
                    &mut dist_array,
                    &mut sublen,
                    Some(&mut skip_starts),
                    lmc.is_sublen_complete(),
                    stop,
                ) {
                    Ok(_) => {}
                    Err(StopReason::Cancelled) => return Err(StopReason::Cancelled),
                    Err(_) => {
                        fully_optimized = false;
                        break;
                    }
                }
                match stop.check() {
                    Ok(()) => {}
                    Err(StopReason::Cancelled) => return Err(StopReason::Cancelled),
                    Err(_) => {
                        fully_optimized = false;
                        break;
                    }
                }
                trace(inend - instart, &length_array, &dist_array, &mut path_buf);
                let (ultra_ll, ultra_d) =
                    compute_frequencies_from_path(in_data, instart, &path_buf);
                match stop.check() {
                    Ok(()) => {}
                    Err(StopReason::Cancelled) => return Err(StopReason::Cancelled),
                    Err(_) => {
                        fully_optimized = false;
                        break;
                    }
                }
                let (_, ultra_cost) = calculate_block_cost_from_frequencies(
                    &ultra_ll,
                    &ultra_d,
                    enhanced,
                    &mut huffman_scratch,
                );
                if ultra_cost < bestcost {
                    outputstore.reset();
                    outputstore.store_from_path(in_data, instart, &path_buf);
                    #[allow(unused_assignments)]
                    {
                        bestcost = ultra_cost;
                    }
                    debug!("Ultra pass: {ultra_cost} bit");
                }
            }
            break;
        }
        let laststats = stats;
        stats.clear_freqs();
        stats.set_frequencies(&ll_freq, &d_freq);

        if lastrandomstep != u64::MAX {
            /* This makes it converge slower but better. Do it only once the
            randomness kicks in so that if the user does few iterations, it gives a
            better result sooner. */
            stats = add_weighed_stat_freqs(&stats, 1.0, &laststats, 0.5);
            stats.calculate_entropy();
        }
        if current_iteration > 5 && (standard_cost - lastcost).abs() < f64::EPSILON {
            stats = beststats;
            stats.randomize_stat_freqs(&mut ran_state);
            stats.calculate_entropy();
            lastrandomstep = current_iteration;
        }
        lastcost = standard_cost;
    }
    Ok(OptimalParses {
        best: outputstore,
        standard,
        fully_optimized,
    })
}
