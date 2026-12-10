use alloc::vec::Vec;

use enough::{Stop, StopReason};

#[cfg(feature = "std")]
use log::{debug, log_enabled};

use crate::{
    cache::NoCache,
    deflate::{calculate_block_cost_from_frequencies, calculate_fixed_block_size_from_frequencies},
    katajainen::HuffmanScratch,
    lz77::{LitLen, Lz77Store},
    symbols::{get_dist_symbol, get_length_symbol},
    util::{ZOPFLI_NUM_D, ZOPFLI_NUM_LL},
};

const SPLIT_CHUNK: usize = 64;

/// Precomputed symbol arrays and chunked prefix-sum histograms for O(CHUNK)
/// exact range queries during block splitting (bit-exact with
/// `Lz77Store::get_histogram`, avoiding O(len) scans on sub-864-item blocks).
struct SplitHistograms {
    ll_sym: Vec<u16>,
    d_sym: Vec<u16>,
    byte_pos: Vec<usize>,
    ll_prefix: Vec<u32>,
    d_prefix: Vec<u32>,
}

impl SplitHistograms {
    fn build(store: &Lz77Store, stop: Option<&dyn Stop>) -> Result<Self, StopReason> {
        const NO_DIST: u16 = u16::MAX;
        let n = store.size();
        let mut ll_sym = Vec::with_capacity(n);
        let mut d_sym = Vec::with_capacity(n);
        let mut byte_pos = Vec::with_capacity(n + 1);
        byte_pos.push(0);
        let mut total_bytes = 0usize;

        for batch in store.litlens.chunks(1 << 18) {
            stop.check()?;
            for &litlen in batch {
                match litlen {
                    LitLen::Literal(lit) => {
                        ll_sym.push(lit);
                        d_sym.push(NO_DIST);
                    }
                    LitLen::LengthDist(len, dist) => {
                        ll_sym.push(get_length_symbol(len as usize) as u16);
                        d_sym.push(get_dist_symbol(dist));
                    }
                }
                total_bytes += litlen.size();
                byte_pos.push(total_bytes);
            }
        }

        let num_chunks = n / SPLIT_CHUNK + 1;
        let mut ll_prefix = vec![0u32; (num_chunks + 1) * ZOPFLI_NUM_LL];
        let mut d_prefix = vec![0u32; (num_chunks + 1) * ZOPFLI_NUM_D];
        let mut ll_running = [0u32; ZOPFLI_NUM_LL];
        let mut d_running = [0u32; ZOPFLI_NUM_D];

        for c in 0..num_chunks {
            if c & 1023 == 0 {
                stop.check()?;
            }
            let start = c * SPLIT_CHUNK;
            let end = (start + SPLIT_CHUNK).min(n);
            for i in start..end {
                ll_running[ll_sym[i] as usize] += 1;
                if d_sym[i] != NO_DIST {
                    d_running[d_sym[i] as usize] += 1;
                }
            }
            let offset_ll = (c + 1) * ZOPFLI_NUM_LL;
            ll_prefix[offset_ll..offset_ll + ZOPFLI_NUM_LL].copy_from_slice(&ll_running);
            let offset_d = (c + 1) * ZOPFLI_NUM_D;
            d_prefix[offset_d..offset_d + ZOPFLI_NUM_D].copy_from_slice(&d_running);
        }

        Ok(Self {
            ll_sym,
            d_sym,
            byte_pos,
            ll_prefix,
            d_prefix,
        })
    }

    fn histogram(
        &self,
        lstart: usize,
        lend: usize,
        ll_counts: &mut [usize; ZOPFLI_NUM_LL],
        d_counts: &mut [usize; ZOPFLI_NUM_D],
    ) {
        const NO_DIST: u16 = u16::MAX;
        ll_counts.fill(0);
        d_counts.fill(0);

        let chunk_start = lstart.div_ceil(SPLIT_CHUNK);
        let chunk_end = lend / SPLIT_CHUNK;

        if chunk_start <= chunk_end {
            let cs = chunk_start * ZOPFLI_NUM_LL;
            let ce = chunk_end * ZOPFLI_NUM_LL;
            for s in 0..ZOPFLI_NUM_LL {
                ll_counts[s] = (self.ll_prefix[ce + s] - self.ll_prefix[cs + s]) as usize;
            }
            let ds = chunk_start * ZOPFLI_NUM_D;
            let de = chunk_end * ZOPFLI_NUM_D;
            for s in 0..ZOPFLI_NUM_D {
                d_counts[s] = (self.d_prefix[de + s] - self.d_prefix[ds + s]) as usize;
            }

            for i in lstart..(chunk_start * SPLIT_CHUNK).min(lend) {
                ll_counts[self.ll_sym[i] as usize] += 1;
                let d = self.d_sym[i];
                if d != NO_DIST {
                    d_counts[d as usize] += 1;
                }
            }
            for i in (chunk_end * SPLIT_CHUNK)..lend {
                ll_counts[self.ll_sym[i] as usize] += 1;
                let d = self.d_sym[i];
                if d != NO_DIST {
                    d_counts[d as usize] += 1;
                }
            }
        } else {
            for i in lstart..lend {
                ll_counts[self.ll_sym[i] as usize] += 1;
                let d = self.d_sym[i];
                if d != NO_DIST {
                    d_counts[d as usize] += 1;
                }
            }
        }

        ll_counts[256] = 1; // End symbol.
    }

    fn estimate_cost(
        &self,
        lstart: usize,
        lend: usize,
        ll_counts: &mut [usize; ZOPFLI_NUM_LL],
        d_counts: &mut [usize; ZOPFLI_NUM_D],
        scratch: &mut HuffmanScratch,
    ) -> f64 {
        let length = self.byte_pos[lend] - self.byte_pos[lstart];
        let rem = length % 65535;
        let blocks = length / 65535 + usize::from(rem > 0);
        let uncompressedcost = (blocks * 5 * 8 + length * 8) as f64;

        self.histogram(lstart, lend, ll_counts, d_counts);
        let fixedcost = if self.ll_sym.len() > 1000 {
            uncompressedcost
        } else {
            calculate_fixed_block_size_from_frequencies(ll_counts, d_counts)
        };
        let dyncost = calculate_block_cost_from_frequencies(ll_counts, d_counts, false, scratch).0;
        uncompressedcost.min(fixedcost).min(dyncost)
    }
}

/// Finds minimum of function `f(i)` where `i` is of type `usize`, `f(i)` is of type
/// `f64`, `i` is in range `start-end` (excluding `end`).
/// Returns the index to the minimum and the minimum value.
fn find_minimum<F: FnMut(usize) -> f64>(
    mut f: F,
    start: usize,
    end: usize,
    stop: Option<&dyn Stop>,
) -> Result<(usize, f64), StopReason> {
    if end - start < 1024 {
        let mut best = f64::INFINITY;
        let mut result = start;
        for (n, i) in (start..end).enumerate() {
            if n & 15 == 0 {
                stop.check()?;
            }
            let v = f(i);
            if v < best {
                best = v;
                result = i;
            }
        }
        Ok((result, best))
    } else {
        /* Try to find minimum faster by recursively checking multiple points. */
        let mut start = start;
        let mut end = end;
        const NUM: usize = 9; /* Good value: 9. ?!?!?!?! */
        let mut p = [0; NUM];
        let mut vp = [0.0; NUM];
        let mut lastbest = f64::INFINITY;
        let mut pos = start;

        while end - start > NUM {
            let mut besti = 0;
            let mut best = f64::INFINITY;
            let multiplier = (end - start) / (NUM + 1);
            for i in 0..NUM {
                stop.check()?;
                p[i] = start + (i + 1) * multiplier;
                vp[i] = f(p[i]);
                if vp[i] < best {
                    best = vp[i];
                    besti = i;
                }
            }
            if best > lastbest {
                break;
            }

            start = if besti == 0 { start } else { p[besti - 1] };
            end = if besti == NUM - 1 { end } else { p[besti + 1] };

            pos = p[besti];
            lastbest = best;
        }
        Ok((pos, lastbest))
    }
}

/// Finds next block to try to split, the largest of the available ones.
/// The largest is chosen to make sure that if only a limited amount of blocks is
/// requested, their sizes are spread evenly.
/// lz77size: the size of the LL77 data, which is the size of the done array here.
/// done: array indicating which blocks starting at that position are no longer
///     splittable (splitting them increases rather than decreases cost).
/// splitpoints: the splitpoints found so far.
/// npoints: the amount of splitpoints found so far.
/// lstart: output variable, giving start of block.
/// lend: output variable, giving end of block.
/// returns 1 if a block was found, 0 if no block found (all are done).
fn find_largest_splittable_block(
    lz77size: usize,
    done: &[u8],
    splitpoints: &[usize],
) -> Option<(usize, usize)> {
    let mut longest = 0;
    let mut found = None;

    let mut last = 0;

    for &item in splitpoints {
        if done[last] == 0 && item - last > longest {
            found = Some((last, item));
            longest = item - last;
        }
        last = item;
    }

    let end = lz77size - 1;
    if done[last] == 0 && end - last > longest {
        found = Some((last, end));
    }

    found
}

/// Prints the block split points as decimal and hex values in the terminal.
#[inline]
fn print_block_split_points(lz77: &Lz77Store, lz77splitpoints: &[usize]) {
    if !log_enabled!(log::Level::Debug) {
        return;
    }

    let nlz77points = lz77splitpoints.len();
    let mut splitpoints = Vec::with_capacity(nlz77points);

    /* The input is given as lz77 indices, but we want to see the uncompressed
    index values. */
    let mut pos = 0;
    if nlz77points > 0 {
        for (i, item) in lz77.litlens.iter().enumerate() {
            let length = item.size();
            if lz77splitpoints[splitpoints.len()] == i {
                splitpoints.push(pos);
                if splitpoints.len() == nlz77points {
                    break;
                }
            }
            pos += length;
        }
    }
    debug_assert_eq!(splitpoints.len(), nlz77points);

    debug!(
        "block split points: {} (hex: {})",
        splitpoints
            .iter()
            .map(|&sp| format!("{sp}"))
            .collect::<Vec<_>>()
            .join(" "),
        splitpoints
            .iter()
            .map(|&sp| format!("{sp:x}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
}

/// Does blocksplitting on LZ77 data.
/// The output splitpoints are indices in the LZ77 data.
/// maxblocks: set a limit to the amount of blocks. Set to 0 to mean no limit.
pub fn blocksplit_lz77(
    lz77: &Lz77Store,
    maxblocks: u16,
    splitpoints: &mut Vec<usize>,
    stop: &dyn Stop,
) -> Result<(), StopReason> {
    if lz77.size() < 10 {
        return Ok(()); /* This code fails on tiny files. */
    }

    let stop_opt = stop.may_stop().then_some(stop);
    let histograms = match SplitHistograms::build(lz77, stop_opt) {
        Ok(h) => h,
        Err(StopReason::Cancelled) => return Err(StopReason::Cancelled),
        Err(_) => return Ok(()),
    };

    let mut numblocks = 1u32;
    let mut done = vec![0; lz77.size()];
    let mut lstart = 0;
    let mut lend = lz77.size();
    let mut scratch = HuffmanScratch::new();
    let mut ll_counts = [0usize; ZOPFLI_NUM_LL];
    let mut d_counts = [0usize; ZOPFLI_NUM_D];

    // `maxblocks == 0` means "no limit" (matches upstream Zopfli and the
    // documented contract): keep splitting until `find_largest_splittable_block`
    // reports no further beneficial split. The inner `is_finished` break below
    // guarantees termination. (Previously `maxblocks != 0 &&` inverted this so
    // `0` produced *no* splitting; non-zero `maxblocks` is unaffected.)
    while maxblocks == 0 || numblocks < u32::from(maxblocks) {
        match stop_opt.check() {
            Ok(()) => {}
            Err(StopReason::Cancelled) => return Err(StopReason::Cancelled),
            Err(_) => break,
        }
        debug_assert!(lstart < lend);
        let (llpos, splitcost) = match find_minimum(
            |i| {
                histograms.estimate_cost(lstart, i, &mut ll_counts, &mut d_counts, &mut scratch)
                    + histograms.estimate_cost(i, lend, &mut ll_counts, &mut d_counts, &mut scratch)
            },
            lstart + 1,
            lend,
            stop_opt,
        ) {
            Ok(v) => v,
            Err(StopReason::Cancelled) => return Err(StopReason::Cancelled),
            Err(_) => break,
        };

        debug_assert!(llpos > lstart);
        debug_assert!(llpos < lend);

        let origcost =
            histograms.estimate_cost(lstart, lend, &mut ll_counts, &mut d_counts, &mut scratch);

        if splitcost > origcost || llpos == lstart + 1 || llpos == lend {
            done[lstart] = 1;
        } else {
            splitpoints.push(llpos);
            splitpoints.sort_unstable();
            numblocks += 1;
        }

        // If `find_largest_splittable_block` returns `None`, no further split will
        // likely reduce compression.
        let is_finished = find_largest_splittable_block(lz77.size(), &done, splitpoints)
            .is_none_or(|(start, end)| {
                lstart = start;
                lend = end;
                lend - lstart < 10
            });

        if is_finished {
            break;
        }
    }

    print_block_split_points(lz77, splitpoints);
    Ok(())
}

/// Does blocksplitting on uncompressed data.
/// The output splitpoints are indices in the uncompressed bytes.
///
/// options: general program options.
/// in: uncompressed input data
/// instart: where to start splitting
/// inend: where to end splitting (not inclusive)
/// maxblocks: maximum amount of blocks to split into, or 0 for no limit
/// splitpoints: dynamic array to put the resulting split point coordinates into.
///   The coordinates are indices in the input array.
/// npoints: pointer to amount of splitpoints, for the dynamic array. The amount of
///   blocks is the amount of splitpoitns + 1.
pub fn blocksplit(
    in_data: &[u8],
    instart: usize,
    inend: usize,
    maxblocks: u16,
    splitpoints: &mut Vec<usize>,
    stop: &dyn Stop,
) -> Result<(), StopReason> {
    splitpoints.clear();
    let mut store = Lz77Store::with_capacity(inend - instart);

    /* Unintuitively, Using a simple LZ77 method here instead of lz77_optimal
    results in better blocks. */
    {
        store.greedy(&mut NoCache, in_data, instart, inend, stop)?;
    }

    let mut lz77splitpoints = Vec::with_capacity(maxblocks as usize);
    blocksplit_lz77(&store, maxblocks, &mut lz77splitpoints, stop)?;

    let nlz77points = lz77splitpoints.len();

    /* Convert LZ77 positions to positions in the uncompressed input. */
    let mut pos = instart;
    if nlz77points > 0 {
        for (i, item) in store.litlens.iter().enumerate() {
            let length = item.size();
            if lz77splitpoints[splitpoints.len()] == i {
                splitpoints.push(pos);
                if splitpoints.len() == nlz77points {
                    break;
                }
            }
            pos += length;
        }
    }
    debug_assert_eq!(splitpoints.len(), nlz77points);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::blocksplit;
    use alloc::vec::Vec;

    /// `maxblocks == 0` must mean "no limit" (upstream Zopfli semantics):
    /// keep splitting until natural termination — NOT "produce no splits".
    #[test]
    fn maxblocks_zero_is_unlimited_not_no_split() {
        // Four distinct ~4 KiB regions so the splitter finds split points.
        let mut data = Vec::with_capacity(16 * 1024);
        data.extend(core::iter::repeat_n(b'A', 4096));
        data.extend((0..4096u32).map(|i| i.wrapping_mul(2_654_435_761) as u8));
        data.extend(core::iter::repeat_n(b'Z', 4096));
        data.extend((0..4096u32).map(|i| (i % 5) as u8));

        let mut sp_zero = Vec::new();
        blocksplit(&data, 0, data.len(), 0, &mut sp_zero, &enough::Unstoppable).unwrap();
        let mut sp_big = Vec::new();
        blocksplit(
            &data,
            0,
            data.len(),
            u16::MAX,
            &mut sp_big,
            &enough::Unstoppable,
        )
        .unwrap();
        let mut sp_one = Vec::new();
        blocksplit(&data, 0, data.len(), 1, &mut sp_one, &enough::Unstoppable).unwrap();

        // `0` == unlimited: identical to an effectively-unbounded cap.
        assert_eq!(
            sp_zero, sp_big,
            "maxblocks=0 must equal unlimited (u16::MAX)"
        );
        // ...and it actually splits (the old `!= 0 &&` made `0` produce none).
        assert!(
            !sp_zero.is_empty(),
            "varied data should produce split points"
        );
        // `maxblocks=1` caps at a single block (no split points).
        assert!(sp_one.is_empty(), "maxblocks=1 means one block (no splits)");
    }

    /// `find_minimum` must poll `stop` inside its `< 1024` exhaustive scan and
    /// abort immediately on `Cancelled` rather than scanning an entire block
    /// unpolled.
    #[test]
    fn blocksplit_polls_inside_find_minimum() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        use enough::{Stop, StopReason};

        struct CancelAt {
            limit: usize,
            calls: AtomicUsize,
        }
        impl Stop for CancelAt {
            fn check(&self) -> Result<(), StopReason> {
                let n = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
                if n >= self.limit {
                    Err(StopReason::Cancelled)
                } else {
                    Ok(())
                }
            }
        }

        // Small enough (<1024 LZ77 items) to enter the exhaustive branch of
        // `find_minimum` on the very first split attempt.
        let mut data = Vec::with_capacity(800);
        data.extend((0..400u32).map(|i| ((i * 37 + 11) & 0xFF) as u8));
        data.extend((0..400u32).map(|i| ((i * 73 + 5) & 0xFF) as u8));

        let mut store = crate::lz77::Lz77Store::with_capacity(data.len());
        store
            .greedy(
                &mut crate::cache::NoCache,
                &data,
                0,
                data.len(),
                &enough::Unstoppable,
            )
            .unwrap();
        assert!(store.size() > 200 && store.size() < 1024);

        let stop = CancelAt {
            limit: 10,
            calls: AtomicUsize::new(0),
        };
        let mut sp = Vec::new();
        let res = super::blocksplit_lz77(&store, 15, &mut sp, &stop);
        assert_eq!(res, Err(StopReason::Cancelled));
        assert_eq!(stop.calls.load(Ordering::Relaxed), 10);
    }
}
