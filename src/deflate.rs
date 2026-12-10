use alloc::vec::Vec;
use core::{cmp, iter};

#[cfg(feature = "std")]
use log::{debug, log_enabled};

use enough::{Stop, StopReason};

// A budget stops optimization, but must not prevent writing the valid result.
fn check_cancelled(stop: &dyn Stop) -> Result<bool, Error> {
    match stop.check() {
        Ok(()) => Ok(true),
        Err(StopReason::Cancelled) => Err(stop_to_error(StopReason::Cancelled)),
        Err(_) => Ok(false),
    }
}

use crate::{
    Error, Options, Write,
    blocksplitter::{blocksplit, blocksplit_lz77},
    cache::ZopfliLongestMatchCache,
    encoder_failed_error,
    iter::ToFlagLastIterator,
    katajainen::{HuffmanScratch, length_limited_code_lengths, length_limited_code_lengths_into},
    lz77::{LitLen, Lz77Store},
    squeeze::{lz77_optimal, lz77_optimal_fixed},
    stop_to_error,
    symbols::{
        get_dist_extra_bits, get_dist_extra_bits_value, get_dist_symbol,
        get_dist_symbol_extra_bits, get_length_extra_bits, get_length_extra_bits_value,
        get_length_symbol, get_length_symbol_extra_bits,
    },
    tree::lengths_to_symbols,
    util::{ZOPFLI_NUM_D, ZOPFLI_NUM_LL, ZOPFLI_WINDOW_SIZE},
};

/// The result of a compression operation.
///
/// Wraps the inner writer and indicates whether compression
/// ran to completion or was cut short by a budget/timeout.
#[derive(Debug)]
pub struct CompressResult<W> {
    pub(crate) inner: W,
    fully_optimized: bool,
}

impl<W> CompressResult<W> {
    /// Returns `true` if compression completed all squeeze iterations.
    /// Returns `false` if a stop signal caused early termination with
    /// the best result found so far.
    #[must_use]
    pub fn fully_optimized(&self) -> bool {
        self.fully_optimized
    }

    /// Unwraps the inner writer.
    #[must_use]
    pub fn into_inner(self) -> W {
        self.inner
    }
}

/// A DEFLATE encoder powered by the Zopfli algorithm that compresses data written
/// to it to the specified sink. Most users will find using [`compress`](crate::compress)
/// easier and more performant.
///
/// The data will be compressed as soon as possible, without trying to fill a
/// backreference window. As a consequence, frequent short writes may cause more
/// DEFLATE blocks to be emitted with less optimal Huffman trees, which can hurt
/// compression and runtime. If they are a concern, short writes can be conveniently
/// dealt with by wrapping this encoder with a [`BufWriter`](std::io::BufWriter), as done
/// by the [`new_buffered`](DeflateEncoder::new_buffered) method. An adequate write size
/// would be >32 KiB, which allows the second complete chunk to leverage a full-sized
/// backreference window.
///
/// # Examples
///
/// ```
/// use std::io::Write;
/// use zenzop::{Options, DeflateEncoder};
///
/// let data = b"Hello, World! Hello, World! Hello, World!";
/// let mut compressed = Vec::new();
/// let mut encoder = DeflateEncoder::new(Options::default(), &mut compressed);
/// encoder.write_all(data).unwrap();
/// encoder.finish().unwrap();
/// assert!(!compressed.is_empty());
/// ```
#[cfg_attr(not(feature = "std"), allow(rustdoc::broken_intra_doc_links))]
pub struct DeflateEncoder<W: Write, S: Stop = enough::Unstoppable> {
    options: Options,
    have_chunk: bool,
    chunk_start: usize,
    window_and_chunk: Vec<u8>,
    bitwise_writer: Option<BitwiseWriter<W>>,
    stop: S,
    fully_optimized: bool,
    failed: bool,
}

impl<W: Write> DeflateEncoder<W> {
    /// Creates a new Zopfli DEFLATE encoder that will operate according to the
    /// specified options.
    pub fn new(options: Options, sink: W) -> Self {
        Self {
            options,
            have_chunk: false,
            chunk_start: 0,
            window_and_chunk: Vec::with_capacity(ZOPFLI_WINDOW_SIZE),
            bitwise_writer: Some(BitwiseWriter::new(sink)),
            stop: enough::Unstoppable,
            fully_optimized: true,
            failed: false,
        }
    }

    /// Creates a new Zopfli DEFLATE encoder that operates according to the
    /// specified options and is wrapped with a buffer to guarantee that
    /// data is compressed in large chunks, which is necessary for decent
    /// performance and good compression ratio.
    #[cfg(feature = "std")]
    pub fn new_buffered(options: Options, sink: W) -> std::io::BufWriter<Self> {
        std::io::BufWriter::with_capacity(
            crate::util::ZOPFLI_MASTER_BLOCK_SIZE,
            Self::new(options, sink),
        )
    }
}

impl<W: Write, S: Stop> DeflateEncoder<W, S> {
    /// Creates a new Zopfli DEFLATE encoder with cooperative cancellation support.
    ///
    /// The `stop` token is checked at each squeeze iteration boundary.
    /// Use [`enough::Unstoppable`] for zero-cost no-op cancellation.
    pub fn with_stop(options: Options, sink: W, stop: S) -> Self {
        Self {
            options,
            have_chunk: false,
            chunk_start: 0,
            window_and_chunk: Vec::with_capacity(ZOPFLI_WINDOW_SIZE),
            bitwise_writer: Some(BitwiseWriter::new(sink)),
            stop,
            fully_optimized: true,
            failed: false,
        }
    }

    /// Creates a new Zopfli DEFLATE encoder with cooperative cancellation,
    /// wrapped with a buffer for decent performance.
    #[cfg(feature = "std")]
    pub fn with_stop_buffered(options: Options, sink: W, stop: S) -> std::io::BufWriter<Self> {
        std::io::BufWriter::with_capacity(
            crate::util::ZOPFLI_MASTER_BLOCK_SIZE,
            Self::with_stop(options, sink, stop),
        )
    }

    /// Encodes any pending chunks of data and writes them to the sink,
    /// consuming the encoder and returning the wrapped sink. The sink
    /// will have received a complete DEFLATE stream when this method
    /// returns.
    ///
    /// The encoder is automatically [`finish`](Self::finish)ed when
    /// dropped, but explicitly finishing it with this method allows
    /// handling I/O errors.
    pub fn finish(mut self) -> Result<CompressResult<W>, Error> {
        self.__finish().map(|sink| CompressResult {
            inner: sink.unwrap(),
            fully_optimized: self.fully_optimized,
        })
    }

    /// Compresses the chunk stored at `window_and_chunk`. This includes
    /// a rolling window of the last `ZOPFLI_WINDOW_SIZE` data bytes, if
    /// available.
    #[inline]
    fn compress_chunk(&mut self, is_last: bool) -> Result<(), Error> {
        let fo = deflate_part(
            &self.options,
            self.options.block_type,
            is_last,
            &self.window_and_chunk,
            self.chunk_start,
            self.window_and_chunk.len(),
            self.bitwise_writer.as_mut().unwrap(),
            &self.stop,
        )?;
        self.fully_optimized &= fo;
        Ok(())
    }

    /// Sets the next chunk that will be compressed by the next
    /// call to `compress_chunk` and updates the rolling data window
    /// accordingly.
    fn set_chunk(&mut self, chunk: &[u8]) {
        // Remove bytes exceeding the window size. Start with the
        // oldest bytes, which are at the beginning of the buffer.
        // The buffer length is then the position where the chunk
        // we've just received starts
        self.window_and_chunk.drain(
            ..self
                .window_and_chunk
                .len()
                .saturating_sub(ZOPFLI_WINDOW_SIZE),
        );
        self.chunk_start = self.window_and_chunk.len();

        self.window_and_chunk.extend_from_slice(chunk);

        self.have_chunk = true;
    }

    /// Encodes the last chunk and finishes any partial bits.
    /// The encoder will be unusable for further compression
    /// after this method returns. This is intended to be an
    /// implementation detail of the `Drop` trait and
    /// [`finish`](Self::finish) method.
    fn __finish(&mut self) -> Result<Option<W>, Error> {
        if self.bitwise_writer.is_none() {
            return Ok(None);
        }
        if self.failed {
            self.bitwise_writer = None;
            return Err(encoder_failed_error());
        }

        if let Err(e) = self.compress_chunk(true) {
            self.failed = true;
            self.bitwise_writer = None;
            return Err(e);
        }

        let mut bitwise_writer = self.bitwise_writer.take().unwrap();
        if let Err(e) = bitwise_writer.finish_partial_bits() {
            self.failed = true;
            return Err(e);
        }

        Ok(Some(bitwise_writer.out))
    }

    /// Gets a reference to the underlying writer.
    ///
    /// # Panics
    ///
    /// Panics if called after [`finish()`](Self::finish).
    pub fn get_ref(&self) -> &W {
        &self.bitwise_writer.as_ref().unwrap().out
    }

    /// Gets a mutable reference to the underlying writer.
    ///
    /// Note that mutating the output/input state of the stream may corrupt
    /// this object, so care must be taken when using this method.
    ///
    /// # Panics
    ///
    /// Panics if called after [`finish()`](Self::finish).
    pub fn get_mut(&mut self) -> &mut W {
        &mut self.bitwise_writer.as_mut().unwrap().out
    }
}

impl<W: Write, S: Stop> core::fmt::Debug for DeflateEncoder<W, S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DeflateEncoder")
            .field("options", &self.options)
            .field("have_chunk", &self.have_chunk)
            .field("fully_optimized", &self.fully_optimized)
            .finish_non_exhaustive()
    }
}

impl<W: Write, S: Stop> Write for DeflateEncoder<W, S> {
    fn write(&mut self, buf: &[u8]) -> Result<usize, Error> {
        if self.failed {
            return Err(encoder_failed_error());
        }

        // Any previous chunk is known to be non-last at this point,
        // so compress it now
        if self.have_chunk
            && let Err(e) = self.compress_chunk(false)
        {
            self.failed = true;
            self.have_chunk = false;
            return Err(e);
        }

        // Set the chunk to be used for the next compression operation
        // to this chunk. We don't know whether it's last or not yet
        self.set_chunk(buf);

        Ok(buf.len())
    }

    fn flush(&mut self) -> Result<(), Error> {
        self.bitwise_writer.as_mut().unwrap().out.flush()
    }
}

impl<W: Write, S: Stop> Drop for DeflateEncoder<W, S> {
    fn drop(&mut self) {
        if !self.failed {
            self.__finish().ok();
        }
    }
}

// Boilerplate to make latest Rustdoc happy: https://github.com/rust-lang/rust/issues/117796
#[cfg(all(doc, feature = "std"))]
impl<W: crate::io::Write, S: Stop> std::io::Write for DeflateEncoder<W, S> {
    fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
        unimplemented!()
    }

    fn flush(&mut self) -> std::io::Result<()> {
        unimplemented!()
    }
}

/// Deflate a part, to allow for chunked, streaming compression with [`DeflateEncoder`].
/// It is possible to call this function multiple times in a row, shifting
/// instart and inend to next bytes of the data. If instart is larger than 0, then
/// previous bytes are used as the initial dictionary for LZ77.
/// This function will usually output multiple deflate blocks. If final is true, then
/// the final bit will be set on the last block.
/// Like deflate, but allows to specify start and end byte with instart and
/// inend. Only that part is compressed, but earlier bytes are still used for the
/// back window.
#[allow(clippy::too_many_arguments)]
fn deflate_part<W: Write>(
    options: &Options,
    btype: BlockType,
    final_block: bool,
    in_data: &[u8],
    instart: usize,
    inend: usize,
    bitwise_writer: &mut BitwiseWriter<W>,
    stop: &dyn Stop,
) -> Result<bool, Error> {
    /* If btype=Dynamic is specified, it tries all block types. If a lesser btype is
    given, then however it forces that one. Neither of the lesser types needs
    block splitting as they have no dynamic huffman trees. */
    match btype {
        BlockType::Uncompressed => {
            add_non_compressed_block(final_block, in_data, instart, inend, bitwise_writer)?;
            Ok(true)
        }
        BlockType::Fixed => {
            let mut store = Lz77Store::with_capacity(inend - instart);

            let optimized = lz77_optimal_fixed(
                &mut ZopfliLongestMatchCache::new(inend - instart),
                in_data,
                instart,
                inend,
                &mut store,
                stop,
            )
            .map_err(stop_to_error)?;
            add_lz77_block(
                btype,
                final_block,
                in_data,
                &store,
                0,
                store.size(),
                0,
                options.enhanced,
                bitwise_writer,
            )?;
            Ok(optimized)
        }
        BlockType::Dynamic => blocksplit_attempt(
            options,
            final_block,
            in_data,
            instart,
            inend,
            bitwise_writer,
            stop,
        ),
    }
}

/// The type of data blocks to generate for a DEFLATE stream.
#[derive(PartialEq, Eq, PartialOrd, Ord, Hash, Copy, Clone, Debug)]
#[cfg_attr(all(test, feature = "std"), derive(proptest_derive::Arbitrary))]
#[derive(Default)]
pub enum BlockType {
    /// Non-compressed blocks (BTYPE=00).
    ///
    /// The input data will be divided into chunks up to 64 KiB big and
    /// stored in the DEFLATE stream without compression. This is mainly
    /// useful for test and development purposes.
    Uncompressed,
    /// Compressed blocks with fixed Huffman codes (BTYPE=01).
    ///
    /// The input data will be compressed into DEFLATE blocks using a fixed
    /// Huffman tree defined in the DEFLATE specification. This provides fast
    /// but poor compression, as the Zopfli algorithm is not actually used.
    Fixed,
    /// Select the most space-efficient block types for the input data.
    /// This is the recommended type for the vast majority of Zopfli
    /// applications.
    ///
    /// This mode lets the Zopfli algorithm choose the combination of block
    /// types that minimizes data size. The emitted block types may be
    /// [`Uncompressed`](Self::Uncompressed) or [`Fixed`](Self::Fixed), in
    /// addition to compressed with dynamic Huffman codes (BTYPE=10).
    #[default]
    Dynamic,
}

const FIXED_TREE_LL: [u32; ZOPFLI_NUM_LL] = {
    let mut ll = [0u32; ZOPFLI_NUM_LL];
    let mut i = 0;
    while i < 144 {
        ll[i] = 8;
        i += 1;
    }
    while i < 256 {
        ll[i] = 9;
        i += 1;
    }
    while i < 280 {
        ll[i] = 7;
        i += 1;
    }
    while i < 288 {
        ll[i] = 8;
        i += 1;
    }
    ll
};
const FIXED_TREE_D: [u32; ZOPFLI_NUM_D] = [5; ZOPFLI_NUM_D];

/// Changes the population counts in a way that the consequent Huffman tree
/// compression, especially its rle-part, will be more likely to compress this data
/// more efficiently. length contains the size of the histogram.
pub(crate) fn optimize_huffman_for_rle(counts: &mut [usize]) {
    let mut length = counts.len();
    // 1) We don't want to touch the trailing zeros. We may break the
    // rules of the format by adding more data in the distance codes.
    loop {
        if length == 0 {
            return;
        }
        if counts[length - 1] != 0 {
            // Now counts[0..length - 1] does not have trailing zeros.
            break;
        }
        length -= 1;
    }

    // 2) Let's mark all population counts that already can be encoded
    // with an rle code.
    let mut good_for_rle = [false; ZOPFLI_NUM_LL]; // max counts.len() is 288

    // Let's not spoil any of the existing good rle codes.
    // Mark any seq of 0's that is longer than 5 as a good_for_rle.
    // Mark any seq of non-0's that is longer than 7 as a good_for_rle.
    let mut symbol = counts[0];
    let mut stride = 0;
    for (i, &count) in counts.iter().enumerate().take(length) {
        if count == symbol {
            stride += 1;
        } else {
            if (symbol == 0 && stride >= 5) || (symbol != 0 && stride >= 7) {
                for k in 0..stride {
                    good_for_rle[i - k - 1] = true;
                }
            }
            stride = 1;
            symbol = count;
        }
    }

    // 3) Let's replace those population counts that lead to more rle codes.
    stride = 0;
    let mut limit = counts[0];
    let mut sum = 0;
    for i in 0..=length {
        // Heuristic for selecting the stride ranges to collapse.
        if i == length || good_for_rle[i] || (counts[i] as i32 - limit as i32).abs() >= 4 {
            if stride >= 4 || (stride >= 3 && sum == 0) {
                // The stride must end, collapse what we have, if we have enough (4).
                let count = if sum == 0 {
                    // Don't upgrade an all zeros stride to ones.
                    0
                } else {
                    cmp::max((sum + stride / 2) / stride, 1)
                };
                set_counts_to_count(counts, count, i, stride);
            }
            stride = 0;
            sum = 0;
            if length > 2 && i < length - 3 {
                // All interesting strides have a count of at least 4,
                // at least when non-zeros.
                limit = (counts[i] + counts[i + 1] + counts[i + 2] + counts[i + 3] + 2) / 4;
            } else if i < length {
                limit = counts[i];
            } else {
                limit = 0;
            }
        }
        stride += 1;
        if i != length {
            sum += counts[i];
        }
    }
}

/// Brotli-inspired Huffman frequency optimization for RLE encoding.
///
/// Alternative to `optimize_huffman_for_rle` with different smoothing heuristics:
/// - Zero runs >= 5 are marked as "good for RLE"
/// - Non-zero runs >= 7 where values are within 1.21x of average are marked
/// - Marked strides are collapsed to their ceiling average
fn optimize_huffman_for_rle_brotli(counts: &mut [usize]) {
    let mut n = counts.len();

    // Trim trailing zeros
    while n > 0 && counts[n - 1] == 0 {
        n -= 1;
    }
    if n == 0 {
        return;
    }

    // Mark which positions are "good for RLE"
    let mut good_for_rle = [false; ZOPFLI_NUM_LL]; // max counts.len() is 288

    // Mark zero runs >= 5
    {
        let mut i = 0;
        while i < n {
            if counts[i] == 0 {
                let start = i;
                while i < n && counts[i] == 0 {
                    i += 1;
                }
                if i - start >= 5 {
                    good_for_rle[start..i].fill(true);
                }
            } else {
                i += 1;
            }
        }
    }

    // Mark non-zero runs >= 7 where values are similar
    {
        let mut i = 0;
        while i < n {
            if counts[i] != 0 {
                let start = i;
                let mut sum = 0u64;
                while i < n && counts[i] != 0 {
                    sum += counts[i] as u64;
                    i += 1;
                }
                let run_len = i - start;
                if run_len >= 7 {
                    let avg = sum / run_len as u64;
                    // Fixed-point threshold from Brotli: ~1.21x average
                    let limit = (avg * 1240) >> 10;
                    let all_similar = counts[start..i]
                        .iter()
                        .all(|&c| (c as u64).abs_diff(avg) <= limit);
                    if all_similar {
                        good_for_rle[start..i].fill(true);
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    // Collapse strides: replace runs of good_for_rle positions with ceiling average
    {
        let mut i = 0;
        while i < n {
            if good_for_rle[i] {
                let start = i;
                let mut sum = 0u64;
                while i < n && good_for_rle[i] {
                    sum += counts[i] as u64;
                    i += 1;
                }
                let run_len = (i - start) as u64;
                let avg = sum.div_ceil(run_len) as usize;
                counts[start..i].fill(avg);
            } else {
                i += 1;
            }
        }
    }
}

// Ensures there are at least 2 distance codes to support buggy decoders.
// Zlib 1.2.1 and below have a bug where it fails if there isn't at least 1
// distance code (with length > 0), even though it's valid according to the
// deflate spec to have 0 distance codes. On top of that, some mobile phones
// require at least two distance codes. To support these decoders too (but
// potentially at the cost of a few bytes), add dummy code lengths of 1.
// References to this bug can be found in the changelog of
// Zlib 1.2.2 and here: http://www.jonof.id.au/forum/index.php?topic=515.0.
//
// d_lengths: the 32 lengths of the distance codes.
fn patch_distance_codes_for_buggy_decoders(d_lengths: &mut [u32]) {
    // Ignore the two unused codes from the spec
    let num_dist_codes = d_lengths
        .iter()
        .take(30)
        .filter(|&&d_length| d_length != 0)
        .count();

    match num_dist_codes {
        0 => {
            d_lengths[0] = 1;
            d_lengths[1] = 1;
        }
        1 => {
            let index = usize::from(d_lengths[0] != 0);
            d_lengths[index] = 1;
        }
        _ => {} // Two or more codes is fine.
    }
}

/// Same as `calculate_block_symbol_size`, but for block size smaller than histogram
/// size.
fn calculate_block_symbol_size_small(
    ll_lengths: &[u32],
    d_lengths: &[u32],
    lz77: &Lz77Store,
    lstart: usize,
    lend: usize,
) -> usize {
    let mut result = 0;

    debug_assert!(lend == lstart || lend - 1 < lz77.size());

    for &item in &lz77.litlens[lstart..lend] {
        match item {
            LitLen::Literal(litlens_i) => {
                debug_assert!(litlens_i < 259);
                result += ll_lengths[litlens_i as usize];
            }
            LitLen::LengthDist(litlens_i, dists_i) => {
                debug_assert!(litlens_i < 259);
                let ll_symbol = get_length_symbol(litlens_i as usize);
                let d_symbol = get_dist_symbol(dists_i) as usize;
                result += ll_lengths[ll_symbol];
                result += d_lengths[d_symbol];
                result += get_length_symbol_extra_bits(ll_symbol);
                result += get_dist_symbol_extra_bits(d_symbol);
            }
        }
    }
    result += ll_lengths[256]; // end symbol
    result as usize
}

/// Same as `calculate_block_symbol_size`, but with the histogram provided by the caller.
fn calculate_block_symbol_size_given_counts(
    ll_counts: &[usize],
    d_counts: &[usize],
    ll_lengths: &[u32],
    d_lengths: &[u32],
    lz77: &Lz77Store,
    lstart: usize,
    lend: usize,
) -> usize {
    if lstart + ZOPFLI_NUM_LL * 3 > lend {
        calculate_block_symbol_size_small(ll_lengths, d_lengths, lz77, lstart, lend)
    } else {
        let mut result = 0;
        for i in 0..256 {
            result += ll_lengths[i] * ll_counts[i] as u32;
        }
        for i in 257..286 {
            result += ll_lengths[i] * ll_counts[i] as u32;
            result += (get_length_symbol_extra_bits(i) as usize * ll_counts[i]) as u32;
        }
        for i in 0..30 {
            result += d_lengths[i] * d_counts[i] as u32;
            result += (get_dist_symbol_extra_bits(i) as usize * d_counts[i]) as u32;
        }
        result += ll_lengths[256]; // end symbol
        result as usize
    }
}

/// Calculates size of the part after the header and tree of an LZ77 block, in bits.
fn calculate_block_symbol_size(
    ll_lengths: &[u32],
    d_lengths: &[u32],
    lz77: &Lz77Store,
    lstart: usize,
    lend: usize,
) -> usize {
    if lstart + ZOPFLI_NUM_LL * 3 > lend {
        calculate_block_symbol_size_small(ll_lengths, d_lengths, lz77, lstart, lend)
    } else {
        let (ll_counts, d_counts) = lz77.get_histogram(lstart, lend);
        calculate_block_symbol_size_given_counts(
            &ll_counts, &d_counts, ll_lengths, d_lengths, lz77, lstart, lend,
        )
    }
}

/// Pre-split contiguous runs of combined litlen+dist code lengths and compute
/// a 5-bit `useful` mask of RLE flags `(use_16, use_17, use_18, fuse_7, fuse_8)`
/// that can affect the RLE encoding of these lengths.
///
/// Matches `encode_tree`'s exact RLE rules, including `use_16` applying to
/// residual runs of `0` when `use_17`/`use_18` are disabled or leave 4..=10
/// trailing zeroes.
fn build_tree_runs(
    ll_lengths: &[u32],
    d_lengths: &[u32],
    runs: &mut [(u8, usize); ZOPFLI_NUM_LL + ZOPFLI_NUM_D],
) -> (usize, u8) {
    let mut hlit = 29; /* 286 - 257 */
    let mut hdist = 29; /* 32 - 1, but gzip does not like hdist > 29. */
    while hlit > 0 && ll_lengths[257 + hlit - 1] == 0 {
        hlit -= 1;
    }
    while hdist > 0 && d_lengths[1 + hdist - 1] == 0 {
        hdist -= 1;
    }
    let hlit2 = hlit + 257;
    let lld_total = hlit2 + hdist + 1;

    let mut num_runs = 0usize;
    let mut useful = 0u8;
    let mut i = 0usize;
    while i < lld_total {
        let symbol = if i < hlit2 {
            ll_lengths[i]
        } else {
            d_lengths[i - hlit2]
        } as u8;
        let mut j = i + 1;
        while j < lld_total {
            let next = if j < hlit2 {
                ll_lengths[j]
            } else {
                d_lengths[j - hlit2]
            } as u8;
            if next != symbol {
                break;
            }
            j += 1;
        }
        let run = j - i;
        runs[num_runs] = (symbol, run);
        num_runs += 1;
        if run >= 4 {
            // `use_16` can apply to any symbol (including 0 when 17/18 are off
            // or leave 4..=10 zeroes).
            useful |= 1;
        }
        if symbol == 0 {
            if run >= 3 {
                useful |= 1 << 1;
            }
            if run >= 11 {
                useful |= 1 << 2;
            }
            if run == 7 || (run >= 145 && run % 138 == 7) {
                useful |= 1 << 3;
            }
            if run == 8 || (run >= 146 && run % 138 == 8) {
                useful |= 1 << 4;
            }
        } else {
            if run == 7 {
                useful |= 1 << 3;
            }
            if run == 8 {
                useful |= 1 << 4;
            }
        }
        i = j;
    }
    (num_runs, useful)
}

/// Encodes pre-split code-length runs and returns the exact header size in bits.
#[allow(clippy::too_many_arguments)]
fn encode_tree_no_output_runs(
    runs: &[(u8, usize)],
    use_16: bool,
    use_17: bool,
    use_18: bool,
    fuse_7: bool,
    fuse_8: bool,
    scratch: &mut HuffmanScratch,
) -> usize {
    let mut clcounts = [0usize; 19];
    /* The order in which code length code lengths are encoded as per deflate. */
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    for &(symbol, run) in runs {
        let mut count = run;

        /* Repetitions of zeroes */
        if symbol == 0 && count >= 3 {
            if use_18 {
                while count >= 11 {
                    let count2 = count.min(138);
                    clcounts[18] += 1;
                    count -= count2;
                }
            }
            if use_17 {
                while count >= 3 {
                    let count2 = count.min(10);
                    clcounts[17] += 1;
                    count -= count2;
                }
            }
        }

        /* Repetitions of any symbol */
        if use_16 && count >= 4 {
            count -= 1; /* Since the first one is hardcoded. */
            clcounts[symbol as usize] += 1;

            if fuse_7 && count == 6 {
                // Split code16(6) into code16(3) + code16(3)
                clcounts[16] += 2;
                count = 0;
            } else if fuse_8 && count == 7 {
                // Encode as code16(4) + code16(3) instead of code16(6) + literal
                clcounts[16] += 2;
                count = 0;
            } else {
                while count >= 3 {
                    let count2 = count.min(6);
                    clcounts[16] += 1;
                    count -= count2;
                }
            }
        }

        /* No or insufficient repetition */
        clcounts[symbol as usize] += count;
    }

    let mut clcl = [0u32; 19];
    length_limited_code_lengths_into(&clcounts, 7, scratch, &mut clcl);

    let mut hclen = 15;
    /* Trim zeros. */
    while hclen > 0 && clcounts[ORDER[hclen + 4 - 1]] == 0 {
        hclen -= 1;
    }

    let mut result_size = 14 + (hclen + 4) * 3;
    for i in 0..19 {
        result_size += clcl[i] as usize * clcounts[i];
    }
    /* Extra bits. */
    result_size += clcounts[16] * 2;
    result_size += clcounts[17] * 3;
    result_size += clcounts[18] * 7;

    result_size
}

/// Gives the exact size of the tree, in bits, as it will be encoded in DEFLATE.
fn calculate_tree_size_with_scratch(
    ll_lengths: &[u32],
    d_lengths: &[u32],
    enhanced: bool,
    scratch: &mut HuffmanScratch,
) -> usize {
    calculate_tree_sizes(ll_lengths, d_lengths, enhanced, scratch).1
}

/// Return the standard and enabled-mode header costs from the same trials,
/// skipping flag combinations whose RLE trigger never occurs in the lengths.
fn calculate_tree_sizes(
    ll_lengths: &[u32],
    d_lengths: &[u32],
    enhanced: bool,
    scratch: &mut HuffmanScratch,
) -> (usize, usize) {
    let mut runs = [(0u8, 0usize); ZOPFLI_NUM_LL + ZOPFLI_NUM_D];
    let (num_runs, useful) = build_tree_runs(ll_lengths, d_lengths, &mut runs);
    let runs = &runs[..num_runs];

    if enhanced {
        let mut standard = usize::MAX;
        let mut best = usize::MAX;
        for bits in 0..32u8 {
            if bits & !useful != 0 {
                continue;
            }
            let use_16 = bits & 1 != 0;
            let fuse_7 = bits & 8 != 0;
            let fuse_8 = bits & 16 != 0;
            if (fuse_7 || fuse_8) && !use_16 {
                continue;
            }
            let use_17 = bits & 2 != 0;
            let use_18 = bits & 4 != 0;
            let size =
                encode_tree_no_output_runs(runs, use_16, use_17, use_18, fuse_7, fuse_8, scratch);
            if !fuse_7 && !fuse_8 {
                standard = standard.min(size);
            }
            best = best.min(size);
        }
        (standard, best)
    } else {
        let mut best = usize::MAX;
        for bits in 0..8u8 {
            if bits & !useful != 0 {
                continue;
            }
            let size = encode_tree_no_output_runs(
                runs,
                bits & 1 != 0,
                bits & 2 != 0,
                bits & 4 != 0,
                false,
                false,
                scratch,
            );
            best = best.min(size);
        }
        (best, best)
    }
}

/// Encodes the Huffman tree to the bitwise writer.
#[allow(clippy::too_many_arguments)]
fn encode_tree<W: Write>(
    ll_lengths: &[u32],
    d_lengths: &[u32],
    use_16: bool,
    use_17: bool,
    use_18: bool,
    fuse_7: bool,
    fuse_8: bool,
    bitwise_writer: &mut BitwiseWriter<W>,
) -> Result<(), Error> {
    let mut hlit = 29; /* 286 - 257 */
    let mut hdist = 29; /* 32 - 1, but gzip does not like hdist > 29.*/

    let mut clcounts = [0; 19];
    /* The order in which code length code lengths are encoded as per deflate. */
    let order = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut rle = vec![];
    let mut rle_bits = vec![];

    /* Trim zeros. */
    while hlit > 0 && ll_lengths[257 + hlit - 1] == 0 {
        hlit -= 1;
    }
    while hdist > 0 && d_lengths[1 + hdist - 1] == 0 {
        hdist -= 1;
    }
    let hlit2 = hlit + 257;

    let lld_total = hlit2 + hdist + 1; /* Total amount of literal, length, distance codes. */

    let mut i = 0;

    while i < lld_total {
        /* This is an encoding of a huffman tree, so now the length is a symbol */
        let symbol = if i < hlit2 {
            ll_lengths[i]
        } else {
            d_lengths[i - hlit2]
        } as u8;

        let mut count = 1;
        if use_16 || (symbol == 0 && (use_17 || use_18)) {
            let mut j = i + 1;
            let mut symbol_calc = if j < hlit2 {
                ll_lengths[j]
            } else {
                d_lengths[j - hlit2]
            } as u8;

            while j < lld_total && symbol == symbol_calc {
                count += 1;
                j += 1;
                symbol_calc = if j < hlit2 {
                    ll_lengths[j]
                } else {
                    d_lengths[j - hlit2]
                } as u8;
            }
        }

        i += count - 1;

        /* Repetitions of zeroes */
        if symbol == 0 && count >= 3 {
            if use_18 {
                while count >= 11 {
                    let count2 = if count > 138 { 138 } else { count };
                    rle.push(18);
                    rle_bits.push(count2 - 11);
                    clcounts[18] += 1;
                    count -= count2;
                }
            }
            if use_17 {
                while count >= 3 {
                    let count2 = if count > 10 { 10 } else { count };
                    rle.push(17);
                    rle_bits.push(count2 - 3);
                    clcounts[17] += 1;
                    count -= count2;
                }
            }
        }

        /* Repetitions of any symbol */
        if use_16 && count >= 4 {
            count -= 1; /* Since the first one is hardcoded. */
            clcounts[symbol as usize] += 1;
            rle.push(symbol);
            rle_bits.push(0);

            if fuse_7 && count == 6 {
                // Split code16(6) into code16(3) + code16(3)
                rle.push(16);
                rle_bits.push(0); // 3 - 3 = 0
                rle.push(16);
                rle_bits.push(0); // 3 - 3 = 0
                clcounts[16] += 2;
                count = 0;
            } else if fuse_8 && count == 7 {
                // Encode as code16(4) + code16(3) instead of code16(6) + literal
                rle.push(16);
                rle_bits.push(1); // 4 - 3 = 1
                rle.push(16);
                rle_bits.push(0); // 3 - 3 = 0
                clcounts[16] += 2;
                count = 0;
            } else {
                while count >= 3 {
                    let count2 = if count > 6 { 6 } else { count };
                    rle.push(16);
                    rle_bits.push(count2 - 3);
                    clcounts[16] += 1;
                    count -= count2;
                }
            }
        }

        /* No or insufficient repetition */
        clcounts[symbol as usize] += count;
        while count > 0 {
            rle.push(symbol);
            rle_bits.push(0);
            count -= 1;
        }
        i += 1;
    }

    let clcl = length_limited_code_lengths(&clcounts, 7);
    let clsymbols = lengths_to_symbols(&clcl, 7);

    let mut hclen = 15;
    /* Trim zeros. */
    while hclen > 0 && clcounts[order[hclen + 4 - 1]] == 0 {
        hclen -= 1;
    }

    bitwise_writer.add_bits(hlit as u32, 5)?;
    bitwise_writer.add_bits(hdist as u32, 5)?;
    bitwise_writer.add_bits(hclen as u32, 4)?;

    for &item in order.iter().take(hclen + 4) {
        bitwise_writer.add_bits(clcl[item], 3)?;
    }

    for i in 0..rle.len() {
        let rle_i = rle[i] as usize;
        let rle_bits_i = rle_bits[i] as u32;
        let sym = clsymbols[rle_i];
        bitwise_writer.add_huffman_bits(sym, clcl[rle_i])?;
        /* Extra bits. */
        if rle_i == 16 {
            bitwise_writer.add_bits(rle_bits_i, 2)?;
        } else if rle_i == 17 {
            bitwise_writer.add_bits(rle_bits_i, 3)?;
        } else if rle_i == 18 {
            bitwise_writer.add_bits(rle_bits_i, 7)?;
        }
    }

    Ok(())
}

fn add_dynamic_tree<W: Write>(
    ll_lengths: &[u32],
    d_lengths: &[u32],
    enhanced: bool,
    bitwise_writer: &mut BitwiseWriter<W>,
) -> Result<(), Error> {
    let mut best_use_16 = false;
    let mut best_use_17 = false;
    let mut best_use_18 = false;
    let mut best_fuse_7 = false;
    let mut best_fuse_8 = false;
    let mut bestsize = usize::MAX;

    let mut runs = [(0u8, 0usize); ZOPFLI_NUM_LL + ZOPFLI_NUM_D];
    let (num_runs, useful) = build_tree_runs(ll_lengths, d_lengths, &mut runs);
    let runs = &runs[..num_runs];
    let mut scratch = HuffmanScratch::new();

    for i in 0..8u8 {
        if i & !useful != 0 {
            continue;
        }
        let use_16 = i & 1 > 0;
        let use_17 = i & 2 > 0;
        let use_18 = i & 4 > 0;

        let fuse_options: &[(bool, bool)] = if enhanced && use_16 {
            &[(false, false), (true, false), (false, true), (true, true)]
        } else {
            &[(false, false)]
        };

        for &(fuse_7, fuse_8) in fuse_options {
            if (fuse_7 && useful & (1 << 3) == 0) || (fuse_8 && useful & (1 << 4) == 0) {
                continue;
            }
            let size = encode_tree_no_output_runs(
                runs,
                use_16,
                use_17,
                use_18,
                fuse_7,
                fuse_8,
                &mut scratch,
            );
            if size < bestsize {
                bestsize = size;
                best_use_16 = use_16;
                best_use_17 = use_17;
                best_use_18 = use_18;
                best_fuse_7 = fuse_7;
                best_fuse_8 = fuse_8;
            }
        }
    }

    encode_tree(
        ll_lengths,
        d_lengths,
        best_use_16,
        best_use_17,
        best_use_18,
        best_fuse_7,
        best_fuse_8,
        bitwise_writer,
    )
}

/// Adds a deflate block with the given LZ77 data to the output.
/// `options`: global program options
/// `btype`: the block type, must be `Fixed` or `Dynamic`
/// `final`: whether to set the "final" bit on this block, must be the last block
/// `litlens`: literal/length array of the LZ77 data, in the same format as in
///     `Lz77Store`.
/// `dists`: distance array of the LZ77 data, in the same format as in
///     `Lz77Store`.
/// `lstart`: where to start in the LZ77 data
/// `lend`: where to end in the LZ77 data (not inclusive)
/// `expected_data_size`: the uncompressed block size, used for assert, but you can
///   set it to `0` to not do the assertion.
/// `bitwise_writer`: writer responsible for appending bits
#[allow(clippy::too_many_arguments)] // Not feasible to refactor in a more readable way
fn add_lz77_block<W: Write>(
    btype: BlockType,
    final_block: bool,
    in_data: &[u8],
    lz77: &Lz77Store,
    lstart: usize,
    lend: usize,
    expected_data_size: usize,
    enhanced: bool,
    bitwise_writer: &mut BitwiseWriter<W>,
) -> Result<(), Error> {
    if btype == BlockType::Uncompressed {
        let length = lz77.get_byte_range(lstart, lend);
        let pos = if lstart == lend {
            0
        } else {
            lz77.pos[lstart] as usize
        };
        let end = pos + length;
        return add_non_compressed_block(final_block, in_data, pos, end, bitwise_writer);
    }

    bitwise_writer.add_bit(u8::from(final_block))?;

    let (ll_lengths, d_lengths) = match btype {
        BlockType::Uncompressed => unreachable!(),
        BlockType::Fixed => {
            bitwise_writer.add_bit(1)?;
            bitwise_writer.add_bit(0)?;
            (FIXED_TREE_LL.to_vec(), FIXED_TREE_D.to_vec())
        }
        BlockType::Dynamic => {
            bitwise_writer.add_bit(0)?;
            bitwise_writer.add_bit(1)?;
            let (_, ll_lengths, d_lengths) = get_dynamic_lengths(lz77, lstart, lend, enhanced);

            let _detect_tree_size = bitwise_writer.bytes_written();
            add_dynamic_tree(&ll_lengths, &d_lengths, enhanced, bitwise_writer)?;
            debug!(
                "treesize: {}",
                bitwise_writer.bytes_written() - _detect_tree_size
            );
            (ll_lengths, d_lengths)
        }
    };

    let ll_symbols = lengths_to_symbols(&ll_lengths, 15);
    let d_symbols = lengths_to_symbols(&d_lengths, 15);

    let detect_block_size = bitwise_writer.bytes_written();
    add_lz77_data(
        lz77,
        lstart,
        lend,
        expected_data_size,
        &ll_symbols,
        &ll_lengths,
        &d_symbols,
        &d_lengths,
        bitwise_writer,
    )?;

    /* End symbol. */
    bitwise_writer.add_huffman_bits(ll_symbols[256], ll_lengths[256])?;

    if log_enabled!(log::Level::Debug) {
        let _uncompressed_size = lz77.litlens[lstart..lend]
            .iter()
            .fold(0, |acc, &x| acc + x.size());
        let _compressed_size = bitwise_writer.bytes_written() - detect_block_size;
        debug!(
            "compressed block size: {} ({}k) (unc: {})",
            _compressed_size,
            _compressed_size / 1024,
            _uncompressed_size
        );
    }

    Ok(())
}

/// Calculates block size in bits.
/// litlens: lz77 lit/lengths
/// dists: ll77 distances
/// lstart: start of block
/// lend: end of block (not inclusive)
pub fn calculate_block_size(
    lz77: &Lz77Store,
    lstart: usize,
    lend: usize,
    btype: BlockType,
    enhanced: bool,
) -> f64 {
    match btype {
        BlockType::Uncompressed => {
            let length = lz77.get_byte_range(lstart, lend);
            let rem = length % 65535;
            let blocks = length / 65535 + usize::from(rem > 0);
            /* An uncompressed block must actually be split into multiple blocks if it's
            larger than 65535 bytes long. Eeach block header is 5 bytes: 3 bits,
            padding, LEN and NLEN (potential less padding for first one ignored). */
            (blocks * 5 * 8 + length * 8) as f64
        }
        BlockType::Fixed => {
            let mut result = 3.0; /* bfinal and btype bits */
            result += calculate_block_symbol_size(&FIXED_TREE_LL, &FIXED_TREE_D, lz77, lstart, lend)
                as f64;
            result
        }
        BlockType::Dynamic => get_dynamic_lengths(lz77, lstart, lend, enhanced).0 + 3.0,
    }
}

/// Tries out `OptimizeHuffmanForRle` for this block, if the result is smaller,
/// uses it, otherwise keeps the original. Returns size of encoded tree and data in
/// bits, not including the 3-bit block header.
///
/// When `enhanced`, also tries Brotli-inspired RLE and raw counts (no RLE),
/// plus a max_bits sweep from 14 down to 9 on the winning strategy.
#[allow(clippy::too_many_arguments)]
fn try_optimize_huffman_for_rle_with_scratch(
    lz77: &Lz77Store,
    lstart: usize,
    lend: usize,
    ll_counts: &[usize; ZOPFLI_NUM_LL],
    d_counts: &[usize; ZOPFLI_NUM_D],
    ll_lengths: &[u32; ZOPFLI_NUM_LL],
    d_lengths: &[u32; ZOPFLI_NUM_D],
    enhanced: bool,
    scratch: &mut HuffmanScratch,
) -> (f64, [u32; ZOPFLI_NUM_LL], [u32; ZOPFLI_NUM_D]) {
    // Helper: build code lengths from counts, evaluate cost against original frequencies
    let try_strategy = |ll_c: &[usize; ZOPFLI_NUM_LL],
                        d_c: &[usize; ZOPFLI_NUM_D],
                        max_bits: usize,
                        scratch: &mut HuffmanScratch|
     -> (usize, [u32; ZOPFLI_NUM_LL], [u32; ZOPFLI_NUM_D]) {
        let mut ll_lens = [0u32; ZOPFLI_NUM_LL];
        let mut d_lens = [0u32; ZOPFLI_NUM_D];
        length_limited_code_lengths_into(ll_c, max_bits, scratch, &mut ll_lens);
        length_limited_code_lengths_into(d_c, max_bits, scratch, &mut d_lens);
        patch_distance_codes_for_buggy_decoders(&mut d_lens[..]);
        let tree = calculate_tree_size_with_scratch(&ll_lens, &d_lens, enhanced, scratch);
        // Always measure data cost against original frequencies
        let data = calculate_block_symbol_size_given_counts(
            ll_counts, d_counts, &ll_lens, &d_lens, lz77, lstart, lend,
        );
        (tree + data, ll_lens, d_lens)
    };

    // Strategy A: existing Zopfli RLE at max_bits=15
    let mut ll_counts_a = *ll_counts;
    let mut d_counts_a = *d_counts;
    optimize_huffman_for_rle(&mut ll_counts_a);
    optimize_huffman_for_rle(&mut d_counts_a);
    let (cost_a, ll_a, d_a) = try_strategy(&ll_counts_a, &d_counts_a, 15, scratch);

    // Strategy C: raw counts (no RLE) at max_bits=15
    let treesize_raw = calculate_tree_size_with_scratch(ll_lengths, d_lengths, enhanced, scratch);
    let datasize_raw = calculate_block_symbol_size_given_counts(
        ll_counts, d_counts, ll_lengths, d_lengths, lz77, lstart, lend,
    );
    let cost_raw = treesize_raw + datasize_raw;

    let (mut best_cost, mut best_ll, mut best_d) = if cost_a < cost_raw {
        (cost_a, ll_a, d_a)
    } else {
        (cost_raw, *ll_lengths, *d_lengths)
    };

    if enhanced {
        // Strategy B: Brotli-inspired RLE at max_bits=15
        let mut ll_counts_b = *ll_counts;
        let mut d_counts_b = *d_counts;
        optimize_huffman_for_rle_brotli(&mut ll_counts_b);
        optimize_huffman_for_rle_brotli(&mut d_counts_b);
        let (cost_b, ll_b, d_b) = try_strategy(&ll_counts_b, &d_counts_b, 15, scratch);
        if cost_b < best_cost {
            best_cost = cost_b;
            best_ll = ll_b;
            best_d = d_b;
        }

        // Max-bits sweep on the best strategy's counts
        // Determine which counts produced the best result
        let (sweep_ll_c, sweep_d_c) = if best_cost == cost_a {
            (ll_counts_a, d_counts_a)
        } else if best_cost == cost_b {
            (ll_counts_b, d_counts_b)
        } else {
            (*ll_counts, *d_counts)
        };

        let mut prev_cost = best_cost;
        for max_bits in (9..=14).rev() {
            let (cost, ll, d) = try_strategy(&sweep_ll_c, &sweep_d_c, max_bits, scratch);
            if cost < best_cost {
                best_cost = cost;
                best_ll = ll;
                best_d = d;
            }
            if cost > prev_cost {
                break; // Cost increasing, stop sweep
            }
            prev_cost = cost;
        }
    }

    (best_cost as f64, best_ll, best_d)
}

/// Calculates the bit lengths for the symbols for dynamic blocks. Zero-allocation
/// version using scratch buffers.
fn get_dynamic_lengths_with_scratch(
    lz77: &Lz77Store,
    lstart: usize,
    lend: usize,
    enhanced: bool,
    scratch: &mut HuffmanScratch,
) -> (f64, [u32; ZOPFLI_NUM_LL], [u32; ZOPFLI_NUM_D]) {
    let (mut ll_counts, d_counts) = lz77.get_histogram(lstart, lend);
    ll_counts[256] = 1; /* End symbol. */

    let mut ll_lengths = [0u32; ZOPFLI_NUM_LL];
    let mut d_lengths = [0u32; ZOPFLI_NUM_D];
    length_limited_code_lengths_into(&ll_counts, 15, scratch, &mut ll_lengths);
    length_limited_code_lengths_into(&d_counts, 15, scratch, &mut d_lengths);

    patch_distance_codes_for_buggy_decoders(&mut d_lengths[..]);

    try_optimize_huffman_for_rle_with_scratch(
        lz77,
        lstart,
        lend,
        &ll_counts,
        &d_counts,
        &ll_lengths,
        &d_lengths,
        enhanced,
        scratch,
    )
}

/// Calculates the bit lengths for the symbols for dynamic blocks.
/// Non-scratch version for callers outside the hot path.
fn get_dynamic_lengths(
    lz77: &Lz77Store,
    lstart: usize,
    lend: usize,
    enhanced: bool,
) -> (f64, Vec<u32>, Vec<u32>) {
    let mut scratch = HuffmanScratch::new();
    let (cost, ll, d) =
        get_dynamic_lengths_with_scratch(lz77, lstart, lend, enhanced, &mut scratch);
    (cost, ll.to_vec(), d.to_vec())
}

/// Adds all lit/len and dist codes from the lists as huffman symbols. Does not add
/// end code 256. `expected_data_size` is the uncompressed block size, used for
/// assert, but you can set it to `0` to not do the assertion.
#[allow(clippy::too_many_arguments)] // Not feasible to refactor in a more readable way
fn add_lz77_data<W: Write>(
    lz77: &Lz77Store,
    lstart: usize,
    lend: usize,
    expected_data_size: usize,
    ll_symbols: &[u32],
    ll_lengths: &[u32],
    d_symbols: &[u32],
    d_lengths: &[u32],
    bitwise_writer: &mut BitwiseWriter<W>,
) -> Result<(), Error> {
    let mut testlength = 0;

    for &item in &lz77.litlens[lstart..lend] {
        match item {
            LitLen::Literal(lit) => {
                let litlen = lit as usize;
                debug_assert!(litlen < 256);
                debug_assert!(ll_lengths[litlen] > 0);
                bitwise_writer.add_huffman_bits(ll_symbols[litlen], ll_lengths[litlen])?;
                testlength += 1;
            }
            LitLen::LengthDist(len, dist) => {
                let litlen = len as usize;
                assert!((3..=288).contains(&litlen)); // Eases inlining and gets rid of index bound checks below
                let lls = get_length_symbol(litlen);
                let ds = get_dist_symbol(dist) as usize;
                debug_assert!(ll_lengths[lls] > 0);
                debug_assert!(d_lengths[ds] > 0);
                bitwise_writer.add_huffman_bits(ll_symbols[lls], ll_lengths[lls])?;
                bitwise_writer.add_bits(
                    get_length_extra_bits_value(litlen),
                    get_length_extra_bits(litlen),
                )?;
                bitwise_writer.add_huffman_bits(d_symbols[ds], d_lengths[ds])?;
                bitwise_writer.add_bits(
                    u32::from(get_dist_extra_bits_value(dist)),
                    get_dist_extra_bits(dist),
                )?;
                testlength += litlen;
            }
        }
    }
    debug_assert!(expected_data_size == 0 || testlength == expected_data_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // Not feasible to refactor in a more readable way
fn add_lz77_block_auto_type<W: Write>(
    final_block: bool,
    in_data: &[u8],
    lz77: &Lz77Store,
    lstart: usize,
    lend: usize,
    expected_data_size: usize,
    enhanced: bool,
    bitwise_writer: &mut BitwiseWriter<W>,
    stop: &dyn Stop,
) -> Result<(), Error> {
    check_cancelled(stop)?;
    let uncompressedcost =
        calculate_block_size(lz77, lstart, lend, BlockType::Uncompressed, enhanced);
    let mut fixedcost = calculate_block_size(lz77, lstart, lend, BlockType::Fixed, enhanced);
    check_cancelled(stop)?;
    let dyncost = calculate_block_size(lz77, lstart, lend, BlockType::Dynamic, enhanced);

    /* Whether to perform the expensive calculation of creating an optimal block
    with fixed huffman tree to check if smaller. Only do this for small blocks or
    blocks which already are pretty good with fixed huffman tree. */
    let expensivefixed =
        check_cancelled(stop)? && ((lz77.size() < 1000) || fixedcost <= dyncost * 1.1);

    let mut fixedstore = Lz77Store::new();
    if lstart == lend {
        /* Smallest empty block is represented by fixed block */
        bitwise_writer.add_bits(u32::from(final_block), 1)?;
        bitwise_writer.add_bits(1, 2)?; /* btype 01 */
        bitwise_writer.add_bits(0, 7)?; /* end symbol has code 0000000 */
        return Ok(());
    }
    if expensivefixed {
        /* Recalculate the LZ77 with lz77_optimal_fixed */
        let instart = lz77.pos[lstart] as usize;
        let inend = instart + lz77.get_byte_range(lstart, lend);

        fixedstore = Lz77Store::with_capacity(inend - instart);
        lz77_optimal_fixed(
            &mut ZopfliLongestMatchCache::new(inend - instart),
            in_data,
            instart,
            inend,
            &mut fixedstore,
            stop,
        )
        .map_err(stop_to_error)?;
        fixedcost = calculate_block_size(
            &fixedstore,
            0,
            fixedstore.size(),
            BlockType::Fixed,
            enhanced,
        );
    }

    if uncompressedcost <= fixedcost && uncompressedcost <= dyncost {
        add_lz77_block(
            BlockType::Uncompressed,
            final_block,
            in_data,
            lz77,
            lstart,
            lend,
            expected_data_size,
            enhanced,
            bitwise_writer,
        )
    } else if fixedcost <= dyncost {
        if expensivefixed {
            add_lz77_block(
                BlockType::Fixed,
                final_block,
                in_data,
                &fixedstore,
                0,
                fixedstore.size(),
                expected_data_size,
                enhanced,
                bitwise_writer,
            )
        } else {
            add_lz77_block(
                BlockType::Fixed,
                final_block,
                in_data,
                lz77,
                lstart,
                lend,
                expected_data_size,
                enhanced,
                bitwise_writer,
            )
        }
    } else {
        add_lz77_block(
            BlockType::Dynamic,
            final_block,
            in_data,
            lz77,
            lstart,
            lend,
            expected_data_size,
            enhanced,
            bitwise_writer,
        )
    }
}

/// Zero-allocation version of `calculate_block_size` for the Dynamic case.
pub(crate) fn calculate_block_size_dynamic_with_scratch(
    lz77: &Lz77Store,
    lstart: usize,
    lend: usize,
    enhanced: bool,
    scratch: &mut HuffmanScratch,
) -> f64 {
    get_dynamic_lengths_with_scratch(lz77, lstart, lend, enhanced, scratch).0 + 3.0
}

/// Compute dynamic block cost from pre-computed symbol frequencies.
/// Used by the squeeze loop to avoid maintaining cumulative histograms.
/// Only valid for blocks large enough that the small-block fallback is not needed
/// (size > ZOPFLI_NUM_LL * 3 = 864).
pub(crate) fn calculate_block_cost_from_frequencies(
    ll_counts: &[usize; ZOPFLI_NUM_LL],
    d_counts: &[usize; ZOPFLI_NUM_D],
    enhanced: bool,
    scratch: &mut HuffmanScratch,
) -> (f64, f64) {
    let mut ll_lengths = [0u32; ZOPFLI_NUM_LL];
    let mut d_lengths = [0u32; ZOPFLI_NUM_D];
    length_limited_code_lengths_into(ll_counts, 15, scratch, &mut ll_lengths);
    length_limited_code_lengths_into(d_counts, 15, scratch, &mut d_lengths);

    patch_distance_codes_for_buggy_decoders(&mut d_lengths[..]);

    // Evaluate multiple RLE strategies for tree encoding optimization
    let try_strategy = |ll_c: &[usize; ZOPFLI_NUM_LL],
                        d_c: &[usize; ZOPFLI_NUM_D],
                        max_bits: usize,
                        scratch: &mut HuffmanScratch|
     -> (usize, usize) {
        let mut ll_lens = [0u32; ZOPFLI_NUM_LL];
        let mut d_lens = [0u32; ZOPFLI_NUM_D];
        length_limited_code_lengths_into(ll_c, max_bits, scratch, &mut ll_lens);
        length_limited_code_lengths_into(d_c, max_bits, scratch, &mut d_lens);
        patch_distance_codes_for_buggy_decoders(&mut d_lens[..]);
        let (standard_tree, tree) = calculate_tree_sizes(&ll_lens, &d_lens, enhanced, scratch);
        let data = block_symbol_cost_from_counts(ll_counts, d_counts, &ll_lens, &d_lens);
        (standard_tree + data, tree + data)
    };

    // Strategy A: Zopfli RLE at max_bits=15
    let mut ll_counts_a = *ll_counts;
    let mut d_counts_a = *d_counts;
    optimize_huffman_for_rle(&mut ll_counts_a);
    optimize_huffman_for_rle(&mut d_counts_a);
    let (standard_a, cost_a) = try_strategy(&ll_counts_a, &d_counts_a, 15, scratch);

    // Strategy C: raw counts (no RLE) at max_bits=15
    let (standard_raw, treesize_raw) =
        calculate_tree_sizes(&ll_lengths, &d_lengths, enhanced, scratch);
    let datasize_raw = block_symbol_cost_from_counts(ll_counts, d_counts, &ll_lengths, &d_lengths);
    let cost_raw = treesize_raw + datasize_raw;

    let standard_cost = standard_a.min(standard_raw + datasize_raw);
    let mut best_cost = cost_a.min(cost_raw);

    if enhanced {
        // Strategy B: Brotli-inspired RLE at max_bits=15
        let mut ll_counts_b = *ll_counts;
        let mut d_counts_b = *d_counts;
        optimize_huffman_for_rle_brotli(&mut ll_counts_b);
        optimize_huffman_for_rle_brotli(&mut d_counts_b);
        let (_, cost_b) = try_strategy(&ll_counts_b, &d_counts_b, 15, scratch);
        if cost_b < best_cost {
            best_cost = cost_b;
        }

        // Max-bits sweep on the best strategy's counts
        let (sweep_ll_c, sweep_d_c) = if best_cost == cost_a {
            (ll_counts_a, d_counts_a)
        } else if best_cost == cost_b {
            (ll_counts_b, d_counts_b)
        } else {
            (*ll_counts, *d_counts)
        };

        let mut prev_cost = best_cost;
        for max_bits in (9..=14).rev() {
            let (_, cost) = try_strategy(&sweep_ll_c, &sweep_d_c, max_bits, scratch);
            if cost < best_cost {
                best_cost = cost;
            }
            if cost > prev_cost {
                break;
            }
            prev_cost = cost;
        }
    }

    (standard_cost as f64 + 3.0, best_cost as f64 + 3.0)
}

/// Compute block symbol cost from pre-computed counts and lengths.
/// This is the "large block" path — no store access needed.
fn block_symbol_cost_from_counts(
    ll_counts: &[usize; ZOPFLI_NUM_LL],
    d_counts: &[usize; ZOPFLI_NUM_D],
    ll_lengths: &[u32],
    d_lengths: &[u32],
) -> usize {
    let mut result = 0u32;
    for i in 0..256 {
        result += ll_lengths[i] * ll_counts[i] as u32;
    }
    for i in 257..286 {
        result += ll_lengths[i] * ll_counts[i] as u32;
        result += (get_length_symbol_extra_bits(i) as usize * ll_counts[i]) as u32;
    }
    for i in 0..30 {
        result += d_lengths[i] * d_counts[i] as u32;
        result += (get_dist_symbol_extra_bits(i) as usize * d_counts[i]) as u32;
    }
    result += ll_lengths[256]; // end symbol
    result as usize
}

/// Compute fixed-Huffman block size (including 3-bit header) from pre-computed
/// symbol counts. Bit-exact with `calculate_block_size(..., BlockType::Fixed, _)`.
pub(crate) fn calculate_fixed_block_size_from_frequencies(
    ll_counts: &[usize; ZOPFLI_NUM_LL],
    d_counts: &[usize; ZOPFLI_NUM_D],
) -> f64 {
    3.0 + block_symbol_cost_from_counts(ll_counts, d_counts, &FIXED_TREE_LL, &FIXED_TREE_D) as f64
}

/// Zero-allocation version of `calculate_block_size_auto_type`.
pub fn calculate_block_size_auto_type_with_scratch(
    lz77: &Lz77Store,
    lstart: usize,
    lend: usize,
    enhanced: bool,
    scratch: &mut HuffmanScratch,
) -> f64 {
    let uncompressedcost =
        calculate_block_size(lz77, lstart, lend, BlockType::Uncompressed, enhanced);
    let fixedcost = if lz77.size() > 1000 {
        uncompressedcost
    } else {
        calculate_block_size(lz77, lstart, lend, BlockType::Fixed, enhanced)
    };
    let dyncost = calculate_block_size_dynamic_with_scratch(lz77, lstart, lend, enhanced, scratch);
    uncompressedcost.min(fixedcost).min(dyncost)
}

fn add_all_blocks<W: Write>(
    splitpoints: &[usize],
    lz77: &Lz77Store,
    final_block: bool,
    in_data: &[u8],
    enhanced: bool,
    bitwise_writer: &mut BitwiseWriter<W>,
    stop: &dyn Stop,
) -> Result<(), Error> {
    let mut last = 0;
    for &item in splitpoints {
        add_lz77_block_auto_type(
            false,
            in_data,
            lz77,
            last,
            item,
            0,
            enhanced,
            bitwise_writer,
            stop,
        )?;
        last = item;
    }
    add_lz77_block_auto_type(
        final_block,
        in_data,
        lz77,
        last,
        lz77.size(),
        0,
        enhanced,
        bitwise_writer,
        stop,
    )
}

/// Score the initial boundaries and the boundaries found on the optimized parse.
fn choose_split_layout(
    options: &Options,
    lz77: &Lz77Store,
    splitpoints: &mut Vec<usize>,
    phase_two_cost: f64,
    scratch: &mut HuffmanScratch,
    stop: &dyn Stop,
) -> Result<f64, Error> {
    if !check_cancelled(stop)? {
        return Ok(phase_two_cost);
    }
    let mut alternative = Vec::with_capacity(splitpoints.len());
    blocksplit_lz77(lz77, options.maximum_block_splits, &mut alternative, stop)
        .map_err(stop_to_error)?;
    if !check_cancelled(stop)? {
        return Ok(phase_two_cost);
    }

    let mut last = 0;
    let mut alternate = 0.0;
    for end in alternative
        .iter()
        .copied()
        .chain(core::iter::once(lz77.size()))
    {
        if !check_cancelled(stop)? {
            return Ok(phase_two_cost);
        }
        alternate +=
            calculate_block_size_auto_type_with_scratch(lz77, last, end, options.enhanced, scratch);
        last = end;
    }
    if alternate < phase_two_cost {
        *splitpoints = alternative;
        Ok(alternate)
    } else {
        Ok(phase_two_cost)
    }
}

fn blocksplit_attempt<W: Write>(
    options: &Options,
    final_block: bool,
    in_data: &[u8],
    instart: usize,
    inend: usize,
    bitwise_writer: &mut BitwiseWriter<W>,
    stop: &dyn Stop,
) -> Result<bool, Error> {
    let mut totalcost = 0.0;
    let mut standard_cost = 0.0;
    let mut lz77 = Lz77Store::with_capacity(inend - instart);

    /* byte coordinates rather than lz77 index */
    let mut splitpoints_uncompressed = Vec::with_capacity(options.maximum_block_splits as usize);

    blocksplit(
        in_data,
        instart,
        inend,
        options.maximum_block_splits,
        &mut splitpoints_uncompressed,
        stop,
    )
    .map_err(stop_to_error)?;
    let npoints = splitpoints_uncompressed.len();
    let mut splitpoints = Vec::with_capacity(npoints);
    // With more than one split, the standard parse may offer better
    // boundaries after encodable-cost selection. Reuse its DP passes.
    let keep_standard =
        options.enhanced && npoints > 1 && options.effective_iteration_count() >= 64;
    let mut standard_layout =
        keep_standard.then(|| (Lz77Store::new(), Vec::with_capacity(npoints)));

    // Build all block ranges: one per split point boundary, plus the final segment.
    let mut ranges = Vec::with_capacity(npoints + 1);
    let mut last = instart;
    for &item in &splitpoints_uncompressed {
        ranges.push((last, item));
        last = item;
    }
    ranges.push((last, inend));

    let mut scratch = HuffmanScratch::new();
    let mut fully_optimized = true;

    let parse = |(start, end): (usize, usize)| -> Result<crate::squeeze::OptimalParses, Error> {
        if !check_cancelled(stop)? {
            // Budget already expired in an earlier phase/block: skip match
            // cache allocation and emit literals directly to finish quickly.
            let mut store = Lz77Store::with_capacity(end - start);
            for (pos, &b) in in_data.iter().enumerate().take(end).skip(start) {
                store.lit_len_dist(u16::from(b), 0, pos);
            }
            return Ok(crate::squeeze::OptimalParses {
                best: store,
                standard: None,
                fully_optimized: false,
            });
        }
        lz77_optimal(
            &mut ZopfliLongestMatchCache::new(end - start),
            in_data,
            start,
            end,
            options.effective_iteration_count(),
            options.effective_iterations_without_improvement(),
            options.enhanced,
            keep_standard,
            stop,
        )
        .map_err(stop_to_error)
    };
    let mut append = |i: usize, parsed: crate::squeeze::OptimalParses| -> Result<(), Error> {
        let within_budget = check_cancelled(stop)?;
        fully_optimized &= parsed.fully_optimized;
        let store = parsed.best;
        if within_budget && npoints > 1 {
            totalcost += calculate_block_size_auto_type_with_scratch(
                &store,
                0,
                store.size(),
                options.enhanced,
                &mut scratch,
            );
        }
        debug_assert!(instart == inend || store.size() > 0);
        for (&item, &pos) in store.litlens.iter().zip(&store.pos) {
            lz77.append_store_item(item, pos as usize);
        }
        if i + 1 < ranges.len() {
            splitpoints.push(lz77.size());
        }
        if let Some(store) = parsed.standard {
            if let Some((combined, points)) = &mut standard_layout {
                if within_budget && npoints > 1 {
                    standard_cost += calculate_block_size_auto_type_with_scratch(
                        &store,
                        0,
                        store.size(),
                        options.enhanced,
                        &mut scratch,
                    );
                }
                for (&item, &pos) in store.litlens.iter().zip(&store.pos) {
                    combined.append_store_item(item, pos as usize);
                }
                if i + 1 < ranges.len() {
                    points.push(combined.size());
                }
            }
        } else {
            // Any block without a standard parse makes the combined standard
            // layout incomplete; discard it so it cannot be selected even under
            // a non-monotonic Stop token.
            standard_layout = None;
        }
        Ok(())
    };

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let results: Vec<_> = ranges
            .par_iter()
            .copied()
            .map(parse)
            .collect::<Result<_, _>>()?;
        for (i, parsed) in results.into_iter().enumerate() {
            append(i, parsed)?;
        }
    }
    // Sequential compression drops the match cache before starting the next block.
    #[cfg(not(feature = "parallel"))]
    for (i, range) in ranges.iter().copied().enumerate() {
        append(i, parse(range)?)?;
    }

    if npoints > 1 && check_cancelled(stop)? {
        let cost = choose_split_layout(
            options,
            &lz77,
            &mut splitpoints,
            totalcost,
            &mut scratch,
            stop,
        )?;
        if let Some((standard, mut standard_points)) = standard_layout
            && standard.litlens != lz77.litlens
            && check_cancelled(stop)?
        {
            let alternate = choose_split_layout(
                options,
                &standard,
                &mut standard_points,
                standard_cost,
                &mut scratch,
                stop,
            )?;
            if alternate < cost {
                lz77 = standard;
                splitpoints = standard_points;
            }
        }
    }

    add_all_blocks(
        &splitpoints,
        &lz77,
        final_block,
        in_data,
        options.enhanced,
        bitwise_writer,
        stop,
    )?;
    Ok(check_cancelled(stop)? && fully_optimized)
}

/// Since an uncompressed block can be max 65535 in size, it actually adds
/// multiple blocks if needed.
fn add_non_compressed_block<W: Write>(
    final_block: bool,
    in_data: &[u8],
    instart: usize,
    inend: usize,
    bitwise_writer: &mut BitwiseWriter<W>,
) -> Result<(), Error> {
    let in_data = &in_data[instart..inend];

    let in_data_chunks = in_data.chunks(65535).size_hint().0;

    for (chunk, is_final) in in_data
        .chunks(65535)
        .flag_last()
        // Make sure that we output at least one chunk if this is the final block
        .chain(iter::once((&[][..], true)))
        .take(if final_block {
            cmp::max(in_data_chunks, 1)
        } else {
            in_data_chunks
        })
    {
        let blocksize = chunk.len();
        let nlen = !blocksize;

        bitwise_writer.add_bit(u8::from(final_block && is_final))?;
        /* BTYPE 00 */
        bitwise_writer.add_bit(0)?;
        bitwise_writer.add_bit(0)?;

        bitwise_writer.finish_partial_bits()?;

        bitwise_writer.add_byte((blocksize % 256) as u8)?;
        bitwise_writer.add_byte(((blocksize / 256) % 256) as u8)?;
        bitwise_writer.add_byte((nlen % 256) as u8)?;
        bitwise_writer.add_byte(((nlen / 256) % 256) as u8)?;

        bitwise_writer.add_bytes(chunk)?;
    }

    Ok(())
}

struct BitwiseWriter<W> {
    buf: u64,
    bp: u32,
    len: usize,
    out: W,
}

impl<W: Write> BitwiseWriter<W> {
    const fn new(out: W) -> Self {
        Self {
            buf: 0,
            bp: 0,
            len: 0,
            out,
        }
    }

    const fn bytes_written(&self) -> usize {
        self.len + if self.bp > 0 { 1 } else { 0 }
    }

    /// For when you want to add a full byte.
    fn add_byte(&mut self, byte: u8) -> Result<(), Error> {
        self.add_bytes(&[byte])
    }

    /// For adding a slice of bytes.
    fn add_bytes(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.len += bytes.len();
        self.out.write_all(bytes)
    }

    fn add_bit(&mut self, bit: u8) -> Result<(), Error> {
        self.add_bits(u32::from(bit), 1)
    }

    fn add_bits(&mut self, symbol: u32, length: u32) -> Result<(), Error> {
        self.buf |= (symbol as u64) << self.bp;
        self.bp += length;
        self.flush_bits()
    }

    /// Adds bits, like `add_bits`, but the order is inverted. The deflate specification
    /// uses both orders in one standard.
    fn add_huffman_bits(&mut self, symbol: u32, length: u32) -> Result<(), Error> {
        // Reverse bit order: Huffman codes are stored MSB-first
        let reversed = symbol.reverse_bits() >> (32 - length);
        self.add_bits(reversed, length)
    }

    /// Flush all complete bytes from the bit buffer.
    fn flush_bits(&mut self) -> Result<(), Error> {
        let full_bytes = (self.bp / 8) as usize;
        if full_bytes > 0 {
            let bytes = self.buf.to_le_bytes();
            self.out.write_all(&bytes[..full_bytes])?;
            self.len += full_bytes;
            let shift = (full_bytes as u32) * 8;
            self.buf >>= shift;
            self.bp -= shift;
        }
        Ok(())
    }

    fn finish_partial_bits(&mut self) -> Result<(), Error> {
        if self.bp != 0 {
            let byte = (self.buf & 0xFF) as u8;
            self.add_bytes(&[byte])?;
            self.buf = 0;
            self.bp = 0;
        }
        Ok(())
    }
}

fn set_counts_to_count(counts: &mut [usize], count: usize, i: usize, stride: usize) {
    for c in &mut counts[(i - stride)..i] {
        *c = count;
    }
}

#[cfg(test)]
mod test {
    use miniz_oxide::inflate;

    use super::*;

    #[test]
    fn test_set_counts_to_count() {
        let mut counts = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let count = 100;
        let i = 8;
        let stride = 5;

        set_counts_to_count(&mut counts, count, i, stride);

        assert_eq!(counts, vec![0, 1, 2, 100, 100, 100, 100, 100, 8, 9]);
    }

    #[test]
    fn weird_encoder_write_size_combinations_works() {
        let mut compressed_data = vec![];

        let default_options = Options::default();
        let mut encoder = DeflateEncoder::new(default_options, &mut compressed_data);

        encoder.write_all(&[0]).unwrap();
        encoder.write_all(&[]).unwrap();
        encoder.write_all(&[1, 2]).unwrap();
        encoder.write_all(&[]).unwrap();
        encoder.write_all(&[]).unwrap();
        encoder.write_all(&[3]).unwrap();
        encoder.write_all(&[4]).unwrap();

        encoder.finish().unwrap();

        let decompressed_data = inflate::decompress_to_vec(&compressed_data)
            .expect("Could not inflate compressed stream");

        assert_eq!(
            &[0, 1, 2, 3, 4][..],
            decompressed_data,
            "Decompressed data should match input data"
        );
    }
}
