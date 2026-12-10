use core::num::NonZeroU64;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use zenzop::{
    BlockType, DeflateEncoder, Format, GzipEncoder, Options, Stop, StopReason, ZlibEncoder,
};

#[derive(arbitrary::Arbitrary, Debug)]
pub struct Input {
    iters_sel: u8,
    max_splits: u8,
    block_type: u8,
    enhanced: bool,
    mode: u8,
    stop_after: u8,
    cuts: Vec<u8>,
    data: Vec<u8>,
}

struct StopAfter {
    remaining: AtomicUsize,
    reason: StopReason,
}

impl Stop for StopAfter {
    fn check(&self) -> Result<(), StopReason> {
        match self.remaining.load(Relaxed) {
            0 => Err(self.reason),
            n => {
                self.remaining.store(n - 1, Relaxed);
                Ok(())
            }
        }
    }
}

fn verify_deflate(compressed: &[u8], expected: &[u8], what: &str) {
    let mz = miniz_oxide::inflate::decompress_to_vec(compressed)
        .unwrap_or_else(|e| panic!("{what}: miniz deflate decode failed: {e:?}"));
    assert_eq!(mz, expected, "{what}: miniz deflate mismatch");

    let mut out = vec![0u8; expected.len()];
    let r = zenflate::Decompressor::new()
        .deflate_decompress(compressed, &mut out, enough::Unstoppable)
        .unwrap_or_else(|e| panic!("{what}: zenflate deflate decode failed: {e:?}"));
    assert_eq!(
        &out[..r.output_written],
        expected,
        "{what}: zenflate deflate mismatch"
    );
}

fn verify_zlib(compressed: &[u8], expected: &[u8], what: &str) {
    let mz = miniz_oxide::inflate::decompress_to_vec_zlib(compressed)
        .unwrap_or_else(|e| panic!("{what}: miniz zlib decode failed: {e:?}"));
    assert_eq!(mz, expected, "{what}: miniz zlib mismatch");

    let mut out = vec![0u8; expected.len()];
    let r = zenflate::Decompressor::new()
        .zlib_decompress(compressed, &mut out, enough::Unstoppable)
        .unwrap_or_else(|e| panic!("{what}: zenflate zlib decode failed: {e:?}"));
    assert_eq!(
        &out[..r.output_written],
        expected,
        "{what}: zenflate zlib mismatch"
    );
}

fn verify_gzip(compressed: &[u8], expected: &[u8], what: &str) {
    let mut out = vec![0u8; expected.len()];
    let r = zenflate::Decompressor::new()
        .gzip_decompress(compressed, &mut out, enough::Unstoppable)
        .unwrap_or_else(|e| panic!("{what}: zenflate gzip decode failed: {e:?}"));
    assert_eq!(
        &out[..r.output_written],
        expected,
        "{what}: zenflate gzip mismatch"
    );
}

pub fn check(input: &Input) {
    // Cap input length so high-iteration fuzz cases stay well below timeouts.
    if input.data.len() > 64 * 1024 {
        return;
    }

    let iters: u64 = match input.iters_sel % 8 {
        0 => 1,
        1 => 2,
        2 => 3,
        3 => 5,
        4 => 15,
        // Exercise high-iteration `keep_standard` (>= 64) on small inputs.
        5 if input.data.len() <= 8 * 1024 => 64,
        _ => 1 + u64::from(input.iters_sel % 4),
    };
    let max_splits: u16 = match input.max_splits % 5 {
        0 => 0, // unlimited
        1 => 1,
        2 => 4,
        3 => 15,
        _ => u16::from(input.max_splits),
    };
    let block_type = match input.block_type % 4 {
        0 => BlockType::Uncompressed,
        1 => BlockType::Fixed,
        _ => BlockType::Dynamic,
    };

    let mut opts = Options::default();
    opts.iteration_count = NonZeroU64::new(iters).unwrap();
    opts.maximum_block_splits = max_splits;
    opts.block_type = block_type;
    opts.enhanced = input.enhanced;

    let data = &input.data;
    let label = format!(
        "iters={iters} splits={max_splits} btype={block_type:?} enh={} len={}",
        opts.enhanced,
        data.len()
    );

    match input.mode % 5 {
        0 => {
            // Whole-stream Deflate, Zlib, Gzip roundtrip + dual-decoder check.
            let mut out = Vec::new();
            zenzop::compress(opts, Format::Deflate, data.as_slice(), &mut out).unwrap();
            verify_deflate(&out, data, &label);

            let mut zout = Vec::new();
            zenzop::compress(opts, Format::Zlib, data.as_slice(), &mut zout).unwrap();
            verify_zlib(&zout, data, &label);

            let mut gout = Vec::new();
            zenzop::compress(opts, Format::Gzip, data.as_slice(), &mut gout).unwrap();
            verify_gzip(&gout, data, &label);
        }
        1 => {
            // Byte-exact parity with upstream Rust `zopfli` in default mode.
            if data.len() > 16 * 1024 || iters > 15 {
                return;
            }
            let mut std_opts = Options::default();
            std_opts.iteration_count = NonZeroU64::new(iters).unwrap();
            std_opts.maximum_block_splits = max_splits;
            std_opts.block_type = BlockType::Dynamic;
            std_opts.enhanced = false;

            let mut actual = Vec::new();
            zenzop::compress(std_opts, Format::Deflate, data.as_slice(), &mut actual).unwrap();

            let mut expected = Vec::new();
            let upstream_opts = zopfli::Options {
                iteration_count: NonZeroU64::new(iters).unwrap(),
                maximum_block_splits: max_splits,
                ..zopfli::Options::default()
            };
            zopfli::compress(
                upstream_opts,
                zopfli::Format::Deflate,
                data.as_slice(),
                &mut expected,
            )
            .unwrap();
            assert_eq!(actual, expected, "{label}: upstream zopfli parity");
        }
        2 => {
            // Chunked / 1-byte / empty streaming writes across encoders.
            let mut pos = 0usize;
            let mut out = Vec::new();
            let mut enc = DeflateEncoder::new(opts, &mut out);
            for &c in input.cuts.iter().take(64) {
                if pos >= data.len() {
                    break;
                }
                let step = usize::from(c);
                let end = (pos + step).min(data.len());
                enc.write_all(&data[pos..end]).unwrap();
                pos = end;
            }
            if pos < data.len() {
                enc.write_all(&data[pos..]).unwrap();
            }
            enc.finish().unwrap();
            verify_deflate(&out, data, &format!("{label} chunked deflate"));

            let mut zout = Vec::new();
            let mut zenc = ZlibEncoder::new(opts, &mut zout).unwrap();
            zenc.write_all(data).unwrap();
            zenc.finish().unwrap();
            verify_zlib(&zout, data, &format!("{label} chunked zlib"));

            let mut gout = Vec::new();
            let mut genc = GzipEncoder::new(opts, &mut gout).unwrap();
            genc.write_all(data).unwrap();
            genc.finish().unwrap();
            verify_gzip(&gout, data, &format!("{label} chunked gzip"));
        }
        3 => {
            // Soft deadline (`TimedOut`) must always produce a valid stream.
            let stop = StopAfter {
                remaining: AtomicUsize::new(usize::from(input.stop_after)),
                reason: StopReason::TimedOut,
            };
            let mut enc = DeflateEncoder::with_stop(opts, Vec::new(), stop);
            enc.write_all(data).unwrap();
            let out = enc.finish().unwrap().into_inner();
            verify_deflate(&out, data, &format!("{label} timed_out"));
        }
        _ => {
            // Hard cancellation (`Cancelled`): must abort cleanly without panicking on Drop.
            let stop = StopAfter {
                remaining: AtomicUsize::new(usize::from(input.stop_after % 16)),
                reason: StopReason::Cancelled,
            };
            let mut enc = DeflateEncoder::with_stop(opts, Vec::new(), stop);
            if enc.write_all(data).is_ok() {
                if let Ok(res) = enc.finish() {
                    verify_deflate(
                        &res.into_inner(),
                        data,
                        &format!("{label} cancel-completed"),
                    );
                }
            }
        }
    }
}
