#![cfg(feature = "std")]
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use zenzop::{BlockType, DeflateEncoder, Options, Stop, StopReason};

struct StopAfter {
    remaining: AtomicUsize,
    reason: StopReason,
}
impl Stop for StopAfter {
    fn check(&self) -> Result<(), StopReason> {
        let mut cur = self.remaining.load(Ordering::Relaxed);
        loop {
            let Some(next) = cur.checked_sub(1) else {
                return Err(self.reason);
            };
            match self.remaining.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(()),
                Err(observed) => cur = observed,
            }
        }
    }
}

#[test]
fn deadlines_finish_valid_streams_and_cancellation_aborts() {
    let input: Vec<u8> = (0..8192).map(|i| ((i * 13 + i / 31) % 251) as u8).collect();
    for block_type in [BlockType::Dynamic, BlockType::Fixed] {
        for after in [0, 1, 3, 12, 40] {
            for reason in [StopReason::TimedOut, StopReason::Cancelled] {
                let mut options = Options::default();
                options.block_type = block_type;
                let stop = StopAfter {
                    remaining: AtomicUsize::new(after),
                    reason,
                };
                let mut encoder = DeflateEncoder::with_stop(options, Vec::new(), stop);
                encoder.write_all(&input).unwrap();
                let result = encoder.finish();
                if reason == StopReason::Cancelled {
                    assert!(result.is_err(), "block={block_type:?}, after={after}");
                } else {
                    let result = result.expect("deadline must still finish the stream");
                    assert!(!result.fully_optimized());
                    assert_eq!(
                        miniz_oxide::inflate::decompress_to_vec(&result.into_inner()).unwrap(),
                        input
                    );
                }
            }
        }
    }
}

/// Multi-block input with a tight deadline must still emit a valid stream
/// quickly without allocating/running full squeeze passes on remaining blocks.
#[test]
fn multi_block_deadline_finishes_valid_and_cancel_aborts() {
    let mut input = Vec::with_capacity(16 * 1024);
    input.extend(std::iter::repeat_n(b'A', 4096));
    input.extend((0..4096u32).map(|i| i.wrapping_mul(2_654_435_761) as u8));
    input.extend(std::iter::repeat_n(b'Z', 4096));
    input.extend((0..4096u32).map(|i| (i % 5) as u8));

    for after in [5, 25, 100] {
        let stop = StopAfter {
            remaining: AtomicUsize::new(after),
            reason: StopReason::TimedOut,
        };
        let mut encoder = DeflateEncoder::with_stop(Options::default(), Vec::new(), stop);
        encoder.write_all(&input).unwrap();
        let result = encoder.finish().expect("deadline must finish valid stream");
        assert!(!result.fully_optimized());
        assert_eq!(
            miniz_oxide::inflate::decompress_to_vec(&result.into_inner()).unwrap(),
            input
        );

        let cancel = StopAfter {
            remaining: AtomicUsize::new(after),
            reason: StopReason::Cancelled,
        };
        let mut encoder = DeflateEncoder::with_stop(Options::default(), Vec::new(), cancel);
        encoder.write_all(&input).unwrap();
        assert!(encoder.finish().is_err());
    }
}

/// Default `zenzop` (`enhanced: false`) must be byte-for-byte identical to
/// upstream `zopfli` across:
/// - a >32 KiB block with an embedded >516-byte identical-byte run (exercises
///   `skip_hash` + `h.same` shortcut replay & window wraparound),
/// - flat/small blocks where greedy matches or beats iteration 0 (exercises
///   `bestcost = f64::INFINITY` parity),
/// - multi-region splittable inputs (exercises `SplitHistograms` and precode
///   flag deduplication).
#[test]
fn default_mode_matches_upstream_zopfli_byte_for_byte() {
    let mut run_in_large = Vec::with_capacity(42 * 1024);
    for i in 0..512u32 {
        run_in_large.push(((i * 17 + 3) & 0xFF) as u8);
    }
    run_in_large.resize(run_in_large.len() + 1400, 0x5Au8);
    let mut state = 0x1234_5678u32;
    while run_in_large.len() < 42 * 1024 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        run_in_large.push((state >> 24) as u8);
    }

    let flat_12k = vec![0u8; 12_963];
    let tiny_flat = b"AAAAAAAAAAAAAAAAAAAA".to_vec();

    let mut multi_region = Vec::with_capacity(12 * 1024);
    multi_region.extend(std::iter::repeat_n(b'A', 3000));
    multi_region.extend((0..3000u32).map(|i| ((i * 29 + i / 13) & 0xFF) as u8));
    multi_region.extend(std::iter::repeat_n(b'Z', 3000));
    multi_region.extend((0..3000u32).map(|i| (i % 7) as u8));

    let cases: &[(&str, &[u8])] = &[
        ("run_in_42k", &run_in_large),
        ("flat_12k", &flat_12k),
        ("tiny_flat", &tiny_flat),
        ("multi_region", &multi_region),
    ];

    for &(name, data) in cases {
        let mut expected = Vec::new();
        zopfli::compress(
            zopfli::Options::default(),
            zopfli::Format::Deflate,
            data,
            &mut expected,
        )
        .unwrap();

        let mut actual = Vec::new();
        zenzop::compress(
            Options::default(),
            zenzop::Format::Deflate,
            data,
            &mut actual,
        )
        .unwrap();

        assert_eq!(
            actual, expected,
            "default zenzop diverged from upstream zopfli on {name}"
        );

        // Also verify enhanced mode roundtrips cleanly on every case.
        let mut enh = Vec::new();
        let mut enh_opts = Options::default();
        enh_opts.enhanced = true;
        zenzop::compress(enh_opts, zenzop::Format::Deflate, data, &mut enh).unwrap();
        assert_eq!(
            miniz_oxide::inflate::decompress_to_vec(&enh).unwrap(),
            data,
            "enhanced zenzop failed roundtrip on {name}"
        );
    }

    // Also verify exact gzip parity on the 1,000,000-zero master-block fixture.
    let zeros_1m = vec![0u8; 1_000_000];
    let mut expected_gz = Vec::new();
    zopfli::compress(
        zopfli::Options::default(),
        zopfli::Format::Gzip,
        zeros_1m.as_slice(),
        &mut expected_gz,
    )
    .unwrap();
    let mut actual_gz = Vec::new();
    zenzop::compress(
        Options::default(),
        zenzop::Format::Gzip,
        zeros_1m.as_slice(),
        &mut actual_gz,
    )
    .unwrap();
    assert_eq!(
        actual_gz, expected_gz,
        "default zenzop diverged from upstream zopfli on 1M zeros (gzip)"
    );
}

/// Regression test: once `write()` or `finish()` fails (I/O error or
/// cancellation), `Drop` must NOT invoke `compress_chunk(true)` a second time
/// or emit a bogus wrapper trailer.
#[test]
fn finish_and_write_errors_do_not_double_emit_on_drop() {
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone)]
    struct FailOnceWriter {
        state: Rc<RefCell<(usize, usize, Vec<u8>)>>, // (fail_on_call, call_count, written)
    }

    impl FailOnceWriter {
        fn new(fail_on_call: usize) -> Self {
            Self {
                state: Rc::new(RefCell::new((fail_on_call, 0, Vec::new()))),
            }
        }
        fn calls(&self) -> usize {
            self.state.borrow().1
        }
    }

    impl Write for FailOnceWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let mut st = self.state.borrow_mut();
            st.1 += 1;
            if st.1 == st.0 {
                return Err(std::io::Error::other("transient write failure"));
            }
            st.2.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    // 1. DeflateEncoder::finish() fails on first write -> Drop must not write again.
    let writer = FailOnceWriter::new(1);
    {
        let mut opts = Options::default();
        opts.iteration_count = core::num::NonZeroU64::new(1).unwrap();
        let mut enc = DeflateEncoder::new(opts, writer.clone());
        enc.write_all(b"hello world hello world").unwrap();
        assert!(enc.finish().is_err());
    }
    assert_eq!(
        writer.calls(),
        1,
        "DeflateEncoder::drop wrote again after finish() failed"
    );

    // 2. DeflateEncoder::write() fails on chunk 1 -> Drop must not re-compress/emit.
    let writer = FailOnceWriter::new(1);
    {
        let mut opts = Options::default();
        opts.iteration_count = core::num::NonZeroU64::new(1).unwrap();
        let mut enc = DeflateEncoder::new(opts, writer.clone());
        enc.write_all(b"chunk one data").unwrap();
        assert!(enc.write(b"chunk two triggers chunk one").is_err());
    }
    assert_eq!(
        writer.calls(),
        1,
        "DeflateEncoder::drop wrote again after write() failed"
    );

    // 3. One-shot (non-latched) Cancel stop: finish() cancels on call 1,
    //    and Drop must NOT run a second compress_chunk(true) (which would succeed!).
    struct CancelOnce(AtomicUsize);
    impl Stop for CancelOnce {
        fn check(&self) -> Result<(), StopReason> {
            if self.0.fetch_add(1, Ordering::Relaxed) == 0 {
                Err(StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }
    let sink = FailOnceWriter::new(usize::MAX);
    {
        let mut opts = Options::default();
        opts.iteration_count = core::num::NonZeroU64::new(1).unwrap();
        let mut enc =
            DeflateEncoder::with_stop(opts, sink.clone(), CancelOnce(AtomicUsize::new(0)));
        enc.write_all(b"should be cancelled and never written")
            .unwrap();
        assert!(enc.finish().is_err());
    }
    assert_eq!(
        sink.calls(),
        0,
        "DeflateEncoder::drop re-ran compress_chunk after Cancelled finish()"
    );

    // 4. GzipEncoder and ZlibEncoder: write failure + Drop must not panic or
    //    append a trailer after the failed deflate chunk.
    #[cfg(feature = "gzip")]
    {
        // Call 1 writes the 10-byte gzip header; call 2 fails inside deflate chunk 1.
        let writer = FailOnceWriter::new(2);
        {
            let mut opts = Options::default();
            opts.iteration_count = core::num::NonZeroU64::new(1).unwrap();
            let mut enc = zenzop::GzipEncoder::new(opts, writer.clone()).unwrap();
            enc.write_all(b"chunk one").unwrap();
            assert!(enc.write(b"chunk two").is_err());
        }
        assert_eq!(
            writer.calls(),
            2,
            "GzipEncoder::drop wrote after deflate write() failed"
        );
    }

    #[cfg(feature = "zlib")]
    {
        // Call 1 writes the 2-byte zlib header; call 2 fails inside deflate chunk 1.
        let writer = FailOnceWriter::new(2);
        {
            let mut opts = Options::default();
            opts.iteration_count = core::num::NonZeroU64::new(1).unwrap();
            let mut enc = zenzop::ZlibEncoder::new(opts, writer.clone()).unwrap();
            enc.write_all(b"chunk one").unwrap();
            assert!(enc.write(b"chunk two").is_err());
        }
        assert_eq!(
            writer.calls(),
            2,
            "ZlibEncoder::drop wrote after deflate write() failed"
        );
    }
}

/// Regression test: in `enhanced` mode with `npoints > 1` and `iters >= 64`,
/// if any block times out (`parsed.standard == None`), the combined
/// `standard_layout` must be invalidated so even a non-monotonic `Stop` token
/// can never select a truncated `Lz77Store` and drop blocks.
#[test]
fn enhanced_high_iter_non_monotonic_timeout_never_drops_blocks() {
    struct PulseTimeout {
        calls: AtomicUsize,
        lo: usize,
        hi: usize,
    }
    impl Stop for PulseTimeout {
        fn check(&self) -> Result<(), StopReason> {
            let n = self.calls.fetch_add(1, Ordering::Relaxed);
            if (self.lo..self.hi).contains(&n) {
                Err(StopReason::TimedOut)
            } else {
                Ok(())
            }
        }
    }

    // Distinct regions so blocksplit produces npoints > 1.
    let mut input = Vec::with_capacity(12 * 1024);
    input.extend(std::iter::repeat_n(b'A', 3000));
    input.extend((0..3000u32).map(|i| i.wrapping_mul(2_654_435_761) as u8));
    input.extend(std::iter::repeat_n(b'Z', 3000));
    input.extend((0..3000u32).map(|i| (i % 5) as u8));

    let mut opts = Options::default();
    opts.enhanced = true;
    opts.iteration_count = core::num::NonZeroU64::new(64).unwrap();

    // Try several timeout windows so at least one hits after block 0 finishes
    // its standard parse and before block 1 finishes, then returns Ok(()) at
    // layout selection.
    for &(lo, hi) in &[(200, 450), (400, 700), (600, 950)] {
        let stop = PulseTimeout {
            calls: AtomicUsize::new(0),
            lo,
            hi,
        };
        let mut enc = DeflateEncoder::with_stop(opts, Vec::new(), stop);
        enc.write_all(&input).unwrap();
        let out = enc.finish().unwrap().into_inner();
        let decoded = miniz_oxide::inflate::decompress_to_vec(&out).unwrap();
        assert_eq!(
            decoded, input,
            "non-monotonic TimedOut window {lo}..{hi} corrupted output"
        );
    }
}

/// 1-byte streaming writes and interleaved empty writes across every
/// `BlockType` and format, verifying valid roundtrip decompression.
#[test]
fn one_byte_streaming_writes_all_block_types_and_formats() {
    let input: Vec<u8> = (0..257u16)
        .map(|i| if i % 11 < 4 { b'A' } else { (i * 37) as u8 })
        .collect();

    for block_type in [
        BlockType::Uncompressed,
        BlockType::Fixed,
        BlockType::Dynamic,
    ] {
        for enhanced in [false, true] {
            let mut opts = Options::default();
            opts.block_type = block_type;
            opts.enhanced = enhanced;
            opts.iteration_count = core::num::NonZeroU64::new(2).unwrap();

            // Raw DEFLATE
            let mut out = Vec::new();
            let mut enc = DeflateEncoder::new(opts, &mut out);
            for (i, b) in input.chunks(1).enumerate() {
                if i % 17 == 0 {
                    assert_eq!(enc.write(&[]).unwrap(), 0);
                }
                enc.write_all(b).unwrap();
            }
            enc.finish().unwrap();
            assert_eq!(
                miniz_oxide::inflate::decompress_to_vec(&out).unwrap(),
                input,
                "deflate 1B stream block={block_type:?} enhanced={enhanced}"
            );

            // Zlib
            #[cfg(feature = "zlib")]
            {
                let mut zout = Vec::new();
                let mut zenc = zenzop::ZlibEncoder::new(opts, &mut zout).unwrap();
                for b in input.chunks(1) {
                    zenc.write_all(b).unwrap();
                }
                zenc.finish().unwrap();
                assert_eq!(
                    miniz_oxide::inflate::decompress_to_vec_zlib(&zout).unwrap(),
                    input,
                    "zlib 1B stream block={block_type:?} enhanced={enhanced}"
                );
            }

            // Gzip
            #[cfg(feature = "gzip")]
            {
                let mut gout = Vec::new();
                let mut genc = zenzop::GzipEncoder::new(opts, &mut gout).unwrap();
                for b in input.chunks(1) {
                    genc.write_all(b).unwrap();
                }
                genc.finish().unwrap();
                let mut back = vec![0u8; input.len()];
                let r = zenflate::Decompressor::new()
                    .gzip_decompress(&gout, &mut back, enough::Unstoppable)
                    .unwrap();
                assert_eq!(
                    &back[..r.output_written],
                    &input[..],
                    "gzip 1B stream block={block_type:?} enhanced={enhanced}"
                );
            }
        }
    }
}

/// Multi-master-block (`> 1 MiB`) mixed incompressible -> compressible ->
/// incompressible (`RAW -> CMP -> RAW`) roundtrip across formats and modes.
#[test]
fn multi_master_block_over_1mib_raw_cmp_roundtrip() {
    let mut x = 0x5eed_cafe_1234_5678u64;
    let mut next_byte = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x as u8
    };

    // 1.15 MiB spanning the 1 MiB ZOPFLI_MASTER_BLOCK_SIZE boundary with
    // alternating high-entropy noise (triggers stored blocks) and repetitive
    // compressible stretches.
    let mut data = Vec::with_capacity(1_200_000);
    data.extend((0..300_000).map(|_| next_byte()));
    data.extend(std::iter::repeat_n(b'Z', 300_000));
    data.extend((0..450_000).map(|_| next_byte()));
    for i in 0..150_000usize {
        data.push(b"the quick brown fox jumps over the lazy dog\n"[i % 44]);
    }

    let mut opts = Options::default();
    opts.iteration_count = core::num::NonZeroU64::new(1).unwrap();
    opts.maximum_block_splits = 4;

    for enhanced in [false, true] {
        opts.enhanced = enhanced;

        let mut deflate = Vec::new();
        zenzop::compress(opts, zenzop::Format::Deflate, data.as_slice(), &mut deflate).unwrap();
        assert_eq!(
            miniz_oxide::inflate::decompress_to_vec(&deflate).unwrap(),
            data,
            "1.2MB deflate enhanced={enhanced}"
        );

        #[cfg(feature = "gzip")]
        {
            let mut gzip = Vec::new();
            zenzop::compress(opts, zenzop::Format::Gzip, data.as_slice(), &mut gzip).unwrap();
            let mut back = vec![0u8; data.len()];
            let r = zenflate::Decompressor::new()
                .gzip_decompress(&gzip, &mut back, enough::Unstoppable)
                .unwrap();
            assert_eq!(r.output_written, data.len());
            assert!(back == data, "1.2MB gzip enhanced={enhanced}");
        }
    }
}
