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
