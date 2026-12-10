# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zenzop/latest?style=flat-square)](https://github.com/imazen/zenzop/releases)

## [Unreleased]

### QUEUED BREAKING CHANGES

(none)

## [0.4.3] - 2026-12-10

### Added

- `Options::iteration_cap` (`DEFAULT_MAX_ITERATIONS = 1000`), `Options::with_iteration_cap`, `Options::effective_iteration_count`, and `Options::effective_iterations_without_improvement` to prevent unbounded compute-DoS from pathological `u64::MAX` iteration configs (#2).
- Versioned public-API surface snapshots (`docs/public-api/zenzop.txt`), verified via `just api-doc-check`.
- Standalone `cargo-fuzz` round-trip harness under `fuzz/`.

### Fixed

- **Default Zopfli byte-for-byte parity:** Restored exact upstream C/Rust Zopfli output across all default-mode inputs — including `> 32 KiB` long-run streams (`master-block-size-zeros.bin.gz`) — by replaying iteration-0 `skip_hash` long-run (`same > 516`) 258-byte jumps on cached iterations, keeping `f64` cost tables, initializing `bestcost` to `INFINITY` (reserving greedy solely as a zero-iteration timeout fallback), and returning immediately on incomplete greedy parses.
- **Encoder `Drop` safety:** Track fatal `write()`/`finish()` errors on `DeflateEncoder` so dropping an errored `DeflateEncoder`, `GzipEncoder`, or `ZlibEncoder` never emits a duplicate final block or bogus wrapper trailer.
- **Block splitting & `compress()` chunk independence:** Treat `maximum_block_splits = 0` as unlimited (#3/#4); invalidate `blocksplit_attempt`'s combined `standard_layout` whenever any block returns `standard == None` (e.g. non-monotonic timeout); fill exact `ZOPFLI_MASTER_BLOCK_SIZE` (1,000,000-byte) chunks in `compress()` via an `ErrorKind::Interrupted`-safe read loop so output does not depend on `Read::read()` chunking (#8).
- **Cooperative `Stop` cancellation responsiveness:** Poll `Stop` inside `get_best_lengths` (128-position stride, 32K chain steps, hash warmup), `find_longest_match`, `greedy` warmup and strides, and `blocksplit`/`blocksplit_lz77`/`find_minimum`, and skip extra split passes on `TimedOut`. Measured worst-case poll gap on 4 MiB mixed input dropped from ~1.15 s to ~28 ms with byte-identical output (#6).

### Changed

- **Enhanced mode & block-split speed:** Score parses from the standard search trajectory with expanded Huffman search in `enhanced` mode, reuse the standard parse for alternate split layouts at `>= 64` iterations, deduplicate precode run-length flags, and use chunked prefix-sum `SplitHistograms` for faster split cost queries.
- **Dependencies, README & packaging:** Upgrade `zenflate` `0.4.1` → `0.6.0` (updating `Adler32Hasher` to `update`/`finalize`), bump `enough` to `0.4.5`, `log` to `0.4.35`, and dev-deps (`zenbench` `0.1.12`, `proptest` `1.12.0`, `proptest-derive` `0.9.0`, `zopfli` `0.8.4`). Refresh `README.md` (`README.crates.md` split, status & supply-chain notes, iteration tuning docs), exclude `tests/`, `examples/`, `apidoc/`, `assets/`, `codecov.yml`, and `benches/` from published `.crate` tarballs, add release-tag CI triggers and repository-owner guards, and update `actions/checkout` to `v7`.

## [0.4.2] - 2026-03-29

### Changed

- Standardized README badges, crate index, and upstream contribution note; migrated benchmark harness from `criterion` to `zenbench` `0.1.2`.

## 0.4.1 (2026-03-25)

### Changed
- Bumped `enough` 0.4 → 0.4.2
- Bumped `zenflate` 0.3 → 0.3.0 (full version specifier)

### Internal
- Added justfile
- Commented out nightly-only rustfmt options

## 0.4.0 (2026-03-05)

Initial public release.
