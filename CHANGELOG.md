# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zenzop/latest?style=flat-square)](https://github.com/imazen/zenzop/releases)

## Unreleased

### Compression

- Enhanced mode scores parses from the standard search trajectory with its
  expanded Huffman search. The final refinement uses the winning parse's
  frequencies. At 64 or more iterations, streams with multiple split points
  can reuse the standard parse for an alternate block layout.

### Known issues
- **`Dependabot Updates` has shown one failed run since 2026-04-22. Its error
  text is unrecoverable, but the trigger is identified and the condition is
  verified absent — and it is not fixable from inside this repository.**
  Investigated 2026-08-29; the "what triggered it / does it still apply"
  half was answered later the same day by a cross-repo sweep (see the
  follow-up paragraph). The facts: exactly two Dependabot runs exist (`2026-04-14`
  success, `2026-04-22` failure — "cargo in /. for rand"), both `event:
  dynamic`, i.e. GitHub-side jobs with no workflow file in this repo. Their logs
  are past retention (`/actions/runs/24804827867/logs` → HTTP 410), so the
  actual error is gone and cannot be recovered. There is **no**
  `.github/dependabot.yml`; version updates are configured through
  `.github/renovate.json` (`config:base`, `schedule:monthly`). Dependabot still
  runs because *security* updates are enabled repo-side
  (`/automated-security-fixes` → `{"enabled": true, "paused": false}`), which
  needs no config file. Today there are **zero open Dependabot alerts** and
  `rand` is at 0.9.4 in `Cargo.lock`, so nothing is outstanding.

  **Follow-up 2026-08-29 (workspace-wide sweep of the six repos showing this same
  red workflow — zenrav1e, zenzop, zenquant, zenavif, zenpipe, zenmetrics).** The
  log text is still gone, but two things that looked unknowable are not:
  - **The trigger is identified.** The Dependabot *alerts* API outlives the run
    logs. The failure was driven by a single advisory, **GHSA-cq8v-f236-94qc** on
    `rand`, opened `2026-04-22T21:36Z` against `Cargo.lock` (vulnerable
    `>= 0.9.0, < 0.9.3`, fixed in `0.9.3`), which reached **`state: fixed` on
    2026-05-08**. The same advisory drove the April failures in four sibling
    repos — one advisory, six red workflows, which is why they clustered.
  - **The condition is verified absent, not merely presumed.** `cargo metadata`
    in a **fresh standalone clone** of `main` exits 0. That lone-checkout,
    no-siblings environment is exactly what Dependabot runs in, so a run today
    would resolve. The sweep found two concrete mechanisms behind the *other*
    repos' failures — workspace members depending on sibling repos through `../`
    paths a lone checkout cannot see (zenavif, zenmetrics), and stale `Cargo.lock`
    files committed inside workspace members, which cargo never reads but the
    dependency graph does (zenpipe) — and **neither exists here.**

  This does not change the decision below; it replaces "unknown and unknowable"
  with "known one-off, condition gone".

  Deliberately not "fixed": adding a `dependabot.yml` would put a second
  version-update bot alongside Renovate, which is worse than a stale red mark.
  The only other lever is a repository setting (turn off Dependabot security
  updates and rely on Renovate, or leave it and let the next security advisory
  re-run the job), and that is the owner's call. Re-triggering it is UI-only —
  Insights → Dependency graph → Dependabot → "Check for updates"; the REST API
  has no equivalent.

### Changed
- Refresh `Cargo.lock` (`archmage` 0.9.32 → 0.9.33).
- Bump dependency floors: `zenflate` 0.3.4 → 0.4.1 (retaining `simd` + `avx512` checksum dispatch without `std`), `enough` 0.4.3 → 0.4.5, `zenbench` 0.1.2 → 0.1.11, and `zenutils-apidoc` 0.1.0 → 0.1.1; refresh `Cargo.lock` (updates `archmage` 0.9.26 → 0.9.32).
- Refreshed `Cargo.lock` within the existing requirements, third-party only (3b4c412). `archmage`, `archmage-macros` and `zenbench` were pinned back to the versions the lock already held (0.9.26, 0.9.26, 0.1.8) — zen-family crates whose requirements are being re-governed elsewhere — and `zenflate` and `enough` were already at their ceilings. Third-party movers: `log` 0.4.32 → 0.4.34, `rand` 0.9.4 → 0.9.5, `libc` 0.2.186 → 0.2.189, `crc32fast` 1.5.0 → 1.5.1, `clap` 4.6.1 → 4.6.6, `serde` 1.0.228 → 1.0.229, the crossbeam crates, and the proc-macro chain `proc-macro2`/`quote`/`syn`. **Compressed output is byte-identical**: `log` and the proc-macro chain are both on the library's runtime graph, so an out-of-tree harness compressed 720 cases (5 content kinds × 12 sizes from 0 to 120,000 bytes × 4 iteration counts × deflate/zlib/gzip) against both dependency sets — identical per-case hashes and identical 4,924,527-byte blob (`fnv1a64 03f363b37180c399`) either way. `test/run.sh`'s gz-validation corpus also passes clean.
- Requirements for `rayon` and `zopfli` are now written as full `x.y.z`: `"1.10"` → `"1.12.0"` and `"0.8"` → `"0.8.3"` (0cb7696). `Cargo.lock` is byte-identical after the edit. No third-party dependency was behind — all six direct requirements were cross-checked against the crates.io API and every one is at its latest published version.
- README overhaul: standardized zen* badge row (CI label + MSRV badge), `## Quick start`,
  and a reproducible benchmarks section. Split the crates.io README into a generated
  `README.crates.md` (`readme` now points to it). Dropped the unverified "beats ECT-9"
  comparison — no committed benchmark backs it — keeping the verified "smaller than standard
  Zopfli" framing and respectful Zopfli/ECT credit. Added `benchmarks/README.md` documenting
  the `cargo bench --bench compress` protocol and repro (excluded from the published tarball).

### Internal
- Excluded `.cargo/`, `.gitattributes`, `.rustfmt.toml`, and `benches/` from the published crate tarball (packaging hygiene).

### Added
- Versioned public-API surface snapshot at `docs/public-api/zenzop.txt`,
  regenerated by `tests/public_api_doc.rs` on every `cargo test` run
  (`ZEN_API_DOC=check` verifies in CI's clippy job, `=off` skips elsewhere);
  `just api-doc` / `just api-doc-check` recipes added.
- `Options::iteration_cap` field, `Options::with_iteration_cap`,
  `Options::effective_iteration_count`, `Options::effective_iterations_without_improvement`,
  and `pub const DEFAULT_MAX_ITERATIONS = 1000`. The encoder now silently clamps both
  `iteration_count` and `iterations_without_improvement` to `iteration_cap` per block.
  Real-world values (5-15) are unchanged; pathological `u64::MAX` configurations now
  terminate in finite time. Callers that genuinely need more iterations can raise the cap
  with `Options::default().with_iteration_cap(n)`.

### Fixed
- `compress()` now fills exact `ZOPFLI_MASTER_BLOCK_SIZE` (1,000,000-byte) blocks via an `ErrorKind::Interrupted`-safe read loop instead of buffering through `BufWriter`, making compressed output byte-identical regardless of `Read::read()` chunking (#8).
- CI: replace deprecated `AtomicUsize::fetch_update` with a `compare_exchange_weak` loop in `tests/stop_contract.rs`, drop the `macos-26-intel` runner, and set `CROSS_CONTAINER_OPTS: --security-opt seccomp=unconfined` for `i686` cross tests.
- Cooperative cancellation (`Stop`) is now polled inside the expensive LZ77
  work instead of only once per squeeze iteration. Previously a single
  `get_best_lengths` dynamic-programming pass over a ~1 MiB block ran with no
  polls at all (~1.15 s worst gap on a 4 MiB adversarial input). Now:
  `get_best_lengths` polls every 128 DP positions, every 32K cumulative
  hash-chain steps, and inside its 32K-position hash-table warmup;
  `find_longest_match` polls every 1024 chain steps within one call;
  `greedy` polls per stride and pads the store tail with literals on
  non-`Cancelled` stops so the best-effort store stays valid; `blocksplit` /
  `blocksplit_lz77` poll per split iteration; `lz77_optimal_fixed`,
  `lz77_optimal_run`, `add_all_blocks`, and `add_lz77_block_auto_type` take
  and propagate `&dyn Stop`. Poll checks collapse to a discriminant test via
  `Option<&dyn Stop>` for `Unstoppable`, and no check sits inside a
  per-symbol inner loop. Measured on `zenzop-squeeze-enhanced-4mb`
  (4 MiB mixed input, `enhanced`, `maximum_block_splits=1`): 601K polls,
  ~22.6 µs mean gap, 28.4 ms worst gap (was 1.15 s), byte-identical output.
- **CI green again after 70 days red** (2026-06-20 .. 2026-08-29). The `Clippy` and
  `Format` jobs had both failed on every push since PR #4 (`maximum_block_splits=0
  means unlimited`) merged with its own CI run already red. Both failures were in the
  one test that PR added, `blocksplitter::tests::maxblocks_zero_is_unlimited_not_no_split`:
  two `core::iter::repeat(b).take(4096)` calls that clippy's `manual_repeat_n` rejects
  under `-D warnings` (now `repeat_n(b, 4096)` — same output, and `ExactSizeIterator`,
  so `Vec::extend` reserves exactly), and two asserts one column past rustfmt's
  `fn_call_width` heuristic. Every other job in the matrix — 6 platforms, i686, WASM,
  MSRV — was green throughout; nothing about the crate's behaviour was broken.
- Pushes to `main` now cancel their superseded CI runs. `ci.yml` keyed its
  concurrency group on `${{ github.head_ref || github.run_id }}`.
  `github.head_ref` is populated only for `pull_request` events, so on a push it
  was empty and the group fell through to `github.run_id` — unique per run, so no
  two pushes ever shared a group and `cancel-in-progress` could never fire. Now
  keyed on `${{ github.ref }}`, which is set for both event types, so PR
  cancellation is unchanged and consecutive pushes supersede each other.
- Compute-DoS footgun: previously, an `Options` with `iteration_count = u64::MAX` (or
  `iterations_without_improvement = u64::MAX`, the default) and the default unstoppable
  `Stop` would loop until heat death. The internal cap turns that into a finite worst case.
- docs(readme): document the `Options` iteration knob (`iteration_count`) so the advertised
  max compression ("at 60 iterations it beats ECT-9") is actually reachable, plus the full
  `Options` field table, `Format` variants, the `ZENZOP_ITERATIONS`/`ZENZOP_ENHANCED` CLI
  env vars, and a note that zenzop is compress-only (decode the gzip/zlib/DEFLATE output
  with any standard decoder). Found by an insulated external-developer usability test, which
  could not find any way to set the iteration count from the README alone.

## 0.4.1 (2026-03-25)

### Changed
- Bumped `enough` 0.4 → 0.4.2
- Bumped `zenflate` 0.3 → 0.3.0 (full version specifier)

### Internal
- Added justfile
- Commented out nightly-only rustfmt options

## 0.4.0 (2026-03-05)

Initial public release.
