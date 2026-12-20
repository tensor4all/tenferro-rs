# In-place CPU FFTs on strided lines

## Decisions

For unscaled in-place complex transforms, pack adjacent lines in pairs when the stride is even, the pair fits the existing 2,048-element working set, and there are enough pairs to distribute across the jobs. Each job uses one extra line of pooled scratch. The pair shares a single RustFFT call. FFTW, scaled transforms and other ineligible shapes keep using one line at a time.

Moving the normalization check outside the scatter loop alone left a 5–6% gap to direct RustFFT in a local serial diagnostic. Traversing individual lines by block left about 7%. Pairing closed the gap without a new public API.

## Verification conclusions and constraints

The [in-place benchmark](../../crates/tenferro-fft/benches/fft_ndim/in_place.rs) compares a borrowed contiguous column-major buffer with a one-line RustFFT implementation. Both run unnormalized C64 transforms on axes 0–2 of a 24 × 24 × 24 × 35 grid. Plans and scratch are warm, input resets are outside the timer, and the benchmark checks every real and imaginary component bitwise before timing.

Criterion estimates in milliseconds, with 95% confidence intervals, on an Apple M5 Max using macOS scheduling without fixed affinity, one thread, Rust 1.96.0, the default bench profile and RustFFT 6.4.1. Each arm used a one-second warmup, a one-second measurement target and 20 samples.

| Implementation | Forward | Inverse |
| --- | ---: | ---: |
| Direct RustFFT | 1.419 [1.413, 1.429] | 1.443 [1.431, 1.453] |
| Tenferro in place | 1.259 [1.246, 1.275] | 1.257 [1.250, 1.266] |

In a separate diagnostic against 2231f364d, four-thread timings for an odd 25³ grid with batch 7 varied across processes. The unscaled median was 7.5% slower across repeated launches. Alternating both revisions on the same engine and storage for 101 pairs gave a 2.1% improvement on that case. All 18 combinations of thread count (1 and 4), grid and batch (24³ × 35, 25³ × 7 and 32³ × 8), and forward normalization (Backward, Forward and Ortho) matched bitwise. These local results do not establish performance on other CPUs, with FFTW or in a complete application.
