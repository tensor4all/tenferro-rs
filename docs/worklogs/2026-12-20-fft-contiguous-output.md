# Contiguous CPU complex FFT output

## Decisions

- Use the existing batched RustFFT executor for same-length unit-stride C2C transforms that write to an allocating or overwrite destination. Checked equal spans let the copy initialize the complete destination before it is borrowed as complex values. This keeps the established scratch, normalization, and worker partitioning policy together.
- Use the existing scratch route for length-changing, non-unit-stride, and FFTW output calls. In the length-32 to length-64 benchmark, the forward call resizes and the inverse can use the contiguous route because its input already has length 64.

## Verification conclusions and constraints

- The destination address regression test confirms that RustFFT uses the final buffer. Public tests cover compact borrowed views, disjoint source and output storage, the destination's guard values, zero lanes, both complex widths, all normalization modes, and one and four workers. The separate native FFTW correctness suite passed all 14 tests.
- The preregistered release campaign passed on the AMD EPYC 7702P for baseline `de7f9bdebb37a3cd8e5e62d95e13f78b63461076` and measured candidate `6dbb2893af7e42c4ba8dcb477d8dfe5e031e951d`. The primary serial C32 overwrite pair improved from 198.593 to 65.105 µs on CPU 63, with a 3.048× paired median and bootstrap interval [3.046×, 3.052×]. The second physical core reproduced the benefit at 3.074×. The primary exceeded 2.00×, both controls passed, and every binary comparison yielded byte-identical spectra and round trips.
- All idle and interference gates passed. The four-worker intervals were wide and four-worker medians exceeded the corresponding serial medians on this workload. The serial conclusion is scoped to the tested machine and RustFFT 6.4.1. The companion `fft-output-ab-reproduction.tar.gz` contains the frozen manifest, complete measurements, and reproduction instructions.
