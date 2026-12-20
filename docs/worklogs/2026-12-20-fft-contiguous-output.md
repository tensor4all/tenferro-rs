# Contiguous CPU complex FFT output

## Decisions

- Use the existing batched RustFFT executor for same-length unit-stride C2C transforms that write to an allocating or overwrite destination. Checked equal spans let the copy initialize the complete destination before it is borrowed as complex values. This keeps the established scratch, normalization, and worker partitioning policy together.
- Use the existing scratch route for length-changing, non-unit-stride, and FFTW output calls. In the length-32 to length-64 benchmark, the forward call resizes and the inverse can use the contiguous route because its input already has length 64.

## Verification conclusions and constraints

- The destination address test confirms that RustFFT uses the final buffer. Public tests verify compact borrowed offsets, source preservation, destination guards, zero lanes, both complex widths and directions, all normalization modes, and one and four workers. Native FFTW has its own correctness tests.
- The release comparison after the CPU-stack update used baseline `a3e67ee03e5b4bf0e117a46f1ed46ba7d4168b4d` and measured candidate `0ebfa31d1c4e8213d3c2f684fe03c84359af115c`. With one worker, a C32 overwrite forward/inverse pair went from 196.272 to 59.910 µs, a 3.276× paired median with interval [3.269×, 3.282×]. The second core reproduced the gain at 3.255×. All compared spectra and round trips matched byte for byte, and the strided and resized controls passed.
- The serial claim applies to the AMD EPYC 7702P and the tested RustFFT and CPU-stack versions. The four-worker comparison used overlapping CPU sets for the two test workers and serves as a separate observation. The companion `fft-output-ab-reproduction.zip` in the PR contains the complete evidence, manifest, and reproduction instructions.
