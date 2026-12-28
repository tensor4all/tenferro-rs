### Fixed

- `tenferro-linalg`: second derivatives through `svd` agree between eager and
  traced mode (#3434). Eager HVPs of `U` with a zero singular value no longer
  carry the roundoff of an orthogonal complement that a square factor does not
  have, and traced AD through singular values or eigenvalues reuses the primal
  factorization instead of computing a second one, which fixes `f32` errors of
  up to 73 % at relative gaps of 1e-5 and below. The remaining `f32` limit for
  nearly repeated spectra is documented.
