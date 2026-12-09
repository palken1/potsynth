# Changelog

All notable changes to potsynth are listed here. Versions follow
[semantic versioning](https://semver.org); before 1.0 the interface may still change
between minor versions.

## 0.1.0 (unreleased)

First public release. Terminology as in the paper (Alken and Burchill): a *functional* is
one linear functional of the potential, and an *irreducible component* is the set of
functionals whose accuracy is controlled together (a scalar, a horizontal vector, or a
horizontal tensor).

### Methods

- Fast method: after a one-off set-up, the cost of a point does not depend on the maximum
  degree. The requested accuracy `eps` is relative to the largest magnitude of each
  irreducible component in the radial shell of the points.
- The set-up bounds the error of its radial functions and checks its result against the
  direct sum. A tolerance that was not reached is reported (`tol_status`, `eps_claim`, and
  one warning) and does not fail the set-up.
- Direct method: an optimized point-by-point sum, for low degrees and few points. The
  library chooses between the two methods, with the expected number of points if it is
  given (`npts_hint`).
- Both methods are correct at every point of the sphere, including the poles, and work in
  double precision up to degree 2800.

### Models

- Magnetic field and its gradient tensor from Schmidt semi-normalized Gauss coefficients;
  reader for static Swarm SHC files.
- Gravitational potential, acceleration and gradient tensor from fully normalized
  coefficients; reader for ICGEM `.gfc` files; reference ellipsoids, geodetic coordinates,
  normal field and normal gravity.
- The horizontal shear of a gradient tensor, T_tp and T_tt - T_pp, as outputs of their
  own, alone (two functionals in place of five) or with the tensor. For a gravity model
  on a satellite shell, T_tt and T_pp are each about 300 times larger than their
  difference, and the difference of these two outputs has a rounding floor of about
  4e-14 of the largest shear; the output T_tt - T_pp does not.
- Vector fields given by vector spherical harmonic coefficients, with their surface
  divergence and curl.
- General models: linear functionals of a potential, several coefficient sets with outputs
  which combine them on one grid, and radial functions of the caller in place of the powers
  of a/r.

### For large problems

- The outputs of a point next to each other (the rows of a design matrix), a colatitude
  range of the points which shrinks the grid, and model files which are read in place of
  the set-up.
- OpenMP threads; a model is read-only after its set-up and can be evaluated from several
  threads at once.

### Interfaces

- C library (C11, with one C++11 file for the included pocketfft) without required
  dependencies; a pkg-config file and a CMake package (`find_package(potsynth)`).
- Python package (ctypes and NumPy): `MagModel`, `GravModel`, `VshModel`, `Model`,
  `SetsModel`, readers, geodetic helpers and frame conversions. Wheels for Linux (x86-64,
  aarch64), macOS (arm64, x86-64) and Windows (AMD64); the x86-64 wheels hold an AVX2/FMA
  build and a portable build of the library and select one at import.
- Tested on Linux (GCC), macOS (Apple clang) and Windows (MSVC), as static and shared
  libraries, and with AddressSanitizer, UBSan and ThreadSanitizer.

### Known limitations

- Static models only: time-dependent coefficients are not handled.
- The fast method needs the radial shell of the points, and its grid takes about 64 L^2
  bytes for each output and radial function: several gigabytes for a gravity model of
  degree 2190.
- The accuracy which can be reached is limited by double precision: in our tests, 1e-12 at
  all altitudes, including the topographic surface, and 1e-13 on satellite shells.
- A model file is in the byte order of the machine which wrote it, does not hold the
  coefficients, and cannot be changed after it is read.
- The wheels for macOS are built without OpenMP and use one thread.
- There is no adjoint (transpose) operator.
