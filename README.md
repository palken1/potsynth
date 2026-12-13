# potsynth

potsynth evaluates spherical harmonic models of internal potential fields, e.g. geomagnetic
and gravity field models, at large numbers of scattered points. After a one-off set-up,
the cost of a point does not depend on the maximum degree of the model, and the accuracy
can be set from about 1e-4 down to the limits of double precision.

It is a C library with a Python interface, and has no required dependencies.

## Install

    pip install potsynth

installs the Python package with the library inside (from the first release on PyPI).
From a checkout of the source, `pip install .` builds the same package, and

    cmake -S . -B build && cmake --build build && (cd build && ctest)

builds and tests the C library. Both need a C11 and a C++11 compiler and CMake 3.15 or
later.

## Example

```python
import numpy as np
import potsynth

# Gauss coefficients g[l, m], h[l, m] in nT (Schmidt semi-normalized): IGRF-13 dipole, 2020
g = np.zeros((2, 2))
h = np.zeros((2, 2))
g[1, 0], g[1, 1], h[1, 1] = -29404.8, -1450.9, 4652.5

# the points lie between 400 and 600 km altitude: radii in km, as the reference radius
model = potsynth.MagModel((g, h), a=6371.2, rmin=6771.2, rmax=6971.2)

n = 100_000
r = 6371.2 + np.random.uniform(400.0, 600.0, n)      # geocentric radius, km
theta = np.arccos(np.random.uniform(-1.0, 1.0, n))   # geocentric colatitude, radians
phi = np.random.uniform(0.0, 2.0 * np.pi, n)         # longitude, radians

B_r, B_theta, B_phi = model(r, theta, phi)           # nT
```

Models are also read from files: static magnetic models in the Swarm SHC format (e.g.
LCS-1), and gravity models in the ICGEM `.gfc` format (e.g. EGM2008), with radii in
meters and SI units:

```python
mag = potsynth.MagModel.from_shc("LCS-1.shc", rmin=6771.2, rmax=6971.2)
grav = potsynth.GravModel.from_gfc("EGM2008.gfc", lmax=720, quantities="V,g",
                                   rmin=6.60e6, rmax=6.65e6)
field = grav(r_m, theta, phi)    # field.V, field.g_r, field.g_theta, field.g_phi
```

The same in C:

```c
#include <potsynth_mag.h>

potsynth_workspace * w = potsynth_mag_alloc(1, lmax, lmax, gh, 6371.2, 6771.2, 6971.2,
                                            POTSYNTH_MAG_B, NULL);
potsynth_eval_workspace * ew = potsynth_eval_alloc(0, w);

/* B[0..n) = B_r, B[n..2n) = B_theta, B[2n..3n) = B_phi */
int status = potsynth_eval(n, r, theta, phi, B, ew);

potsynth_eval_free(ew);
potsynth_free(w);
```

## What it computes

- **Magnetic field:** B = -grad V and its gradient tensor, from Schmidt semi-normalized
  Gauss coefficients (radii in km, fields in nT).
- **Gravity field:** the potential V, the acceleration g = grad V and the gravity gradient
  tensor, from fully normalized coefficients (SI units), with helpers for geodetic
  coordinates, the normal field and normal gravity.
- **Vector fields** given by vector spherical harmonic coefficients, which need not be
  gradients of a potential, and general linear functionals of a potential.

Two methods are available, and the library chooses between them. The fast method builds
a grid once and then needs a small weighted sum for each point; the direct method is an
optimized point-by-point sum, used for low degrees and few points. Both are correct at
every point of the sphere, including the poles.

potsynth is intended for static models of high degree (lithospheric field, gravity field).
Time-dependent coefficients are not handled: core field models are of low degree, where a
direct sum is fast.

## Performance

Times for 10^6 random points between 250 and 800 km altitude, for the three components
of a magnetic field with eps = 1e-10, on 12 threads (one per core) of two Intel Xeon
E5-2620 v3 processors, compared with the library's own direct sum:

| L    | grid    | set-up  | evaluation | direct sum | speedup |
|------|---------|---------|------------|------------|---------|
| 13   | 0.4 MB  | 0.005 s | 0.065 s    | 0.05 s     | 0.8x    |
| 60   | 7 MB    | 0.012 s | 0.085 s    | 0.39 s     | 4.6x    |
| 185  | 73 MB   | 0.068 s | 0.155 s    | 2.4 s      | 15x     |
| 400  | 370 MB  | 0.30 s  | 0.125 s    | 10.2 s     | 81x     |
| 720  | 1.2 GB  | 1.05 s  | 0.161 s    | 35 s       | 215x    |
| 2190 | 11.2 GB | 14.1 s  | 0.445 s    | 344 s      | 774x    |

The speedup leaves out the set-up, which is repaid after about 30,000 to 40,000 points
from degree 60 on. The grid takes memory: about 64 L^2 bytes for each output and radial
function, 11 GB for these three outputs at degree 2190.

## Documentation

The documentation is in `doc/` (Sphinx; `make -C doc html`). Its chapter
[Using potsynth](https://github.com/palken1/potsynth/blob/main/doc/usage.rst) gives the
conventions for coordinates, units and outputs, the meaning of the accuracy, and the
memory and time a model takes. Further chapters:
[installation](https://github.com/palken1/potsynth/blob/main/doc/install.rst),
[examples](https://github.com/palken1/potsynth/blob/main/doc/examples.rst),
[Python interface](https://github.com/palken1/potsynth/blob/main/doc/python_api.rst),
[C interface](https://github.com/palken1/potsynth/blob/main/doc/c_api.rst),
[gravity recipes](https://github.com/palken1/potsynth/blob/main/doc/gravity.rst) and
[the algorithm](https://github.com/palken1/potsynth/blob/main/doc/algorithm.rst).
Complete example programs in C and Python are in
[`examples/`](https://github.com/palken1/potsynth/tree/main/examples).

## Status

potsynth is at version 0.1 (pre-1.0: the interface may still change between minor
versions). Changes are listed in
[`CHANGELOG.md`](https://github.com/palken1/potsynth/blob/main/CHANGELOG.md). The wheels
for macOS are built without OpenMP and use one thread; build from source with `libomp`
for threads there.

## Citing

If you use potsynth in your work, please cite it; see
[`CITATION.cff`](https://github.com/palken1/potsynth/blob/main/CITATION.cff) (GitHub
shows it under "Cite this repository").

## License

BSD 3-Clause, see `LICENSE`. The library includes pocketfft (BSD 3-Clause, see
`extern/pocketfft_cpp/LICENSE.md`).
