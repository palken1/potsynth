************
Installation
************

Python
======

From a source checkout:

.. code-block:: sh

   pip install .

This builds the C library with CMake and installs it inside the Python package; it
needs a C11 and a C++11 compiler. Once potsynth is published on PyPI, ``pip install potsynth`` will
install a prebuilt wheel with the library included, and fall back to building from the
source distribution on platforms without one.

The wheels for Linux and Windows use OpenMP threads. The wheels for macOS are built
without OpenMP (Apple's compiler has none) and use one thread; for threads on macOS, build
from source with ``libomp`` installed (``brew install libomp``).

On x86-64 the wheels contain two builds of the library: one for CPUs with AVX2 and FMA
(every Intel and AMD processor from about 2013--2015 on), and a portable one. The
package selects the AVX2/FMA build at import time when the processor supports it. The
portable build is 1.6 times slower in the fast method and about 4 times slower in the
direct method; setting the environment variable ``POTSYNTH_GENERIC=1`` forces it.
``potsynth.library_path`` shows which library was loaded.

Requirements
============

- A C11 compiler and a C++11 compiler (GCC, Clang, MSVC); C++ is needed for one file,
  the interface to the FFT.
- CMake 3.15 or later.
- Optional: OpenMP, for multi-threading.
- Optional: GSL, used only by one extra test.
- For the Python interface: Python 3 and NumPy.

The FFT used during set-up (the header-only C++ pocketfft, BSD license) is included in
``extern/``. It vectorizes across the many transforms of the set-up.

Building the C library
======================

.. code-block:: sh

   cmake -S . -B build
   cmake --build build
   cd build && ctest

To build a shared library, which the Python interface needs, add
``-DBUILD_SHARED_LIBS=ON``. To install, run ``cmake --install build --prefix ...``.
This installs the library, the headers ``potsynth.h``, ``potsynth_mag.h``, ``potsynth_grav.h`` and
``potsynth_vsh.h``, a pkg-config file and a CMake package (see :ref:`linking`).

CMake options:

========================  =======  ==========================================================
option                    default  meaning
========================  =======  ==========================================================
``POTSYNTH_OPENMP``       ON       multi-threaded set-up and evaluation
``POTSYNTH_NATIVE``       ON       optimize for the build machine (``-march=native``)
``POTSYNTH_NO_VECEXT``    OFF      portable scalar kernels instead of GCC/Clang vector
                                   extensions (the scalar kernels are always used with
                                   other compilers)
``POTSYNTH_TESTS``        ON       build the tests (OFF when potsynth is part of another project)
``POTSYNTH_EXAMPLES``     ON       build ``example_mag``, ``example_grav`` and ``example_vsh``
                                   (OFF when potsynth is part of another project)
``POTSYNTH_WHEEL``        OFF      Python wheel layout (set by ``pyproject.toml``)
========================  =======  ==========================================================

For binaries that will run on other machines, set ``POTSYNTH_NATIVE=OFF``. On x86, the
vector kernels then need AVX: build with ``-DCMAKE_C_FLAGS="-mavx2 -mfma"`` if the
target machines have AVX2 and FMA. Without AVX the portable scalar kernels are used,
which are slower but still several times faster than the vector kernels would be with
SSE2 only. :c:func:`potsynth_cpu_avx2_fma` reports at run time whether a CPU supports
AVX2 and FMA.

.. note::

   The library needs fused multiply-add contraction. CMake enables it with
   ``-ffp-contract=fast`` for GCC/Clang and ``/fp:contract`` for MSVC. Strict ISO modes
   such as ``-std=c11`` turn it off by default, which makes the inner loops about twice
   as slow.

.. _linking:

Linking
=======

From CMake, an installed potsynth is found as a package, which gives the include
directory and the libraries of a shared or a static build:

.. code-block:: cmake

   find_package(potsynth 0.1 REQUIRED)
   target_link_libraries(myprog PRIVATE potsynth::potsynth)

The source tree can also be made part of a project with ``add_subdirectory()`` or
``FetchContent``, with the same target name; the tests and examples are then not built.

Without CMake:

.. code-block:: sh

   cc -O2 myprog.c -I/prefix/include -L/prefix/lib -lpotsynth -lm

When linking a static library, also add the C++ runtime (``-lstdc++`` with GCC and with
clang on Linux, ``-lc++`` with Apple's clang), and, if it was built with OpenMP, the
compiler's OpenMP flag (e.g. ``-fopenmp``).

The installation includes a pkg-config file, ``potsynth.pc``, in ``<libdir>/pkgconfig``:

.. code-block:: sh

   cc -O2 myprog.c $(pkg-config --cflags --libs potsynth)

Use ``pkg-config --static --libs potsynth`` for a static library; it adds the math
library, the C++ runtime and the OpenMP flag. CMake chooses the library directory of the platform
(``lib64`` on some Linux systems); pass ``-DCMAKE_INSTALL_LIBDIR=lib`` to change it.

.. _python-install:

Python interface
================

The ``potsynth`` Python package is in ``python/potsynth``. It calls the shared library
through ``ctypes``. NumPy arrays are passed without copying, and the Python interpreter
lock is released while points are evaluated. The package looks for the library in this
order:

1. the path in the environment variable ``POTSYNTH_LIBRARY`` (if that library cannot be
   loaded, the import fails: no other library is tried);
2. the package directory;
3. the system library path.

.. code-block:: sh

   cmake -S . -B build -DBUILD_SHARED_LIBS=ON
   cmake --build build
   export POTSYNTH_LIBRARY=$PWD/build/libpotsynth.so
   export PYTHONPATH=$PWD/python
   python -c "import potsynth; print(potsynth.__version__)"

For a development setup, the package can also be used directly from the source tree
as above. ``pip install -e .`` is not needed.

Building wheels
---------------

The wheels are built with scikit-build-core (``pyproject.toml``):

.. code-block:: sh

   python -m build                 # wheel and source distribution, for this machine
   cibuildwheel                    # release wheels: manylinux, musllinux, macOS, Windows

A wheel does not depend on the Python version (the package uses ``ctypes``), so one
build per platform covers all Python 3 versions. cibuildwheel runs the Python tests
(``tests/test_python.py`` with ``POTSYNTH_TEST_INSTALLED=1``) on every wheel it builds.

Tests
=====

``ctest`` runs two tests.

``potsynth``
   The test program ``tests/test.c``. It is built from the library sources, so it
   can test the internal components directly as well as the public interface. In
   the same style as GSL's tests, it prints only failures; set
   ``POTSYNTH_TEST_VERBOSE=1`` to see every check. It includes:

   ``test_util.c``, ``test_quad.c``, ``test_fft.c``, ``test_dd.c``, ``test_svd.c``, ``test_radial.c``, ``test_alf.c``
      Unit tests of the internal components, each checked against an independent
      reference (long double, brute force, or analytic identities):

      - scaled powers, :math:`\cos m\phi` and :math:`\sin m\phi`, and FFT lengths;
      - Gauss-Legendre quadrature and the window transform;
      - the FFT conventions;
      - the double-double arithmetic, the triangular factor and Jacobi SVD (on matrices with
        known singular values), and the radial basis;
      - the Legendre columns at and near the poles, their scaling, and the
        accumulation kernel.

   ``test_alf_gsl.c``
      The Legendre functions against GSL. Run only if GSL is found.

   ``test_ref.c``
      The magnetic field against extended-precision reference values
      (``tests/data``, generated by ``tests/gen_reference.py``), for the direct
      method and for the fast method at several accuracies. The points include both
      poles, points within :math:`10^{-300}` of a pole, and the shell boundaries.

   ``test_eval.c``
      The fast method against the direct method, for many models and functional sets.

   ``test_high.c``
      Both methods at degree 2190 and at the highest degree supported, 2800, against a
      closed form (a zonal kernel about an oblique axis, by the addition theorem), at
      colatitudes where the scaling of the Legendre functions matters.

   ``test_sets.c``
      Models with several coefficient sets against sums of single-set models; the row
      layout of the outputs against the standard one for all front-ends; components
      given by the caller.

   ``test_region.c``
      A colatitude range of the points: the same values as the model of the whole
      sphere, fewer grid rows, and points outside of the range refused.

   ``test_vsh.c``
      The vector spherical harmonic front-end: fields, divergence and curl against
      single-set models and against numerical derivatives; radial functions of the
      caller (``test_radialfn.c`` has those of the tests); models with hundreds of
      fields of very different sizes.

   ``test_io.c``
      Model files: a model read from a file gives the same values as the one written,
      and damaged or mismatched files are refused.

   ``test_api.c``
      The API contract: NaN inputs, domain errors, error codes, invalid arguments,
      and bitwise reproducibility across chunk sizes and thread counts.

   ``test_threads.c``
      One model evaluated concurrently from 8 threads.

``python``
   The Python interface. Run only for shared builds.

``tests/check.sh`` builds and tests seven configurations: release, shared, generic
scalar kernels, AddressSanitizer+UndefinedBehaviorSanitizer without and with OpenMP,
ThreadSanitizer, and ThreadSanitizer with OpenMP (skipped if clang with ``libomp`` is not
installed).
