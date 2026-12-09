.. _usage:

**************
Using potsynth
**************

.. py:currentmodule:: potsynth

This chapter collects what a user needs to know in order to get correct numbers: the
conventions for coordinates, units and outputs, the radial shell of the points, the
meaning of the requested accuracy, and the memory and time a model takes. The
derivations are in :ref:`algorithm`.

A first model
=============

In Python, a model is set up once and then called with the points:

.. code-block:: python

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

The same in C, without the checks of the return values:

.. code-block:: c

   #include <potsynth_mag.h>

   potsynth_workspace * w = potsynth_mag_alloc(1, lmax, lmax, gh, 6371.2, 6771.2, 6971.2,
                                               POTSYNTH_MAG_B, NULL);
   potsynth_eval_workspace * ew = potsynth_eval_alloc(0, w);

   /* B[0..n) = B_r, B[n..2n) = B_theta, B[2n..3n) = B_phi */
   potsynth_eval(n, r, theta, phi, B, ew);

   potsynth_eval_free(ew);
   potsynth_free(w);

Complete programs, which also read models from files, are in :doc:`examples`.

Conventions
===========

**Coordinates.** A point is given by its geocentric radius :math:`r`, its geocentric
colatitude :math:`\theta` in radians (0 at the north pole, :math:`\pi` at the south pole;
not the latitude, and not degrees) and its longitude :math:`\phi` in radians (any finite
value). Geodetic latitudes and heights are converted first, with
:py:func:`geodetic_to_geocentric` or :c:func:`potsynth_geodetic2geocentric`. Vector and
tensor components are in the local spherical frame :math:`(r, \theta, \phi)`: the
:math:`\theta` component is positive southward and the :math:`r` component positive
outward. The frame functions (:py:func:`rtp_to_nec`, :c:func:`potsynth_vector_rtp2nec`
and those for tensors) convert to North-East-Center.

**Units.** The radii of the points are in the unit of the reference radius. The
front-ends follow the conventions of their fields:

=========  =====================  ======================================================
front-end  radii                  outputs
=========  =====================  ======================================================
magnetic   km (:math:`a=6371.2`)  nT; gradient tensor nT/km
gravity    m                      :math:`V` in m²/s², :math:`\mathbf g` in m/s², tensor in 1/s²
vector     as the coefficients    as the coefficients
=========  =====================  ======================================================

**Coefficients.** The magnetic front-end takes Schmidt semi-normalized Gauss coefficients,
and the gravity front-end 4-:math:`\pi` fully normalized coefficients, both as one vector
ordered degree by degree, with the orders :math:`-M,\ldots,M` within a degree
(:py:func:`idx`, :c:func:`potsynth_idx`; a negative order holds the sine coefficient). In
Python a pair of arrays ``(C, S)`` indexed ``[l, m]`` is accepted as well. The arrays are
copied at set-up.

**Outputs.** Their order is fixed and follows from the requested quantities: for the
magnetic front-end :math:`B_r, B_\theta, B_\phi`, then the six tensor components
:math:`(rr, r\theta, r\phi, \theta\theta, \theta\phi, \phi\phi)`; for gravity
:math:`V, g_r, g_\theta, g_\phi`, then the tensor. The horizontal shear of a tensor can
be requested as well: it adds the difference :math:`\theta\theta - \phi\phi` after the
tensor (see :ref:`gradient-tensor`). In Python a call returns a named tuple
(``field.B_r``, ``field.g_theta``, ...), and ``model.outputs`` lists the names. In C,
:c:func:`potsynth_eval` writes output by output, ``out[k*n + i]``, and
:c:func:`potsynth_eval_rows` point by point, ``out[i*nout + k]``.

**Points outside the domain.** All points of a call are checked before anything is
computed. If one of them has :math:`\theta` outside :math:`[0, \pi]`, :math:`r \le 0`,
or, with the fast method, a radius outside the shell of the model, the whole call fails
(:py:exc:`DomainError`, :c:macro:`POTSYNTH_EDOM`) and nothing is written. The message
gives the index of the first such point, its coordinates and the reason. A point with a
NaN or infinite coordinate is not an error: its outputs are NaN.

The shell of the points
=======================

The fast method is set up for a spherical shell :math:`r_{\min} \le r \le r_{\max}` which
must contain all evaluation points; it is given as ``rmin`` and ``rmax`` at set-up.

- Choose the shell as tight as the data allow. The number of radial functions
  :math:`\rho`, and with it the memory and the time per point, grows with the ratio
  :math:`r_{\max}/r_{\min}` and with the degree. A model which is needed at very different
  altitudes is better set up once for each.
- The shell may reach inside the reference radius (points on the topographic surface),
  which costs more radial functions than a satellite shell of the same thickness.
- Without ``rmin`` and ``rmax`` the fast method cannot be used, and the model is
  evaluated with the direct sum, whatever its degree: a model of degree 185 then gives
  the right values, but tens of times more slowly. ``model.info["method"]`` (the
  ``method`` of :c:struct:`potsynth_info`) shows which method a model uses, and
  ``method="fast"`` makes a missing shell an error.

The requested accuracy
======================

``eps`` (default :math:`10^{-10}`) is the largest error of the fast method relative to
the largest magnitude of each *irreducible component* in the shell: a scalar such as
:math:`V`, :math:`B_r` or :math:`g_r` relative to its own maximum, and the two
horizontal components of a vector together, relative to the maximum of
:math:`(B_\theta^2 + B_\phi^2)^{1/2}`. It is therefore not a relative error at each
point, and a component which is small only because of the direction of the axes (e.g.
:math:`g_\phi` beside :math:`g_\theta`) has a larger error relative to its own size. The
direct method has no tolerance: it is accurate to the rounding of double precision.

The set-up measures what it reached and reports it in ``model.info``
(:c:struct:`potsynth_info`):

- ``err_radial``, a bound of the error of the radial functions, and ``err_check``, the
  largest error found by comparing the fast method with the direct sum at a few thousand
  points where its error is largest;
- ``tol_status``, which is 0 if both are within their tolerances, and ``eps_claim``, the
  smallest ``eps`` the set-up supports.

If a tolerance was not reached, the set-up still succeeds and gives a warning once (a
``RuntimeWarning`` in Python, :c:macro:`POTSYNTH_ETOL` through the warning handler in
C). In our tests with LCS-1 and EGM2008 every component met ``eps`` down to
:math:`10^{-12}` at all altitudes, including the topographic surface, and down to
:math:`10^{-13}` on satellite shells; smaller values are limited by the rounding of
double precision. A looser tolerance makes the set-up and each point cheaper:
:math:`10^{-6}` takes about half the time per point of :math:`10^{-10}`.

Memory
======

The fast method stores a grid of about :math:`64\,L^2` bytes for each *layer*, and has
one layer for each output and radial function: :math:`n_c\,\rho` layers for :math:`n_c`
outputs (5 for the six tensor components).

=====================================================  ========  =========
model                                                  layers    grid
=====================================================  ========  =========
:math:`L = 185`, :math:`\mathbf B`, 250--800 km shell   30        73 MB
:math:`L = 720`, :math:`\mathbf B`, 250--800 km shell   33        1.2 GB
:math:`L = 2190`, one layer                             1         0.3 GB
=====================================================  ========  =========

For EGM2008 at full degree this adds up quickly: :math:`g_r` alone on a satellite shell
takes about 2.5 GB at :math:`\varepsilon = 10^{-10}`, and the default quantities
``"V,g"`` about 10 GB. The grid can be made smaller in these ways:

- request only the quantities that are needed, or set up one model for each group of
  quantities and evaluate them in turn;
- truncate the model (``lmax``) where the higher degrees are below the noise at the
  altitude of the points;
- use a tight shell, and a looser ``eps``;
- give the colatitude range of the points (``theta_min``, ``theta_max``) for data on a
  polar cap or in a region.

``model.info["grid_bytes"]`` gives the size of the grid. An evaluation also needs
about 10 bytes for each point of a call, for sorting the points. In Python,
``model.close()`` or a ``with`` block frees a model at once; otherwise it is freed when
the object is collected. A model which takes long to set up can be written to a file
and read on later runs (:py:meth:`Model.write`, :py:func:`read`,
:c:func:`potsynth_write`).

Time, and the choice of method
==============================

The set-up of the fast method takes from a few hundredths of a second (:math:`L = 185`)
to seconds or tens of seconds (:math:`L = 2190`), and is repaid after about 20 000 to
50 000 points. After it, a point costs from a few tenths of a microsecond to about a
microsecond on one core, depending little on the degree. The direct sum has no set-up
and costs :math:`O(L^2)` per point.

``method="auto"`` (the default) uses the direct sum below degree 24 and the fast method
above it, if a shell is given. With ``npts_hint``, the expected number of points, it
chooses the method with the smaller total time. :ref:`choosing-method` gives the
measured times.

For the fast method it helps to pass many points in one call: the points of a call are
sorted so that neighboring points read the same part of the grid, and a large grid is
then read from memory once for all of them. Calling a model in a loop over single
points, or over small batches, is much slower per point.

Threads
=======

The set-up and each call use OpenMP threads, all available ones by default
(``nthreads``). A model is read-only after its set-up and can be evaluated from several
threads of the program at once. In C each such thread needs its own evaluation
workspace (:c:func:`potsynth_eval_alloc`); in Python this is handled by the model. With
threads of the program's own, set the OpenMP threads of each call to 1
(``model.eval_threads = 1``, :c:func:`potsynth_eval_set_threads`), so that the threads
are not multiplied. The results do not depend on the number of threads.

Errors and warnings
===================

In C, every function that fails calls the error handler and then returns an error code
or ``NULL``; the default handler prints the message and does not abort
(:c:func:`potsynth_set_error_handler`). In Python the errors are exceptions:
:py:exc:`DomainError` for a point outside the domain, :py:exc:`FileError` for a file
that cannot be read or written, ``ValueError`` and ``TypeError`` for invalid arguments,
and :py:exc:`PotsynthError` for the rest. An accuracy that was not reached is a warning,
not an error (see above).
