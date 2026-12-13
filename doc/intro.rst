************
Introduction
************

The problem
===========

The Earth's internal magnetic field is usually described by a scalar potential,

.. math::
   :label: mag_potential

   V(r,\theta,\phi) = a \sum_{l=1}^{L} \sum_{m=0}^{l} \left( \frac{a}{r} \right)^{l+1}
   \left[ g_l^m \cos m\phi + h_l^m \sin m\phi \right] P_l^m(\cos\theta),

with :math:`\mathbf{B} = -\nabla V`. Here :math:`(r,\theta,\phi)` are geocentric radius,
colatitude and longitude, and :math:`a = 6371.2` km is the reference radius. The
:math:`g_l^m, h_l^m` are the Gauss coefficients, and the :math:`P_l^m` are the Schmidt
semi-normalized associated Legendre functions. Gravity models have the same structure,
with a different normalization and prefactor:

.. math::
   :label: grav_potential

   V(r,\theta,\phi) = \frac{GM}{r} \sum_{l=0}^{L} \sum_{m=0}^{l} \left( \frac{a}{r} \right)^{l}
   \left[ \bar{C}_{lm} \cos m\phi + \bar{S}_{lm} \sin m\phi \right] \bar{P}_l^m(\cos\theta),

with gravitational acceleration :math:`\mathbf{g} = \nabla V` and 4-:math:`\pi` fully
normalized :math:`\bar{P}_l^m`.

To compare such a model with satellite data (Swarm, CHAMP, Ørsted, ...), it has to be
evaluated at every measurement position. That can mean millions or billions of points.
Each point sums about :math:`L^2` terms, so the total cost is :math:`O(ML^2)` for
:math:`M` points. This is cheap for the IGRF (:math:`L = 13`), but expensive for
lithospheric models (:math:`L = 185` and above) and for gravity models (:math:`L` up to
2190).

What potsynth does
==================

potsynth offers two methods. It chooses between them automatically, or the user can
select one:

**Direct method.**
  A point-by-point sum, optimized as far as possible:

  - The Legendre recursion and the sums over :math:`l` are done in a single pass,
    vectorized across points, with the accumulators held in vector registers.
  - No table of Legendre functions is stored.
  - It is fastest for low-degree models, such as the IGRF or the CHAOS core field.

**Fast method.**
  The model is rewritten once as a set of values on a regular, oversampled grid on the
  sphere. After that, each point costs only a small :math:`w \times w` weighted sum over
  nearby grid values, plus a few radial basis functions (see :ref:`algorithm`).

  - The cost per point does not depend on :math:`L`.
  - The accuracy is set by one tolerance, from which the width :math:`w` of that sum and
    the number of radial functions are chosen: from :math:`10^{-4}` down to
    :math:`10^{-12}`, and :math:`10^{-13}` on satellite shells (see :ref:`usage`).

Both methods are:

- **Exact at the poles.** They evaluate correctly at every point on the sphere,
  including both poles. :math:`P_l^m/\sin\theta` and :math:`dP_l^m/d\theta` are never
  computed by dividing by :math:`\sin\theta`.
- **Double precision throughout,** using the Holmes & Featherstone (2002) recursions
  with exact power-of-two scaling. They are valid up to degree :math:`L = 2800`.
- **Thread-safe:** a model built once can be shared by any number of threads, each with
  its own evaluation workspace.
- **Free of required dependencies:** written in C11 (with one C++11 file, the interface
  to the bundled FFT), with optional OpenMP.

potsynth is aimed at **static, high-degree models**: lithospheric field models such as
LCS-1 (degree 185), and gravity models such as EGM2008 (degree 2190). Static models in
the Swarm SHC format and the ICGEM ``.gfc`` format can be read directly. Time-dependent core field models are of low degree (13 for the IGRF, about 20
for CHAOS), where a parallel direct sum is already fast, so time-dependent coefficients
are not handled.

The core of the library is generic. It evaluates any set of *functionals*, meaning linear
functionals of a potential such as :math:`V`, its radial derivative, or its horizontal
gradient. Three front-ends supply the usual quantities:

- **Magnetic:** :math:`B_r, B_\theta, B_\phi` and the gradient tensor
  :math:`\nabla\mathbf{B}` from Gauss coefficients.
- **Gravity:** the potential :math:`V`, the acceleration :math:`g_r, g_\theta, g_\phi`
  and the gravity gradient tensor :math:`\nabla\nabla V` from fully normalized
  coefficients.
- **Vector fields:** any number of fields given by vector spherical harmonic
  coefficients, which need not be gradients of a potential, with their surface
  divergence and curl.

The method does not need a potential. A model may hold several coefficient sets, with
functionals that combine them, and all of them share one grid: many fields are then
evaluated with one sum per point. The radial dependence may be the powers of
:math:`a/r` of a potential, or radial functions supplied by the caller, for fields that
are known at a number of radii or in any other radial basis (see
:ref:`radial-functions`). Further features for large problems:

- the outputs of a point next to each other, as the rows of a design matrix
  (:c:func:`potsynth_eval_rows`);
- a colatitude range of the points, which shrinks the grid for data on a polar cap or in
  a region (:c:member:`potsynth_parameters.theta_max`);
- model files, to read a model that has been set up instead of setting it up again
  (:c:func:`potsynth_write`).

Gradient tensors are exact at the poles too: the second derivatives are computed
without dividing by :math:`\sin\theta` (see :ref:`gradient-tensor`).

potsynth computes the spherical harmonic synthesis. For gravity it adds the small helpers
that geodetic quantities need: reference ellipsoids, geodetic coordinates, the normal
field and normal gravity. For example, :c:func:`potsynth_subtract_normal_field` removes
the normal field's even zonal coefficients before set-up, which gives the disturbing
potential and the gravity disturbance. :doc:`gravity` shows how gravity disturbances and
anomalies, height anomalies, deflections of the vertical and geoid heights follow.

Performance
===========

Timings are wall-clock times for :math:`M = 10^6` random points in the 250--800 km
shell, for the three components of a magnetic field (``tests/bench.c``, best of 3), with
:math:`\varepsilon = 10^{-10}`, on 12 threads (one per core) of two Intel Xeon E5-2620 v3
processors, with the memory bound to the first. The speedup leaves out the set-up.

=====  ========  ========  ==========  ============  ========
L      grid      set-up    fast eval   direct eval   speedup
=====  ========  ========  ==========  ============  ========
13     0.4 MB    0.005 s   0.065 s     0.05 s        0.8
20     1.1 MB    0.006 s   0.083 s     0.09 s        1.0
30     2.1 MB    0.007 s   0.079 s     0.14 s        1.8
60     6.8 MB    0.012 s   0.085 s     0.39 s        4.6
133    39 MB     0.040 s   0.104 s     1.37 s        13
185    73 MB     0.068 s   0.155 s     2.37 s        15
400    370 MB    0.30 s    0.125 s     10.2 s        81
720    1.2 GB    1.05 s    0.161 s     34.6 s        215
2190   11.2 GB   14.1 s    0.445 s     344 s         774
=====  ========  ========  ==========  ============  ========

At :math:`L = 185` the rows of this grid lie a multiple of 32 KiB apart, so on this
processor they compete for the same cache sets, and the evaluation takes about 30 % longer
than at :math:`L = 188`.

At :math:`L = 185` on a single thread:

====================  ======  ========  ==========  ============  ========
accuracy              w       set-up    fast eval   direct eval   speedup
====================  ======  ========  ==========  ============  ========
:math:`10^{-6}`       7       0.16 s    0.38 s      20.9 s        55
:math:`10^{-10}`      11      0.22 s    1.31 s      20.9 s        16
:math:`10^{-14}`      15      0.31 s    1.59 s      20.8 s        13
====================  ======  ========  ==========  ============  ========

The direct method is itself 4.5--9.5 times faster than a conventional implementation
that first computes the Legendre functions (``gsl_sf_alf_vsh_array``) and then sums the
series.
