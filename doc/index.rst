potsynth
========

**potsynth** evaluates spherical harmonic models of internal potential fields at large
numbers of scattered points. It supports geomagnetic models (IGRF, CHAOS, lithospheric
models) and gravity field models (EGM2008, EIGEN, XGM and others in the ICGEM format),
and vector fields given by vector spherical harmonic coefficients, which need not be
gradients of a potential.

After a one-off set-up, the cost of each evaluation point does not depend on the
maximum degree :math:`L` of the model. With :math:`10^6` points and :math:`L = 185` it
is 12 to 52 times faster than an optimized direct sum on one thread, depending on the
accuracy, which can be set anywhere from about :math:`10^{-4}` down to the rounding error
of double precision.

:doc:`usage` gives the conventions for coordinates, units and outputs, and what a model
costs in memory and time; it is the chapter to read first.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   intro.rst
   install.rst
   usage.rst
   examples.rst
   python_api.rst
   c_api.rst
   gravity.rst
   algorithm.rst

Indices and tables
==================

* :ref:`genindex`
* :ref:`search`
