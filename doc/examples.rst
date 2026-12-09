********
Examples
********

.. py:currentmodule:: potsynth

There are two pairs of examples, in C and Python, a magnetic field model and a gravity
field model, and a third example of vector fields given by vector spherical harmonics.

Magnetic field
==============

Both magnetic examples evaluate a lithospheric magnetic field model at :math:`10^6` random points
in the 250--800 km shell, and compare the first 1000 points with the direct sum.

- **Model source:** with a file argument, the model is read from a static Swarm SHC
  file, for example LCS-1 (Olsen et al., 2017, degrees 1--185). Without an argument, a
  synthetic model of similar size is used.
- **Timings:** the outputs below are for LCS-1 on 16 threads of an Intel Core Ultra 7
  265H.

C
-

``examples/example_mag.c``. It is built with the library (``POTSYNTH_EXAMPLES``), or
separately:

.. code-block:: sh

   cc -O2 example_mag.c $(pkg-config --cflags --libs potsynth) -o example_mag
   ./example_mag LCS-1.shc

.. literalinclude:: ../examples/example_mag.c
   :language: c
   :lines: 21-

Output:

.. code-block:: text

   model:       LCS-1.shc, degrees 1-185, epoch 2015
   set-up:      0.131 s
   method:      fast, window w = 11, radial rank = 12, grid 81.8 MB
   evaluation:  1000000 points in 0.153 s
   fast vs direct (1000 points): max difference 4.65e-10 nT (2.5e-11 relative)
         r [km]   colat [deg]  lon [deg]      B_N [nT]      B_E [nT]      B_C [nT]
       7083.303     102.1947   281.9157       -0.7021       -0.0320       -0.4513
       7060.342      34.5840    71.1185       -1.6776        0.4057        0.8405
       6805.573      57.5571    99.9989       -2.5544        1.4879       -1.9949
       6925.883      92.5910   226.3935       -1.2686       -0.7389       -1.8480

Python
------

``examples/example_mag.py``:

.. code-block:: sh

   POTSYNTH_LIBRARY=/path/to/libpotsynth.so PYTHONPATH=/path/to/potsynth/python \
       python example_mag.py LCS-1.shc

.. literalinclude:: ../examples/example_mag.py
   :language: python
   :lines: 12-

Output:

.. code-block:: text

   model:       LCS-1.shc, degrees 1-185, epoch 2015.0007
   set-up:      0.128 s
   method:      fast, window w = 11, radial rank = 12, grid 81.8 MB
   evaluation:  1000000 points in 0.165 s
   fast vs direct (1000 points): max difference 7.03e-10 nT (3.4e-11 relative)

         r [km]   colat [deg]  lon [deg]      B_N [nT]      B_E [nT]      B_C [nT]
       6902.702      84.5171   351.4295       -1.3117       -0.8520        2.3537
       7143.955      58.8638    24.6780       -0.5459        0.1744       -1.3910
       6700.488     146.0127     4.8576       -2.7507       -1.5084        2.2850
       7142.957     114.0623    60.5696        0.7894       -0.0423        0.4690

   map of B_r at 450 km: shape (181, 360), range [-17.5, 15.8] nT

The last lines show broadcasting. ``model(a + 450.0, colat[:, None], lon[None, :])``
evaluates a 1-degree global map in one call.

LCS-1 needs 12 radial functions at :math:`10^{-10}`, against about 9 for a
dipole-dominated model. A lithospheric model has no large low-degree terms, so its
field is dominated by high degrees, whose radial factors :math:`(a/r)^{l+2}` change
more across the shell.

Gravity field
=============

Both gravity examples evaluate the potential :math:`V` and the acceleration
:math:`g_r, g_\theta, g_\phi` at :math:`10^6` random points in the 200--500 km shell, and
compare the first 1000 points with the direct sum, output by output.

- **Model source:** with a file argument, the model is read from an ICGEM ``.gfc`` file,
  for example EGM2008 (Pavlis et al., 2012), optionally truncated at a given degree.
  Without an argument, a synthetic Earth-like model up to degree 360 is used.
- **Outputs:** the outputs below are for EGM2008 truncated at degree 720, on 16 threads
  of an Intel Core Ultra 7 265H. ``npts_hint`` lets ``METHOD_AUTO`` choose the faster
  method for :math:`10^6` points (see :ref:`choosing-method`).

C
-

``examples/example_grav.c``:

.. code-block:: sh

   cc -O2 example_grav.c $(pkg-config --cflags --libs potsynth) -o example_grav
   ./example_grav EGM2008.gfc 720

.. literalinclude:: ../examples/example_grav.c
   :language: c
   :lines: 21-

Output:

.. code-block:: text

   model:       EGM2008, degrees 0-720, GM = 3.9860044150e+14, a = 6378136.3000, tide system tide_free
   set-up:      1.289 s
   method:      fast, window w = 11, radial rank = 10, grid 1317.1 MB
   evaluation:  1000000 points in 0.263 s
   fast vs direct (1000 points), V      : max difference 9.93e-04 (1.6e-11 relative)
   fast vs direct (1000 points), g_r    : max difference 1.49e-10 (1.6e-11 relative)
   fast vs direct (1000 points), g_theta: max difference 2.05e-13 (1.5e-11 relative)
   fast vs direct (1000 points), g_phi  : max difference 8.42e-14 (6.0e-12 relative)
        r [km]  colat [deg]  lon [deg]      V [m^2/s^2]      g_r [mGal]   g_theta [mGal]     g_phi [mGal]
      6830.193     102.1947   281.9157    58382566.7555    -855479.6377        -501.1826          15.7969
      6817.669      34.5840    71.1185    58436954.9878    -856289.8625        1127.6632         -11.6479
      6678.704      57.5571    99.9989    59685986.0069    -893788.3076        1205.7504           6.0446
      6744.328      92.5910   226.3935    59129989.2152    -877583.7961        -112.0541          -7.5410

Each irreducible component is accurate to :math:`\varepsilon` relative to its own size, although
:math:`V` and :math:`\mathbf{g}` differ by more than 7 orders of magnitude. The
horizontal components are relative to the horizontal acceleration
:math:`|\mathbf{g}_h| = (g_\theta^2 + g_\phi^2)^{1/2}` (see :ref:`accuracy`).

Python
------

``examples/example_grav.py``:

.. code-block:: sh

   POTSYNTH_LIBRARY=/path/to/libpotsynth.so PYTHONPATH=/path/to/potsynth/python \
       python example_grav.py EGM2008.gfc 720

.. literalinclude:: ../examples/example_grav.py
   :language: python
   :lines: 12-

Output:

.. code-block:: text

   model:       EGM2008, degrees 0-720, tide system tide_free
   set-up:      1.365 s
   method:      fast, window w = 11, radial rank = 10, grid 1317.1 MB
   evaluation:  1000000 points in 0.203 s
   fast vs direct (1000 points), V      : max difference 1.04e-03 (1.7e-11 relative)
   fast vs direct (1000 points), g_r    : max difference 1.57e-10 (1.7e-11 relative)
   fast vs direct (1000 points), g_theta: max difference 2.31e-13 (1.6e-11 relative)
   fast vs direct (1000 points), g_phi  : max difference 9.53e-14 (6.8e-12 relative)

   map of g_r at 250 km: shape (181, 360), range [-908722.6, -904571.6] mGal

Vector fields
=============

Twenty vector fields of degree 60 that are not gradients of a potential, given by their
vector spherical harmonic coefficients at four radii and interpolated linearly in
between by a radial function of the caller. The points lie on a polar cap, so the grid
is stored for that cap only, and the result is written as the rows of a design matrix.

C
-

``examples/example_vsh.c`` (built as ``example_vsh``):

.. literalinclude:: ../examples/example_vsh.c
   :language: c
   :start-at: typedef struct
   :end-before: static double

.. code-block:: c

   nodes_t nodes = { 4, rnode };
   potsynth_radial radial = { 4, radial_linear, &nodes };
   potsynth_parameters params = potsynth_default_parameters();

   params.eps = 1.0e-8;
   params.theta_max = 50.0 * M_PI / 180.0;

   /* a, b, c: nexp * 4 * nlm coefficients each, field e at node j at (e*4 + j)*nlm */
   w = potsynth_vsh_alloc(1, lmax, lmax, nexp, a, b, c, POTSYNTH_VSH_NORM_SCHMIDT, rnode[0], rnode[3],
                          &radial, POTSYNTH_VSH_V, &params);
   ew = potsynth_eval_alloc(0, w);

   /* (V_r, V_theta, V_phi) of field e at point i in G[(i*nexp + e)*3 + 0..2] */
   status = potsynth_eval_rows(npts, r, theta, phi, G, ew);

Output::

   20 fields of degree 60 with 4 radial functions: 60 outputs, 40 components
   method fast, window width 9, grid 22.3 MB (46 rows of 125)

Python
------

.. code-block:: python

   import numpy as np
   import potsynth

   nodes = np.array([6671.2, 6871.2, 7071.2, 7221.2])

   def hats(r):                         # linear interpolation between the nodes
       if not nodes[0] <= r <= nodes[-1]:
           return None
       k = min(np.searchsorted(nodes, r, side="right") - 1, len(nodes) - 2)
       t = (r - nodes[k]) / (nodes[k + 1] - nodes[k])
       return k, (1.0 - t, t)

   radial = potsynth.Radial(len(nodes), hats, rmin=nodes[0], rmax=nodes[-1])
   model = potsynth.VshModel(a, b, c, radial=radial,          # arrays (20, 4, nlm)
                             eps=1e-8, theta_max=np.radians(50.0))

   V = model(r, theta, phi)             # (20, 3, npoints): V_r, V_theta, V_phi of each field
   G = model.rows(r, theta, phi)        # (npoints, 60): rows of a design matrix

A radial function written in Python is called for every point and is slow; see
:py:class:`Radial` for compiled ones.
