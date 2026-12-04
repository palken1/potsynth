.. _algorithm:

*********
Algorithm
*********

This chapter describes the mathematics behind the library. It is meant for users who
want to know where the speed and the accuracy come from, and for developers.

Model and functionals
==================

The library works with an internal potential expanded in 4-:math:`\pi` fully
normalized associated Legendre functions :math:`\bar{P}_l^m`, with coefficients
:math:`C_{lm}, S_{lm}`. Every functional it computes has the form

.. math::
   :label: functional

   f_c(r,\theta,\phi) = \sum_{l=l_{min}}^{L} \sum_{m=0}^{\min(l,M)}
   \rho_c(l)\, u^{l+p_c}\; T_c\!\left[\bar{P}_l^m(\cos\theta)\right]\;
   D_c\!\left[ C_{lm} \cos m\phi + S_{lm} \sin m\phi \right],
   \qquad u = \frac{a}{r},

where :math:`l_{min}` and :math:`L` are the minimum and maximum degree, :math:`M` is the
maximum order, and :math:`c` labels a *functional*. Each functional is defined by:

- a per-degree factor :math:`\rho_c(l)`;
- a radial power offset :math:`p_c`;
- an operator :math:`T_c` in colatitude: :math:`\bar{P}`, :math:`d\bar{P}/d\theta`,
  :math:`\bar{P}/\sin\theta`, or one of the second-derivative operators
  :math:`\mathcal{A}`, :math:`\mathcal{B}` of the gradient tensor (see
  :ref:`gradient-tensor`);
- an operator :math:`D_c` in longitude, either the identity or :math:`d/d\phi`.

For example, the magnetic field :math:`\mathbf{B} = -\nabla V` of
:eq:`mag_potential` is the set of three functionals

.. math::

   B_r &= \sum (l+1)\, u^{l+2}\, \bar{P}_l^m\, [\ldots], \\
   B_\theta &= -\sum u^{l+2}\, \frac{d\bar{P}_l^m}{d\theta}\, [\ldots], \\
   B_\phi &= -\sum u^{l+2}\, \frac{\bar{P}_l^m}{\sin\theta}\, \frac{\partial}{\partial\phi}[\ldots],

with :math:`[\ldots] = C_{lm}\cos m\phi + S_{lm}\sin m\phi` and
:math:`C_{lm} = g_l^m/\sqrt{2l+1}`, :math:`S_{lm} = h_l^m/\sqrt{2l+1}` (conversion from
Schmidt to 4-:math:`\pi` normalization). The gravity front-end uses the same mechanism
for :eq:`grav_potential`: :math:`V` is the functional :math:`(GM/a)\, u^{l+1} \bar{P}_l^m`,
and :math:`\mathbf{g} = \nabla V` has the three functionals above with factors
:math:`-(GM/a^2)(l+1)` and :math:`GM/a^2`, without the minus signs.

Nothing in the method requires the functionals to come from one potential. A model may
hold several coefficient sets, and a functional may be a sum of terms of the form
:eq:`functional` with different sets, as long as the terms belong to one irreducible component
(a scalar, a horizontal vector, or a horizontal tensor). The horizontal components of
a vector spherical harmonic expansion
:math:`\sum_{lm} b_{lm}\boldsymbol\Psi_{lm} + c_{lm}\boldsymbol\Phi_{lm}`, for example,
are

.. math::

   V_\theta &= \sum \frac{d\bar{P}_l^m}{d\theta}\, [b] \;-\;
               \sum \frac{\bar{P}_l^m}{\sin\theta}\, \frac{\partial}{\partial\phi}[c], \\
   V_\phi &= \sum \frac{\bar{P}_l^m}{\sin\theta}\, \frac{\partial}{\partial\phi}[b] \;+\;
             \sum \frac{d\bar{P}_l^m}{d\theta}\, [c],

where :math:`[b]` and :math:`[c]` stand for the brackets of :eq:`functional` with the
coefficients of each set. The steps below apply unchanged: each term is accumulated
with the coefficients of its own set, the reflection of each term under
:math:`\theta \to \pi - \theta` follows its own operator (step 2), and the weights that
control the accuracy of a component are summed over its sets: in each functional the
terms with the same operator are added with their coefficients before squaring, and
other terms add in power, so that sets which nearly cancel (the difference of two
epochs, say) get the radial basis and window of their sum. All functionals of all sets
share one grid, so one window sum gives them all.

The radial dependence need not be a power of :math:`a/r` either. Step 1 below writes
each functional as :math:`\sum_i b_i(u)\, G_i(\theta,\phi)` with radial functions found
by an SVD; a model may instead take the radial functions from the caller
(:ref:`radial-functions`), with one coefficient set for each function. Steps 2 to 5
are then applied to the :math:`G_i` as they are, and step 1 is skipped. In the grid of
such a model the functionals of one radial function are stored next to each other, so
that the window sum of a point covers only the functions that are nonzero at its
radius. The vector spherical harmonic front-end (:ref:`vsh-frontend`) is built on both
extensions.

Overview of the fast method
===========================

The fast method has two phases.

**Set-up.** This is done once per model and radial range.

1. Separate the radial dependence into :math:`\rho` optimal radial functions
   :math:`b_i(u)`, using an SVD.
2. Write each angular function that multiplies a :math:`b_i` as an *exact* 2-D Fourier
   series on the doubled sphere.
3. Pre-sharpen each series and transform it by FFT to an oversampled grid.
4. Keep only the grid rows that evaluation points can reach.

**Evaluation.** This is done once per point.

5. Compute the :math:`\rho` radial values :math:`b_i(a/r)`, form a :math:`w \times w`
   weighted sum of nearby grid values for all functionals at once, and combine the two.

Step 5 costs :math:`O(\rho\, w^2)` operations per point, which does not depend on
:math:`L`. Steps 3 and 5 together are a type-2 *non-uniform FFT* (NUFFT). Unlike a
general NUFFT library, the FFT is done once, in the set-up, and the window sum is
written for this specific structure.

Step 1: radial separation
=========================

The radius enters :eq:`functional` only through the powers :math:`u^{l+p}`. All points
lie in a shell :math:`r_{\min} \le r \le r_{\max}`, so :math:`u` lies in an interval
:math:`[u_0, u_1] = [a/r_{\max}, a/r_{\min}]`. On a narrow interval the functions
:math:`u^{l+p}` for different :math:`l` look very much alike, so they are numerically
low-rank:

.. math::

   u^{l+p_c} \approx \sum_{i=1}^{\rho} \beta_{c,i,l}\, b_i(u),
   \qquad u \in [u_0, u_1].

Substituting this into :eq:`functional` separates the radius from the angles:

.. math::
   :label: separated

   f_c(r,\theta,\phi) \approx \sum_{i=1}^{\rho} b_i(u)\, G_{c,i}(\theta,\phi),
   \qquad
   G_{c,i} = \sum_{l,m} \beta_{c,i,l}\, \rho_c(l)\, T_c[\bar{P}_l^m]\, D_c[\ldots].

The optimal basis comes from an SVD. The functions are sampled at the :math:`K+1`
Chebyshev--Lobatto points :math:`u_j = u_c + u_d \cos(\pi j/K)`, where
:math:`u_c = (u_0+u_1)/2` and :math:`u_d = (u_1-u_0)/2`. These samples, weighted by
the size of each degree in the field (see :ref:`radial-weights`), form the matrix

.. math::

   X_{j,(p,l)} = \sqrt{c_j}\; w_{p,l}\; u_j^{l+p},

where :math:`c_j` are the Lobatto weights: 1/2 at the end points and 1 otherwise.

:math:`K` depends on the functions and the shell, not on the tolerance. The Chebyshev
coefficients of :math:`(u/u_1)^n` are positive and follow from those of
:math:`(u/u_1)^{n-1}` by a three-term recurrence, so their sum beyond degree :math:`K`,
which is half a bound of the interpolation error, is computed without cancellation.
:math:`K` is the smallest degree at which that sum, added over the degrees with the
factors :math:`\sqrt{2l+1}\,W_{q,l}` of the bound of the rank (see :ref:`radial-weights`),
is below half a unit in the last place of the same sum of the functions themselves, for
every irreducible component: finer sampling cannot be told from the rounding of a double.

The samples are formed, and the SVD :math:`X = U S W^T` computed (Householder QR, then
one-sided Jacobi on the triangular factor), in double-double arithmetic, about 31
digits, and the basis and its coefficients are rounded to double once. Functions with the
same exponent :math:`l + p` are multiples of one function and enter as one row. The
truncation error of every rank is then known far below the rounding of a double, and
the rounding of the stored numbers is bounded apart from it. The rank :math:`\rho` is
the smallest number of singular vectors for which a bound on the maximum error of each
irreducible component on its own, between the nodes too, is within
:math:`\tau_r = \varepsilon/2` (by default; see :ref:`radial-weights`). Then:

.. math::

   b_i(u_j) = U_{ji}/\sqrt{c_j}, \qquad
   \beta_{c,i,l} = \sum_j U_{ji}\sqrt{c_j}\, u_j^{l+p_c},

The second formula is the projection onto the basis in the discrete Chebyshev inner
product. Each :math:`b_i` is stored as a Chebyshev series in
:math:`t = (u-u_c)/u_d \in [-1,1]`, so evaluating all :math:`\rho` radial values at a
point costs about :math:`\rho K` operations.

For a satellite shell (250--800 km), :math:`\rho = 10` gives :math:`10^{-6}` for the
magnetic field of LCS-1 and :math:`\rho = 16` gives :math:`10^{-13}`; the acceleration of
EGM2008 to degree 2190 needs 8--13 for :math:`10^{-6}` to :math:`10^{-10}` on the same
shell, and 31 on 0--2000 km at :math:`10^{-10}`. Thicker shells need more radial functions:
:math:`r \in [a, 2a]` takes :math:`\rho = 29` at :math:`10^{-14}` for LCS-1, where the
bound stops at :math:`7\times10^{-14}`. When :math:`r_{\min} = r_{\max}` a single constant
function is used.

.. _radial-weights:

Radial weights
==============

The weights :math:`w_{p,l}` define what the SVD minimizes. They are exact mean
squares over the sphere, derived with vector spherical harmonics.

**Vector spherical harmonics.** With the convention of Barrera et al. (1985),

.. math::

   \mathbf{Y}_{lm} = Y_{lm}\,\hat{r}, \qquad
   \mathbf{\Psi}_{lm} = \nabla_1 Y_{lm}, \qquad
   \mathbf{\Phi}_{lm} = \hat{r} \times \nabla_1 Y_{lm},

where :math:`\nabla_1 = \hat\theta\,\partial_\theta + \hat\phi\,(\sin\theta)^{-1}\partial_\phi`
is the gradient on the unit sphere. For :math:`Y_{lm}` normalized to unit mean square,
:math:`\mathbf{Y}_{lm}`, :math:`\mathbf{\Psi}_{lm}`, :math:`\mathbf{\Phi}_{lm}` are
mutually orthogonal over the sphere, orthogonal for different :math:`(l,m)`, and have
mean squares :math:`1`, :math:`l(l+1)`, :math:`l(l+1)`. The field of an internal
potential has no toroidal part:

.. math::

   \mathbf{B} = -\nabla V = \sum_{l,m} u^{l+2}\, c_{lm}
   \left[(l+1)\,\mathbf{Y}_{lm} - \mathbf{\Psi}_{lm}\right].

**Irreducible components.** The functionals of a model form *irreducible components*: functionals with the same
radial power :math:`p` that are the parts of one field of a given spin weight
:math:`s`:

========  ===========================================  ==========================================
spin      functionals :math:`T_c D_c`                     examples
========  ===========================================  ==========================================
0         :math:`\bar{P}`                              :math:`V`, :math:`B_r`, :math:`g_r`, :math:`T_{rr}`
1         :math:`\partial_\theta\bar{P}` and
          :math:`(\bar{P}/\sin\theta)\,\partial_\phi`  :math:`\mathbf{B}_h = (B_\theta, B_\phi)`,
                                                       :math:`(T_{r\theta}, T_{r\phi})`
2         :math:`\mathcal{A}` and
          :math:`\mathcal{B}\,\partial_\phi`           :math:`(T_{\theta\theta} - T_{\phi\phi},\, 2T_{\theta\phi})`
========  ===========================================  ==========================================

The spin-1 pair is the surface gradient :math:`\mathbf{\Psi}`; the spin-2 pair is the
trace-free horizontal part of the Hessian, :math:`\mathcal{B}` counting twice because
:math:`T_{\theta\phi}` appears twice in the tensor. Any other functional (for example
:math:`\partial_\phi \bar{P}` alone) is an irreducible component of its own.

In a model with several coefficient sets, functionals form an irreducible component only if they also
use the same sets: the horizontal components of one vector field are an irreducible component, those
of two fields are two. The caller may also name the irreducible components, by giving each output a
component label and a weight (the :math:`\gamma_c` below); this is how a tensor built
from two coefficient sets is declared. In the weights that follow, the power
:math:`\|C_l\|^2` of an irreducible component is then summed over the sets of its terms, and, with
radial functions of the caller, over the sets of all radial functions.
:c:member:`potsynth_info.ncomp` is the number of irreducible components of a model.

**Mean squares.** For one 4-:math:`\pi` normalized harmonic
:math:`\bar{P}_l^m(\cos\theta)\cos m\phi`, the mean square over the sphere of each
operator is

.. math::

   \kappa_{\bar P} &= 1, \\
   \kappa_{\partial_\theta} &= l(l+1) - \tfrac{1}{2}m(2l+1), \qquad
   \kappa_{\partial_\phi/\sin} = \tfrac{1}{2}m(2l+1), \\
   \kappa_{\mathcal{B}\partial_\phi} &= \tfrac{1}{4}m(2l+1)\,\left(l(l+1) - 1 - m^2\right),
   \qquad
   \kappa_{\mathcal{A}} = \lambda_2(l) - 4\kappa_{\mathcal{B}\partial_\phi},

and a longitude derivative multiplies by :math:`m^2`. Within an irreducible component the
dependence on :math:`m` cancels:

.. math::

   \lambda_0 = 1, \qquad
   \lambda_1 = \kappa_{\partial_\theta} + \kappa_{\partial_\phi/\sin} = l(l+1), \qquad
   \lambda_2 = \kappa_{\mathcal A} + 4\kappa_{\mathcal{B}\partial_\phi} = (l-1)\,l\,(l+1)(l+2).

These are the norms :math:`(l+s)!/(l-s)!` of the spin-weighted harmonics, and,
combined with the radial factors :math:`\rho_c(l)`, the eigenvalues of the Meissl
scheme for the potential, its gradient and its Hessian (Rummel and van Gelderen,
1995). The test suite checks every :math:`\kappa` against numerical integration.

**Weights.** The mean square over the sphere at :math:`r = a` of the degree-:math:`l`
part of an irreducible component :math:`q` is

.. math::

   W_{q,l}^2 = \sum_{c \in q} \gamma_c\, \rho_c(l)^2 \sum_{m} \kappa_c(l,m)\,
   \left(C_{lm}^2 + S_{lm}^2\right),

with :math:`\gamma_c = 4` for :math:`\mathcal{B}\partial_\phi` in a spin-2 irreducible component and
1 otherwise. For a complete irreducible component this is
:math:`\rho(l)^2 \lambda_s(l) \|C_l\|^2`, with
:math:`\|C_l\|^2 = \sum_m (C_{lm}^2 + S_{lm}^2)`. Each irreducible component is normalized,
:math:`\hat{w}_{q,l} = W_{q,l} / (\sum_l W_{q,l}^2)^{1/2}`, and the radial functions
:math:`u^{l+p}` take the largest weight of the irreducible components with that power:

.. math::

   w_{p,l} = \max_{q:\, p_q = p} \hat{w}_{q,l}.

For the magnetic field (Schmidt coefficients,
:math:`\mathcal{G}_l^2 = \sum_m [(g_l^m)^2 + (h_l^m)^2]`) the two irreducible components are

.. math::

   W_{r,l}^2 = \frac{(l+1)^2}{2l+1}\,\mathcal{G}_l^2, \qquad
   W_{h,l}^2 = \frac{l(l+1)}{2l+1}\,\mathcal{G}_l^2,

whose sum :math:`(l+1)\mathcal{G}_l^2` is the Lowes--Mauersberger spectrum (Lowes,
1966). The two differ by the factor :math:`(l+1)/l`, so for magnetic models the
radial basis hardly depends on which of them, or their sum, is used.

**What the SVD minimizes.** Let :math:`e_{p,l}(u) = u^{l+p} - \sum_i \beta_{i,l} b_i(u)`
be the radial error. For a complete irreducible component, orthogonality gives the mean square
error over the sphere exactly as :math:`\sum_l W_{q,l}^2\, e_{p,l}(u)^2`, so its
relative error, averaged over the shell with the Chebyshev weight, satisfies

.. math::

   \frac{\sum_l W_{q,l}^2 \sum_j c_j\, e_{p,l}(u_j)^2}{\sum_l W_{q,l}^2}
   = \sum_l \hat{w}_{q,l}^2 \sum_j c_j\, e_{p,l}(u_j)^2
   \le \sum_l w_{p,l}^2 \sum_j c_j\, e_{p,l}(u_j)^2 = \|X - X_\rho\|_F^2.

The truncated SVD minimizes the right-hand side (Eckart--Young), so one radial basis
bounds the error of every irreducible component at once, each relative to its own size. The sum
over :math:`j` is the Gauss--Chebyshev--Lobatto rule for
:math:`\int_0^\pi e(u_c + u_d\cos\psi)^2\, d\psi`. For an incomplete irreducible component (for
example only :math:`\partial_\theta\bar{P}`), the weights are still the exact mean
squares of each degree, but different degrees are not orthogonal, and the bound holds
only approximately.

**Choice of the rank.** The truncated SVD bounds the error of all weighted functions
together, with the largest weight over the irreducible components. An irreducible
component whose size sits mostly in degrees where another dominates the weights is then
covered only on average: for EGM2008 at degree 2190, the horizontal gravity gradients
(:math:`(T_{r\theta}, T_{r\phi})` and the spin-2 part) have their largest values 300--600
times below :math:`T_{rr}` and much more of their size at high degree. The rank is
therefore chosen from a pointwise bound for each irreducible component :math:`q`,

.. math::

   B_{q,\rho}(u) = \sum_l \sqrt{2l+1}\, W_{q,l}\, |e_{p,l}(u)|, \qquad
   \max_u B_{q,\rho}(u) \le \tau_r \max_u \Big( \sum_l W_{q,l}^2\, u^{2(l+p)} \Big)^{1/2},

where :math:`e_{p,l}(u)` is the error of :math:`u^{l+p}` with the first :math:`\rho`
functions. By the addition theorem, :math:`\sum_m |{}_sY_{lm}|^2 = (2l+1)/4\pi` at every
point of the sphere, also for the spin-weighted harmonics of the vector and tensor
irreducible components, so a degree-:math:`l` part with root mean square :math:`W_{q,l}`
over the sphere is at most :math:`\sqrt{2l+1}\,W_{q,l}` anywhere on it. The left side
therefore bounds the maximum of the radial error of :math:`q` over the sphere at radius
:math:`u`, in any coordinate system, and the right side is its largest root mean square in
the shell, which is at most its largest magnitude.

The bound of rank :math:`r`, relative to the right side above without :math:`\tau_r` and
taken as the largest over the irreducible components, is the sum of three parts,
:math:`a_r = T_r + I + R_r`:

- :math:`T_r`, the truncation. The full basis of :math:`K+1` functions reproduces
  :math:`u^{l+p}` up to the interpolation error, so the error of the first :math:`r`
  functions is the sum of the omitted terms,
  :math:`e_{p,l}(u) = \sum_{i > r} \beta_{i,l}\, b_i(u)`, and it is computed as that sum.
  No difference of nearly equal numbers is formed, so :math:`T_r` has no rounding floor.
  It is the largest value over :math:`8(K+1)+1` Chebyshev points of the shell, so it
  includes the error between the SVD nodes, where the residual peaks (mostly next to the
  ends of the shell).
- :math:`I`, the interpolation error at degree :math:`K` (step 1), the same for all ranks.
- :math:`R_r = 2^{-52} \sum_l \sqrt{2l+1}\, W_{q,l} \sum_{i \le r} |\beta_{i,l}|\, A_i`,
  with :math:`A_i` the sum of the absolute Chebyshev coefficients of :math:`b_i`. It
  bounds what the rounding to double of the stored coefficients, and of their sums at
  evaluation, can change, and grows slowly with the rank.

Accumulating the sums rank by rank, all ranks cost about as much as one,
:math:`O(L K^2)` per irreducible component. :math:`\rho` is the smallest rank with
:math:`a_\rho \le \tau_r`. Because :math:`a_r` does not depend on the tolerance,
:math:`\rho` cannot fall when the tolerance is tightened; because no part of :math:`a_r`
is a rounding residue, the choice does not depend on the compiler, the optimization level
or the last digit of the input.

:math:`a_r` cannot go below :math:`I + R_r`, the floor of the bound, so a rank is added
only while :math:`T_r > 0.1\,(I + R_r)`. If the first rank at which that fails is still
above :math:`\tau_r`, the tolerance is below the floor. That rank is then taken, with a
bound within 10% of the floor; ``err_radial`` reports it, above :math:`\tau_r`, and the
set-up reports that the tolerance was not reached (:c:macro:`POTSYNTH_ETOL`, and
``tol_status`` and ``eps_claim`` in :c:struct:`potsynth_info`). The floor depends on the
model and the shell: for EGM2008 at degree 2190 it is :math:`3\times10^{-15}` for
:math:`g` and :math:`T` on the GOCE shell, :math:`1\times10^{-14}` for :math:`g` from the
surface to 1000 km, :math:`7\times10^{-13}` to :math:`1\times10^{-12}` for :math:`g` and
:math:`T` from the surface to 100 km or more, and :math:`5\times10^{-13}` on a shell
reaching 21 km below :math:`r = a`. (The bound adds the errors of all degrees in absolute
value; the error of the field is smaller.)

Trailing Chebyshev terms of the :math:`\rho` functions are then dropped while the bound
allows. Dropping the terms from :math:`n` on raises the bound by at most
:math:`G\,q(n)`, with :math:`G = R_\rho / 2^{-52}` and :math:`q(n)` the largest of the
relative tails :math:`\sum_{k \ge n} |c_{ik}| / A_i` of the series, which has to fit in
:math:`\tau_r - a_\rho` (at the floor, in the same margin of 10%). ``err_radial`` is
:math:`a_\rho + G\,q(n_{\rm cheb})`.

Until this rule, the SVD was computed in double and the bound evaluated from the stored
basis, as the sum over the degrees of :math:`|u^{l+p} - \sum_i \beta_{i,l} b_i(u)|`.
That bound had a rounding floor of its own, well above :math:`\epsilon_{\rm mach}`: for
EGM2008 at degree 2190 from :math:`5\times10^{-14}` (:math:`g` and :math:`T` on the GOCE
shell) to :math:`2\times10^{-10}` (a shell reaching 21 km below :math:`r = a`). :math:`K`
was chosen from the tolerance and raised by a quarter in passes while that lowered the
rank, and below the floor the basis was taken at a knee of the bound. Those choices
compared rounding residues with thresholds, so the rank could fall when the tolerance
was tightened (in 10 of 46 cases of model and shell, LCS-1 and EGM2008 on 12 shells, over
:math:`\varepsilon = 10^{-3}` to :math:`10^{-14}`) and could differ between machines. On
the 552 set-ups of those cases, the present rule gives the same rank in 404
of the 414 where the earlier one met :math:`\tau_r`, and a smaller one in the other 10;
in the 138 where the earlier one was at its floor, the rank is larger in 120 (by up to
10 on thick shells at :math:`10^{-14}`), and 67 set-ups are at the present floor.

An earlier version bounded the root mean square in place of the maximum, with
:math:`\tau_r = 0.1\varepsilon`, and compared summed (not root-sum-square) Chebyshev
tails with summed function sizes when lowering :math:`K`. At satellite altitude the
maximum stayed below :math:`\varepsilon`, but for EGM2008 on Earth's topographic surface
the horizontal gravity reached :math:`5\varepsilon` and the horizontal gradients
:math:`50\varepsilon`, the maximum over mountains exceeding the root mean square over the
sphere by more than 10. The bound above costs one or two radial functions more on
satellite shells (for LCS-1 at :math:`10^{-6}`, 7 in place of 6; for EGM2008 at
:math:`10^{-10}`, 10 in place of 8), and keeps EGM2008 on the surface within
:math:`0.15\varepsilon`.

The version before 0.1.0 took the rank from the singular values, raised it until the
bound held at the nodes (accepting a rank whose bound had not fallen by 4 times over the
next 3 ranks, or was within 4 times an estimated floor of :math:`64\,\epsilon_{\rm mach}`
times the sum of the terms), then checked the bound between the nodes, tightening the
rank tolerance and doubling :math:`K` until the bound stopped halving. A sweep of 2214
cases against a brute-force reference (EGM2008 to degrees 360, 720 and 2190, LCS-1 and
MF7; 246 shells from 25 km below :math:`r = a` to 3450 km above it;
:math:`\varepsilon = 10^{-4}` to :math:`10^{-14}`) found its bound above an achievable
:math:`\tau_r` in 332 cases, typically by 2 to 5 times (EGM2008 :math:`g` and :math:`T` on
the GOCE shell at :math:`\varepsilon = 10^{-10}`: :math:`3\tau_r`), and up to 250 times
above the floor at tight tolerances: its Chebyshev degree was too small for the rank, a
plateau of one rank ended the refinement, and the stall test and floor estimate accepted
early. The rule that followed it (the SVD in double with :math:`K` raised in passes,
described above) left 17 of those cases above :math:`\tau_r`, all with :math:`\tau_r`
within 3 times the floor of its bound, and took less time.

**Curl and divergence.** The approximation replaces :math:`u^{l+2}` in the radial
and horizontal parts by the same function :math:`a_l(u) \approx u^{l+2}`. The result is
not exactly a potential field:

.. math::

   \nabla\cdot\tilde{\mathbf{B}} = \sum_{l,m} \frac{(l+1)\, c_{lm}}{r}\, D_l(u)\, Y_{lm},
   \qquad
   \nabla\times\tilde{\mathbf{B}} = -\sum_{l,m} \frac{c_{lm}}{r}\, D_l(u)\, \mathbf{\Phi}_{lm},
   \qquad
   D_l = (l+2)\, a_l - u\, a_l'.

:math:`D_l` vanishes for :math:`a_l = u^{l+2}`. Because it contains the derivative of
the radial error, the defects are larger than the field error: for LCS-1
(:math:`L = 185`, 250--800 km), the r.m.s. values of :math:`r\,\nabla\cdot\tilde{\mathbf{B}}`
and :math:`r\,\nabla\times\tilde{\mathbf{B}}`, relative to :math:`|\mathbf{B}|`, are 400
(:math:`\rho = 6`) to 6000 (:math:`\rho = 15`) times the field error, and
:math:`8 \times 10^{-11}` at :math:`\rho = 15`. Differentiating an approximate potential
instead gives an exactly curl-free field, but at the same rank its field error is 50
(:math:`\rho = 6`) to 500 (:math:`\rho = 15`) times larger, so the library approximates
the field directly.

Step 2: exact Fourier series on the doubled sphere
==================================================

Colatitude only runs from 0 to :math:`\pi`. Extend it to a full circle,
:math:`\theta \in [0, 2\pi)`, keeping :math:`\cos\theta` and :math:`\sin\theta` as usual
(so :math:`\sin\theta < 0` for :math:`\theta > \pi`). This is the *doubled sphere*. On
it, :math:`\bar{P}_l^m(\cos\theta)` and :math:`d\bar{P}_l^m/d\theta` are trigonometric
polynomials of degree at most :math:`l`, and for :math:`m \ge 1` so is
:math:`\bar{P}_l^m/\sin\theta`, of degree at most :math:`l-1`. The reason is that
:math:`\bar{P}_l^m = \sin^m\theta\, q(\cos\theta)`, where :math:`q` is a polynomial. In
particular, :math:`\bar{P}/\sin\theta` has no singularity at the poles. Every angular
function in :eq:`separated` is therefore an **exact** 2-D trigonometric polynomial of
degree at most :math:`L`:

.. math::

   G_{c,i}(\theta,\phi) = \mathrm{Re} \sum_{m=0}^{M} H_m(\theta)\, e^{im\phi}, \qquad
   H_m(\theta) = \sum_{|p| \le L} \hat{H}_m[p]\, e^{ip\theta}.

For each order :math:`m`, the functions :math:`H_m = S_A - i S_B` are evaluated at
:math:`N_\theta \ge 2L+2` equally spaced colatitudes :math:`\theta_j = (j+\tfrac12)\,
2\pi/N_\theta`. Here :math:`S_A` and :math:`S_B` are the sums over :math:`l` that
multiply :math:`\cos m\phi` and :math:`\sin m\phi`. The half-step shift keeps the nodes
off the poles. One FFT per functional then gives the coefficients
:math:`\hat{H}_m[p]` *exactly*. This step makes no approximation.

**Symmetries.** :math:`N_\theta` is a multiple of 4, and the Legendre recursion runs
only on the nodes in :math:`(0, \pi/2)`. The other three quadrants follow from
symmetry. The sums over :math:`l` are split by the parity of :math:`l-m` into
:math:`E` (even) and :math:`O` (odd). Then:

.. list-table::
   :header-rows: 1

   * - node
     - :math:`\bar{P}`, :math:`\bar{P}/\sin\theta`, :math:`\mathcal{A}`
     - :math:`d\bar{P}/d\theta`, :math:`\mathcal{B}`
   * - :math:`\theta_j`
     - :math:`E + O`
     - :math:`E + O`
   * - :math:`\pi - \theta_j`
     - :math:`E - O`
     - :math:`O - E`
   * - :math:`2\pi - \theta_j`
     - :math:`\sigma (E + O)`
     - :math:`\sigma (E + O)`
   * - :math:`\pi + \theta_j`
     - :math:`\sigma (E - O)`
     - :math:`\sigma (O - E)`

with :math:`\sigma = (-1)^m` for :math:`\bar{P}`, :math:`\mathcal{A}` and
:math:`\mathcal{B}`, and :math:`\sigma = (-1)^{m-1}` for :math:`\bar{P}/\sin\theta` and
:math:`d\bar{P}/d\theta`. This cuts the recursion work by a factor of four.

The second-derivative operators :math:`\mathcal{A}` and :math:`\mathcal{B}` of the
gradient tensor are sums of several terms (see :ref:`gradient-tensor`). Each term is
accumulated separately and multiplied by its power of :math:`\sin\theta` (and possibly
:math:`x`) at the node, and the terms are added before the doubled-sphere function is
built. The rules above still apply to the sum. Under :math:`\theta \to \pi - \theta`,
:math:`Q` has the parity :math:`(-1)^{l-m}` in :math:`x`, :math:`E` and :math:`G` the
opposite parity, and a factor :math:`x` changes sign, so every term of
:math:`\mathcal{A}` follows :math:`E - O` and every term of :math:`\mathcal{B}` follows
:math:`O - E`. Under :math:`\theta \to 2\pi - \theta` only :math:`\sin\theta` changes
sign, and the powers of :math:`\sin\theta` in all terms of either operator have the
parity of :math:`m`.

**Fused accumulation.** The Legendre values are never stored. In blocks of 8 nodes,
each column recursion (fixed :math:`m`, increasing :math:`l`) is consumed immediately
by a register-blocked kernel. The kernel accumulates the even and odd sums of every
(functional, radial function) pair with precomputed weights
:math:`\beta_{c,i,l}\rho_c(l)C_{lm}`. Coefficients and recursion factors are stored in
*M-major* order (fixed :math:`m` contiguous in :math:`l`), which is the order the
recursion reads them in. The orders :math:`m` are distributed over threads.

Step 3: pre-sharpening and the fine grid
========================================

Consider a 1-D trigonometric polynomial :math:`f(x) = \sum_{|k|\le N} c_k e^{ikx}` that
has to be evaluated at arbitrary points. Choose a short window :math:`\phi(x)` that
covers :math:`w` grid steps of a fine grid :math:`x_\nu = \nu h`, :math:`h = 2\pi/n_f`.
Instead of the samples of :math:`f`, store the *pre-sharpened* values

.. math::

   g_\nu = \sum_{|k|\le N} c_k\, \frac{h}{\hat{\phi}(k)}\, e^{ikx_\nu},
   \qquad \hat{\phi}(k) = \int \phi(x)\, e^{-ikx}\, dx.

The window sum :math:`\tilde{f}(x) = \sum_\nu g_\nu\, \phi(x - x_\nu)` involves only the
:math:`w` grid points near :math:`x`. By the Poisson summation formula,

.. math::

   \tilde{f}(x) = f(x) + \sum_k c_k \sum_{j \ne 0}
   \frac{\hat{\phi}(k - j n_f)}{\hat{\phi}(k)}\, e^{i(k - j n_f)x}.

The :math:`j=0` term reproduces :math:`f` exactly, because the factor
:math:`h/\hat\phi(k)` cancels the smoothing of the window. The remaining terms are
aliases. They are small when :math:`\hat\phi` is large on the band :math:`|k| \le N`
and small at the alias frequencies :math:`|k - j n_f| \ge n_f - N`. This is achieved
with an *oversampled* grid, :math:`n_f \approx \sigma(2N+1)` with :math:`\sigma = 2`,
and the "exponential of semicircle" window (Barnett et al., 2019),

.. math::

   \phi(x) = \exp\!\left(\beta\left(\sqrt{1-z^2} - 1\right)\right), \quad
   z = \frac{x}{wh/2}, \quad
   \beta = \pi\left(1 - \frac{1}{2\sigma}\right) w.

The alias ratio is then about :math:`e^{-\beta}`, so the error falls by about one
decimal digit for each extra window point. :math:`\hat\phi(k)` is computed by quadrature
with the substitution :math:`z = \sin t`. This removes the square-root singularity of
:math:`\phi` at the window edges, so Gauss--Legendre quadrature converges exponentially.

In two dimensions the window is the product :math:`\phi(\theta)\phi(\phi)`. For each
order :math:`m`, the coefficients :math:`\hat{H}_m[p]` are multiplied by
:math:`h_1 h_2/(\hat\phi_1(p)\hat\phi_2(m))`, zero-padded, and transformed by an inverse
FFT of length :math:`n_{f,1}` to the fine colatitude grid. The real function
:math:`G_{c,i}` is stored directly as a real grid. Along longitude each row is a
half-complex spectrum (:math:`X_0 = \mathrm{Re}\, T_0`, :math:`X_m = T_m/2`), which one
inverse real FFT of length :math:`n_{f,2}` per row and functional turns into grid values.
These spectra are written into the grid itself, so peak memory during set-up is about
the size of the final grid.

Step 4: storing only what is needed
===================================

Points have :math:`\theta \in [0,\pi]`, and a window reaches :math:`w/2` grid steps
either side. So only the rows :math:`-w/2 - 1 \lesssim \nu \lesssim \pi/h_1 + w/2 + 1`
are stored, about half the doubled-sphere grid plus a margin.

If the points are known to lie in a colatitude range
:math:`[\theta_{min}, \theta_{max}]` (the parameters ``theta_min``, ``theta_max``), only
the rows :math:`\theta_{min}/h_1 - w/2 - 1 \lesssim \nu \lesssim \theta_{max}/h_1 + w/2 + 1`
are stored. The stored rows hold the same values as in the grid of the whole sphere, so
the results are identical, and the memory shrinks roughly in proportion to the range.
This matters for data in a region: a polar cap of :math:`50^\circ` needs about a third
of the rows, a regional survey a few percent. The set-up time is unchanged, because the
Fourier series in :math:`\theta` are still computed for the whole circle.

- **Rows below 0 and above** :math:`\pi`: these hold values from the mirror half of the
  doubled sphere. They serve points near a pole, whose windows straddle it. Because the
  angular functions are smooth across the poles, the window sum is as accurate there as
  anywhere else, so the poles need no special treatment.
- **Padding columns:** the grid has :math:`w/2 + 1` periodically repeated columns before
  :math:`\phi = 0` and :math:`w + 1` after :math:`\phi = 2\pi`, so a window never wraps
  around in longitude.
- **Layer layout:** all :math:`n_{ch} = \rho \times` (number of functionals) grid layers of a
  grid node are stored next to each other, padded to a multiple of 4. One row of a
  point's window is then a single contiguous block of :math:`w\, n_{ch}` values.

Step 5: evaluation
==================

For a point :math:`(r,\theta,\phi)`:

1. **Window weights.** With :math:`\ell_1 = \lceil \theta/h_1 - w/2 \rceil` and
   :math:`\ell_2 = \lceil \phi/h_2 - w/2 \rceil`, compute the :math:`2w` weights
   :math:`\phi(\theta - (\ell_1+a)h_1)` and :math:`\phi(\phi - (\ell_2+b)h_2)`. The
   indices are clamped to the stored grid, so no input can read out of bounds. The
   position in the cell, :math:`\theta/h_1 - \ell_1`, is formed with :math:`1/h_1` as the
   sum of two doubles and the subtraction inside a fused multiply-add, so the last digits
   of the angle are not lost when it is multiplied by the grid size.
2. **Window sum, all functionals at once:**

   .. math::

      s_q = \sum_{a,b=0}^{w-1} \phi_1[a]\, \phi_2[b]\; g_q[\ell_1 + a, \ell_2 + b],
      \qquad q = 1 \ldots n_{ch}.

   This is the main cost, :math:`n_{ch} w^2` multiply-adds. The kernel processes 8
   functionals at a time with 4 independent partial sums each, all in vector registers,
   which hides the latency of the fused multiply-add. A model with 1024 or more grid
   functionals (many fields on one grid) is summed node after node instead: the functionals
   of a node are then read from start to end, which is what limits the speed when they
   no longer fit in the cache.
3. **Radial values** :math:`b_i(a/r)`, from their Chebyshev series in
   :math:`t = (a - u_c r)/(u_d r)`, with the numerator in a fused multiply-add. Forming
   :math:`a/r` first would round it, and a function of degree :math:`l` multiplies that
   rounding by :math:`l`; the bound of the radial error assumes the point is where the
   caller put it.
4. **Combination:** :math:`f_c = \sum_i b_i\, s_{c,i}`.

With radial functions of the caller (:ref:`radial-functions`), step 3 comes first: the
caller's function returns the functions that are nonzero at :math:`r`, and the window
sum of step 2 covers only their grid functionals, which are stored next to each other. The
cost per point is then :math:`n_c w^2` times the number of functions that are nonzero
at a radius, whatever the number of radial functions of the model.

The outputs are written output by output (:c:func:`potsynth_eval`) or point by point
(:c:func:`potsynth_eval_rows`).

Points are processed in chunks. Within a chunk they are counting-sorted by grid block,
so consecutive points read neighbouring memory, and blocks of points are distributed
over threads. All inputs are validated before any output is written. Points with a
non-finite coordinate give NaN outputs.

The whole fast method is one linear map,
:math:`\mathbf{f} = S\, \mathcal{F}^{-1} D\, \Lambda\, R\, \mathbf{C}`:

- :math:`R` is the radial split;
- :math:`\Lambda` is the exact Legendre-to-Fourier map;
- :math:`D` is the diagonal pre-sharpening;
- :math:`\mathcal{F}^{-1}` is the inverse FFT;
- :math:`S` is the sparse window/radial evaluation.

Only :math:`S` (through :math:`w`) and :math:`R` (through :math:`\rho`) are approximate.

The direct method
=================

The direct method evaluates :eq:`functional` point by point:

- **Blocks of points.** Points are taken 8 at a time. For each order :math:`m`, a single
  pass over :math:`l` runs the Legendre column recursion (vectorized across 4 points),
  multiplies by the running radial factor :math:`u^l`, and adds the term to every
  functional. All accumulators stay in vector registers. Specialized kernels exist for
  1--6 functionals, with a generic version otherwise.
- **Quantities carried across orders.** :math:`\sin^{m-1}\theta` (as mantissa and
  exponent), :math:`u^m`, and :math:`\cos m\phi`, :math:`\sin m\phi` are updated from
  one order to the next. The angles use a rotation that is recomputed exactly every 16
  orders, so rounding errors cannot build up.

No table of Legendre functions is ever stored.

Associated Legendre functions
=============================

The recursions are those of ``gsl_sf_alf_vsh_array`` (GSL), which follow Holmes &
Featherstone (2002), with the 4-:math:`\pi` recurrence factors

.. math::

   a_l^m = \sqrt{\frac{(2l+1)(2l-1)}{(l+m)(l-m)}}, \quad
   b_l^m = -\sqrt{\frac{(l+m-1)(l-m-1)(2l+1)}{(l+m)(l-m)(2l-3)}}, \quad
   c_m = \sqrt{2m+3}.

For :math:`m \ge 1` the recursion runs on the *scaled, pole-safe* quantities

.. math::

   Q_l^m = 2^{-s_m}\, \frac{\bar{P}_l^m}{\sin^m\theta}, \qquad
   E_l^m = 2^{-s_m}\, \frac{d\bar{P}_l^m/d\theta}{\sin^{m-1}\theta}.

Both are polynomials in :math:`x = \cos\theta`:

.. math::

   Q_m^m &= 2^{-s_m} \prod_{k=1}^{m} d_k, \qquad E_m^m = m\, x\, Q_m^m, \\
   Q_{m+1}^m &= c_m\, x\, Q_m^m, \qquad E_{m+1}^m = c_m \left(x E_m^m - s^2 Q_m^m\right), \\
   Q_l^m &= a_l^m\, x\, Q_{l-1}^m + b_l^m\, Q_{l-2}^m, \qquad
   E_l^m = a_l^m \left(x E_{l-1}^m - s^2 Q_{l-1}^m\right) + b_l^m E_{l-2}^m,

with :math:`s = \sin\theta`, :math:`d_1 = \sqrt{3}` and :math:`d_k = \sqrt{1 + 1/(2k)}`.
No step divides by :math:`\sin\theta`. Then

.. math::

   \bar{P}_l^m = 2^{s_m} s^m Q_l^m, \qquad
   \frac{\bar{P}_l^m}{\sin\theta} = 2^{s_m} s^{m-1} Q_l^m, \qquad
   \frac{d\bar{P}_l^m}{d\theta} = 2^{s_m} s^{m-1} E_l^m.

The powers of :math:`s` are applied as a mantissa and exponent, so they never
underflow or overflow. Only :math:`s^2` enters the recursion, so it works unchanged on
the doubled sphere (:math:`s < 0`) and at the poles (:math:`s = 0`).

**Scaling.** :math:`Q_l^m` is largest at the poles, where

.. math::

   Q_l^m(\pm 1) = 2^{-s_m} \sqrt{2(2l+1)}\, \frac{\sqrt{(l+m)!/(l-m)!}}{2^m\, m!}.

The exponent :math:`s_m \ge 0` is the smallest power of two that keeps all values
below :math:`2^{960}`. Most columns need no scaling at all: none do below
:math:`L \approx 1370`. Because the scaling is an exact power of two, it costs no
accuracy. It is what lets the method run in double precision up to
:math:`L = 2800`.

GSL's ``gsl_sf_alf_array`` and ``gsl_sf_alf_vsh_array`` compute the diagonal seed
:math:`\bar{P}_m^m` without this rescaling. When :math:`\sin^m\theta` underflows, at
degrees above about 1900, whole columns come out zero or wrong. For example, at
:math:`L = 2190`, :math:`\theta = 0.4`, the value :math:`\bar{P}_{2054}^{793} = 6.69`
(confirmed with 60-digit arithmetic) comes out as 0 or 10.2. The scaled columns above
give the correct value.

**Accuracy near the poles.** Close to :math:`x = \pm 1` the three-term recursion
behaves like :math:`P_l \approx 2P_{l-1} - P_{l-2}`, so rounding errors grow linearly
at each step. The relative error is then about :math:`\varepsilon L^2`, roughly
:math:`10^{-12}` at :math:`L = 185` and :math:`10^{-10}` at :math:`L = 2190`. This
holds for any implementation of the standard recursion, including GSL.

.. _gradient-tensor:

The gradient tensor
===================

The second derivatives of the potential appear in two places:

- the magnetic gradient tensor :math:`\nabla\mathbf{B} = -\nabla\nabla V`;
- the gravity gradient tensor (the quantity measured by GOCE)
  :math:`\Gamma = \nabla\nabla V`, usually given in Eötvös units,
  :math:`1\ \mathrm{E} = 10^{-9}\ \mathrm{s}^{-2}`.

Both are the Hessian :math:`T = \nabla\nabla V`, up to sign. Because :math:`V` is a
potential, :math:`T` is symmetric, and because :math:`\nabla^2 V = 0`, it is traceless.
It therefore has five independent components.

**Components in the spherical basis.** In the basis
:math:`(\hat{r}, \hat{\theta}, \hat{\phi})`, the covariant derivative gives

.. math::

   T_{rr} &= \partial_r^2 V, &
   T_{r\theta} &= \frac{1}{r}\, \partial_r \partial_\theta V - \frac{1}{r^2}\, \partial_\theta V, \\
   T_{\theta\theta} &= \frac{1}{r^2}\, \partial_\theta^2 V + \frac{1}{r}\, \partial_r V, &
   T_{r\phi} &= \frac{1}{r \sin\theta}\, \partial_r \partial_\phi V
                - \frac{1}{r^2 \sin\theta}\, \partial_\phi V, \\
   T_{\phi\phi} &= \frac{1}{r^2 \sin^2\theta}\, \partial_\phi^2 V + \frac{1}{r}\, \partial_r V
                   + \frac{\cot\theta}{r^2}\, \partial_\theta V, &
   T_{\theta\phi} &= \frac{1}{r^2 \sin\theta}\, \partial_\phi
                     \left( \partial_\theta V - \cot\theta\, V \right).

Apply these to one term :math:`V = u^{l+1}\, \bar{P}_l^m(\cos\theta)\, \Phi_m(\phi)`, with
:math:`u = a/r` and :math:`\Phi_m = C_{lm}\cos m\phi + S_{lm}\sin m\phi`. Each component
becomes :math:`u^{l+3}/a^2` times one angular function:

.. math::
   :label: hessian_functionals

   T_{rr} &= \frac{u^{l+3}}{a^2}\, (l+1)(l+2)\, \bar{P}_l^m\, \Phi_m, &
   T_{r\theta} &= -\frac{u^{l+3}}{a^2}\, (l+2)\, \frac{d\bar{P}_l^m}{d\theta}\, \Phi_m, \\
   T_{r\phi} &= -\frac{u^{l+3}}{a^2}\, (l+2)\, \frac{\bar{P}_l^m}{\sin\theta}\, \Phi_m', &
   T_{\theta\phi} &= \frac{u^{l+3}}{a^2}\, \mathcal{B}_l^m\, \Phi_m', \\
   T_{\theta\theta} - T_{\phi\phi} &= \frac{u^{l+3}}{a^2}\, \mathcal{A}_l^m\, \Phi_m,

with the two new angular operators

.. math::

   \mathcal{A}_l^m = \frac{d^2\bar{P}_l^m}{d\theta^2} - \cot\theta\, \frac{d\bar{P}_l^m}{d\theta}
                     + \frac{m^2}{\sin^2\theta}\, \bar{P}_l^m, \qquad
   \mathcal{B}_l^m = \frac{1}{\sin\theta}
                     \left( \frac{d\bar{P}_l^m}{d\theta} - \cot\theta\, \bar{P}_l^m \right).

The remaining components follow from the trace:
:math:`T_{\theta\theta} = \tfrac12 (-T_{rr} + D)` and
:math:`T_{\phi\phi} = \tfrac12 (-T_{rr} - D)`, where :math:`D = T_{\theta\theta} - T_{\phi\phi}`.
So the five functionals :math:`T_{rr}, T_{r\theta}, T_{r\phi}, D, T_{\theta\phi}` give the
whole tensor. The first three use the existing operators :math:`\bar{P}`,
:math:`d\bar{P}/d\theta` and :math:`\bar{P}/\sin\theta`.

**Removing the divisions by** :math:`\sin\theta`. :math:`\mathcal{A}` and
:math:`\mathcal{B}` contain :math:`1/\sin\theta` and :math:`1/\sin^2\theta`, but the
tensor itself is bounded everywhere. The divisions are only apparent. Every
:math:`\bar{P}_l^m` contains the factor :math:`\sin^m\theta`, and the divisions cancel
against it exactly. Write :math:`s = \sin\theta`, :math:`x = \cos\theta`, and

.. math::

   \bar{P}_l^m = s^m Q_l^m, \qquad Q_l^m = N_l^m\, \frac{d^m P_l}{dx^m}, \qquad
   N_l^m = \sqrt{(2 - \delta_{m0})\,(2l+1)\, \frac{(l-m)!}{(l+m)!}},

as in the previous section, without the power-of-two scaling. Then
:math:`d\bar{P}_l^m/d\theta = s^{m-1} E_l^m` with
:math:`E_l^m = m\,x\,Q_l^m - (1-x^2)\, dQ_l^m/dx`. Because :math:`Q_l^m` is the
:math:`m`-th derivative of :math:`P_l`, its derivative is the next order:

.. math::

   \frac{dQ_l^m}{dx} = k_l^m\, Q_l^{m+1}, \qquad
   k_l^0 = \sqrt{\tfrac12\, l(l+1)}, \qquad k_l^m = \sqrt{(l-m)(l+m+1)} \quad (m \ge 1).

Substituting into :math:`\mathcal{A}` and :math:`\mathcal{B}` gives

.. math::

   \mathcal{A}_l^m &= 2\, s^{m-2} \left( m^2 Q_l^m - x\, E_l^m \right) - l(l+1)\, s^m Q_l^m, \\
   \mathcal{B}_l^m &= s^{m-2} \left( E_l^m - x\, Q_l^m \right).

For :math:`m \ge 2` the power :math:`s^{m-2}` is non-negative, so these are evaluated as
written: no division occurs. For :math:`m = 0` and :math:`m = 1` the bracketed terms
contain the factor :math:`1 - x^2 = s^2`, which cancels algebraically:

.. math::

   \mathcal{A}_l^0 &= 2\, k_l^0\, x\, Q_l^1 - l(l+1)\, Q_l^0, &
   \mathcal{B}_l^0 &\ \text{(not needed: multiplied by } \Phi_0' = 0), \\
   \mathcal{A}_l^1 &= s \left[ \left( 2 - l(l+1) \right) Q_l^1 + 2\, k_l^1\, x\, Q_l^2 \right], &
   \mathcal{B}_l^1 &= -k_l^1\, s\, Q_l^2.

These need the columns :math:`Q^1` and :math:`Q^2`, which the recursion computes anyway.
For :math:`m \le 3` the scale exponents :math:`s_m` are zero at every supported degree,
so the identities hold unchanged for the scaled columns.

Evaluating the divisions numerically would also be inaccurate near the poles, not just
at them. For example, :math:`(Q_l^1 - x E_l^1)/s` subtracts two nearly equal numbers
and then divides by a small one, which loses relative accuracy like
:math:`\varepsilon/\theta^2`. The algebraic forms above have no such loss.

**Values at the poles.** At :math:`s = 0`, only :math:`m = 0` and :math:`m = 2`
contribute to :math:`\mathcal{A}`, and only :math:`m = 2` to :math:`\mathcal{B}`.
Every other term carries a positive power of :math:`s`.

- For :math:`m = 0`, :math:`\mathcal{A}_l^0 = 0` at the poles, because
  :math:`2\, k_l^0\, Q_l^1(1) = l(l+1)\sqrt{2l+1} = l(l+1)\, \bar{P}_l^0(1)`, and likewise
  at :math:`x = -1`. This expresses the fact that a zonal field has an isotropic
  horizontal tensor on the axis.
- As for :math:`B_\theta` and :math:`B_\phi`, the components at a pole refer to the
  local frame defined by the longitude :math:`\phi` of the point. They are the limits
  approached along that meridian.

To get components that are unique at the poles, rotate to Cartesian components with
:math:`T^c = R^T T^s R`, where :math:`R` is the rotation from Cartesian to spherical
components. The rotation is regular everywhere.

**Implementation.** The library uses a form that needs no case distinction at all.
Let :math:`G_l^m = -dQ_l^m/dx`. Differentiating the column recursion for
:math:`Q_l^m` gives a recursion for :math:`G_l^m` with the same coefficients:

.. math::

   G_l^m = a_l^m \left( x\, G_{l-1}^m - Q_{l-1}^m \right) + b_l^m\, G_{l-2}^m,
   \qquad G_m^m = 0.

Since :math:`E_l^m = m\,x\,Q_l^m + s^2 G_l^m`, the operators become, for every
:math:`m`,

.. math::

   \mathcal{A}_l^m &= 2m(m-1)\, s^{m-2} Q_l^m
                      + s^m \left[ \left( 2m - l(l+1) \right) Q_l^m - 2x\, G_l^m \right], \\
   \mathcal{B}_l^m &= (m-1)\, x\, s^{m-2} Q_l^m + s^m G_l^m \qquad (m \ge 1).

The prefactors :math:`m(m-1)` and :math:`m-1` vanish exactly at the orders where
:math:`s^{m-2}` would be singular, so no division by :math:`\sin\theta` occurs at any
order. In the direct method, each functional is a sum of *terms*: the sum over :math:`l` of
one column (:math:`Q`, :math:`E` or :math:`G`) with a weight row, multiplied afterwards
by a power of :math:`s` (and possibly :math:`x`). :math:`\mathcal{A}` has three terms
and :math:`\mathcal{B}` two, all fed by the same pass of the recursion. Terms are
accumulated in vector registers in groups of up to six, and :math:`G` is only computed
when a functional needs it. The full tensor (five functionals, eight terms) costs about three
times as much per point as the three components of :math:`\mathbf{B}`.

The fast method uses the same terms during set-up (see Step 2), and its grid needs no
extra resolution (see *Bandwidth* below). With :math:`L = 185` and :math:`10^6` points
on 16 threads, the full tensor takes 0.15 s to set up and 0.13 µs per point, against
0.08 s and 0.09 µs for the three components of :math:`\mathbf{B}`.

**Bandwidth.** On the doubled sphere, :math:`\mathcal{A}_l^m` and :math:`\mathcal{B}_l^m`
are trigonometric polynomials in :math:`\theta` of degree at most :math:`l`. For
:math:`m \ge 2`, :math:`s^{m-2}` times a polynomial in :math:`x` of degree
:math:`l - m + 1` has degree :math:`l - 1`, and :math:`s^m Q_l^m` has degree :math:`l`;
the cases :math:`m = 0, 1` are similar. The grid of the fast method therefore needs no
extra resolution for the gradient tensor.

**Verification.** All of these identities were checked with 50-digit arithmetic:

- the formulas for :math:`E_l^m`, :math:`\mathcal{A}_l^m` and :math:`\mathcal{B}_l^m`,
  against the definitions by numerical differentiation, for :math:`l \le 8`, all
  :math:`m`, and points down to :math:`10^{-6}` from both poles;
- the pole values, against the limits approached along a meridian;
- the full component table :eq:`hessian_functionals`, against the Cartesian Hessian
  :math:`\partial^2 V/\partial x_i \partial x_j` rotated to the spherical basis, with
  agreement to :math:`10^{-40}`.

.. _accuracy:

Accuracy and parameter choice
=============================

The fast method has three error sources:

- the window, controlled by :math:`w`;
- truncation of the radial SVD, controlled by :math:`\rho` (a bound on the maximum
  error of every irreducible component within :math:`\varepsilon/2`, see :ref:`radial-weights`);
- floating-point rounding.

The requested accuracy :math:`\varepsilon` is relative to the largest magnitude of each
irreducible component (see :ref:`radial-weights`): a scalar functional such as :math:`V`, :math:`B_r` or
:math:`g_r` relative to its own maximum, the horizontal components :math:`B_\theta` and
:math:`B_\phi` relative to :math:`\max|\mathbf{B}_h|`, with
:math:`|\mathbf{B}_h| = (B_\theta^2 + B_\phi^2)^{1/2}`, and the tensor functionals relative to
the maxima of :math:`|T_{rr}|`, :math:`(T_{r\theta}^2 + T_{r\phi}^2)^{1/2}` and
:math:`((T_{\theta\theta} - T_{\phi\phi})^2 + 4T_{\theta\phi}^2)^{1/2}`. Irreducible components of
very different size, such as a potential and its gradient, are each resolved to
:math:`\varepsilon`. This target does not depend on the orientation of the coordinate
axes. A tensor or vector component can be much smaller than its irreducible component only because of the axes, for
example :math:`g_\phi` against :math:`g_\theta` when the model contains the flattening
term :math:`C_{20}`; its error is then larger than :math:`\varepsilon` relative to its own
maximum. The window width is at least the smallest :math:`w` whose *measured* error is
below :math:`\varepsilon` (table below), and is raised for a given model and shell
where needed: the window sum returns a Fourier mode :math:`k` with relative aliasing
error :math:`E(k) = \sum_{j\ne0} |\hat\phi(k + j n_f)| / \hat\phi(k)`, nearly flat over
most of the band but some 30 times larger at its edge :math:`|k| = L`. The table was
measured for the magnetic field at satellite altitude, whose power lies well inside the
band. For each irreducible component, the set-up bounds the rms window error at the Chebyshev points
of the shell by :math:`(\sum_l w_l^2 u^{2(l+p)} \bar E_l^2)^{1/2}`, with
:math:`\bar E_l = 2\max_{k\le l} E(k)`, and raises :math:`w` until half this bound,
relative to the irreducible component's largest rms in the shell, is below :math:`\varepsilon`. This
covers irreducible components with their power near the band edge (the horizontal gravity
gradients) and shells that reach inside :math:`r = a`, where the highest degrees grow as
:math:`u^l`.

This rule bounds a root mean square, not the maximum: a pointwise bound, with
:math:`(2l+1)` or :math:`\sqrt{2l+1}` factors as for the radial step, widens the window by
1 to 4 nodes more than any measured case needs, because it assumes that the aliasing
errors of all Fourier modes add up at one point. After the set-up the chosen width is
therefore checked against the direct sum, at the points where its error is likely to be
largest: for each functional, the 16 grid nodes with the largest five-point Laplacian at the
bottom of the shell, and around each the four cell midpoints (where the error of a
band-edge mode peaks), at the bottom, middle and top of the shell, plus 256 points
uniform in the shell for the sizes of the irreducible components. The largest error found,
relative to the size of each component, is ``err_check``. The check reports and does not
change the width: if ``err_check`` exceeds :math:`\varepsilon` the set-up succeeds,
reports :c:macro:`POTSYNTH_ETOL` once through the error handler, and sets
``tol_status`` and ``eps_claim`` in :c:struct:`potsynth_info`. (An earlier version then
raised :math:`w` by one and rebuilt the grid, up to four times. For LCS-1 and EGM2008 on
the Swarm and GOCE shells and the topographic surface, :math:`10^{-3}` to
:math:`10^{-14}`, that changed the width in 4 of 168 set-ups, from 15 to 16, at
:math:`10^{-13}` and :math:`10^{-14}`.)

A model with more than 64 irreducible components (many fields on one grid) is checked for the 64
irreducible components with the largest share of their power in the highest eighth of the degrees,
where the window error is largest. A model with more than 16 functionals to check takes
its 16 candidate nodes per irreducible component instead of per functional, ranked by the
weighted root sum of squares of the Laplacians of the component's functionals, and the
direct sum of each component is computed for its own functionals at its own candidate
points and the 256 random points only. So every checked component keeps 16 candidates,
and the cost of the check does not grow with the number of fields. Against
quadruple-precision references for LCS-1 and EGM2008 (Swarm and GOCE shells and the
topographic surface, :math:`10^{-6}` to :math:`10^{-14}`, 30 cases), the largest error
was at most :math:`0.87\varepsilon` in the 21 cases with nothing reported, and the 7
cases above :math:`\varepsilon` were among the 9 reported. The check is made only when
the width is chosen automatically (``w = 0``).

The measurements below are against 19-digit reference values,
taking the worst case over :math:`L = 13` and :math:`L = 185` and over a satellite shell
and a thick shell:

=====  ==============================  ===========================
w      :math:`\sigma = 2` (default)     :math:`\sigma = 3`
=====  ==============================  ===========================
4      :math:`8 \times 10^{-4}`        :math:`2 \times 10^{-4}`
5      :math:`2 \times 10^{-5}`        :math:`3 \times 10^{-5}`
6      :math:`9 \times 10^{-6}`        :math:`1 \times 10^{-6}`
7      :math:`7 \times 10^{-7}`        :math:`2 \times 10^{-7}`
8      :math:`3 \times 10^{-8}`        :math:`7 \times 10^{-9}`
9      :math:`5 \times 10^{-9}`        :math:`7 \times 10^{-10}`
10     :math:`6 \times 10^{-10}`       :math:`6 \times 10^{-11}`
11     :math:`3 \times 10^{-11}`       :math:`3 \times 10^{-12}`
12     :math:`6 \times 10^{-12}`       :math:`4 \times 10^{-13}`
13     :math:`4 \times 10^{-13}`       :math:`1 \times 10^{-14}`
14     :math:`3 \times 10^{-14}`       :math:`1 \times 10^{-14}`
15     :math:`1 \times 10^{-14}`       :math:`7 \times 10^{-15}`
16     :math:`7 \times 10^{-15}`       :math:`9 \times 10^{-15}`
=====  ==============================  ===========================

The error does not depend on :math:`L` or on the radial range. About
:math:`5 \times 10^{-15}` is the rounding floor of double precision; the direct method
reaches :math:`1\text{--}2 \times 10^{-15}`. :math:`\sigma = 3` gives the same accuracy
with a smaller :math:`w` (a faster evaluation), but uses a grid 2.25 times larger.

Cost and memory
===============

**Set-up.**

- The Legendre recursion and accumulation take about
  :math:`L^2 N_\theta/8 \times (8 + 4 n_{ch})` operations, distributed over the orders
  :math:`m`.
- The FFTs take :math:`O(n_{ch} L^2 \log L)`.

- The window check (see :ref:`accuracy`) scans the grid once and evaluates the direct
  sum at a few thousand points: :math:`O(L^2 (n_{ch}\rho + n_{\rm pts}))`.
- A model with radial functions of the caller has no radial step; its
  :math:`n_{ch}` is the number of functionals times the number of radial functions.

In practice set-up takes about 0.07 s at :math:`L = 185` and about 1 s at :math:`L = 720`
on 16 threads.

**Memory.** The grid holds :math:`n_{rows} \times n_{cols} \times n_{ch}` doubles, with
:math:`n_{rows} \approx n_f/2 + w`, :math:`n_{cols} \approx n_f + 1.5w` and
:math:`n_f \approx \sigma(2L+1)`. That is roughly :math:`16\sigma^2 L^2\, n_{ch}` bytes:
64 MB at :math:`L = 185` and :math:`\varepsilon = 10^{-10}`, 0.9 GB at :math:`L = 720`.
With a colatitude range of the points (step 4), :math:`n_{rows}` is the number of rows of
the range plus :math:`w`. During the set-up the model also holds a copy of its
coefficients, which is freed when the grid is built. A model that has been set up can be
written to a file and read on later runs (:c:func:`potsynth_write`).

**Evaluation per point.**

- :math:`2w` window weights;
- :math:`n_{ch} w^2` multiply-adds (the dominant term);
- about :math:`\rho K` operations for the radial values.

None of these depend on :math:`L`. At :math:`\varepsilon = 10^{-10}`
(:math:`w = 11`, :math:`n_{ch} = 27`) this is about 3300 multiply-adds, or 0.5 µs per
point on one core.

For thousands of grid functionals the window of a point no longer fits in the cache
(:math:`8 n_{ch} w^2` bytes: 9 MB for :math:`n_{ch} = 8000`, :math:`w = 12`), and the time
is set by reading it from memory, not by the arithmetic. One measured case, 331 vector
fields of degree 150 with 8 radial functions each (:math:`n_{ch} = 7944`) on a polar cap
of :math:`50^\circ`: 26 s set-up, a grid of 4.0 GB, and 0.33 ms per point at
:math:`\varepsilon = 10^{-10}` (0.16 ms at :math:`10^{-6}`), about 1 µs per point and
field, on 2 threads of an Intel Core Ultra 7 265H. A second thread gains little here; several
threads are better spent on separate sets of points.

**Direct method:** :math:`O(L^2)` per point. It is faster than the fast method up to
:math:`L \approx 20\text{--}30`, depending on the accuracy and the number of threads.
``POTSYNTH_METHOD_AUTO`` uses the direct method for :math:`L < 24`.

.. _choosing-method:

Choosing between the methods
============================

The fast method has a one-time set-up cost: building the grid. After that, each point
is much cheaper than with the direct method. So the direct method is faster for few
points and the fast method for many. The table gives measured times on 16 threads with
:math:`\varepsilon = 10^{-10}`: magnetic models with 3 functionals, and EGM2008
(:math:`L = 2190`) with 1 functional. The fast per-point time is the evaluation time for
:math:`10^6` points divided by :math:`10^6`; the direct per-point time was measured on
:math:`2 \times 10^4` points (it does not depend on the number of points). Set-up is not
included in the per-point times.

=====  =========  ===============  =============  ==================
L      set-up     direct, per pt   fast, per pt   break-even points
=====  =========  ===============  =============  ==================
13                0.023 µs         0.044 µs       never
30     0.005 s    0.080 µs         0.051 µs       about 170 000
60     0.008 s    0.21 µs          0.053 µs       about 50 000
185    0.073 s    1.6 µs           0.072 µs       about 48 000
400    0.25 s     10.8 µs          0.076 µs       about 23 000
720    1.1 s      39 µs            0.19 µs        about 28 000
2190   7.6 s      222 µs           0.24 µs        about 35 000
=====  =========  ===============  =============  ==================

The direct method's cost per point is constant. The fast method's is constant only for
large point sets: each call also has a fixed cost (starting the threads, sorting the points
into grid blocks), and larger grids need denser points before neighbouring points share
cached grid rows. Measured fast evaluation time per point (16 threads,
:math:`\varepsilon = 10^{-10}`, 3 functionals, ``tests/bench.c``, best of 3):

==============================  ========  ========  ========  ========  ========
points                          1000      10 000    100 000   1e6       1e7
==============================  ========  ========  ========  ========  ========
:math:`L = 185` (grid 64 MB)    2.8 µs    0.21 µs   0.073 µs  0.064 µs  0.073 µs
:math:`L = 720` (grid 0.9 GB)   3.1 µs    0.78 µs   0.26 µs   0.18 µs   0.17 µs
==============================  ========  ========  ========  ========  ========

Above about :math:`10^5` points (:math:`L = 185`) or :math:`10^6` points (:math:`L = 720`)
the time per point is essentially constant; for :math:`10^3` points the fixed cost of about
3 ms per call dominates.

Above about :math:`L = 50`, the break-even lies between about 20 000 and 50 000 points,
because both the set-up and the direct sum grow with :math:`L`. Beyond it the fast
method wins by a growing factor: about 30 times at :math:`10^6` points and 200 times at
:math:`10^7` points for EGM2008.

If the expected number of points is given (``npts_hint``), ``POTSYNTH_METHOD_AUTO``
compares the estimated totals :math:`t_{setup} + n\,t_{fast}` and :math:`n\,t_{direct}`
using these empirical cost models (in seconds):

.. math::

   t_{setup} &= 6.3 \times 10^{-12}\, n_{ch} L^3 + 7.8 \times 10^{-8}\, n_{ch} L^2, \\
   t_{direct} &= 3.5 \times 10^{-11}\, L^2 \left(1 + (n_{f} - 1)/2\right), \\
   t_{fast} &= 1.5 \times 10^{-11}\, w^2 n_{ch} + 5 \times 10^{-8},

where :math:`n_f` is the number of functionals, :math:`n_{ch} = n_f\,\rho` the number of grid layers, and the radial rank is estimated as
:math:`\rho \approx 2 + 0.7 \log_{10}(1/\varepsilon)`. The models reproduce the
measured break-even points to within a factor of two. Near the break-even both methods
take about the same time, so an imperfect choice costs little. Without a hint, the fast
method is used for :math:`L \ge 24`.

References
==========

- A. H. Barnett, J. Magland, L. af Klinteberg, A parallel nonuniform fast Fourier
  transform library based on an "exponential of semicircle" kernel, *SIAM J. Sci.
  Comput.* 41(5), C479--C504, 2019.
- A. Dutt, V. Rokhlin, Fast Fourier transforms for nonequispaced data, *SIAM J. Sci.
  Comput.* 14(6), 1368--1393, 1993.
- S. A. Holmes, W. E. Featherstone, A unified approach to the Clenshaw summation and
  the recursive computation of very high degree and order normalised associated
  Legendre functions, *J. Geodesy* 76, 279--299, 2002.
- S. Kunis, D. Potts, Fast spherical Fourier algorithms, *J. Comput. Appl. Math.* 161,
  75--98, 2003.
- N. Schaeffer, Efficient spherical harmonic transforms aimed at pseudospectral
  numerical simulations, *Geochem. Geophys. Geosyst.* 14(3), 751--758, 2013.
- M. Reinecke and P. Bell, pocketfft (C++), https://github.com/mreineck/pocketfft.
- G. Barrera, G. F. Estévez, J. Giraldo, Vector spherical harmonics and their
  application to magnetostatics, *Eur. J. Phys.* 6, 287--294, 1985.
- F. J. Lowes, Mean-square values on sphere of spherical harmonic vector fields,
  *J. Geophys. Res.* 71(8), 2179, 1966.
- R. Rummel, M. van Gelderen, Meissl scheme -- spectral characteristics of physical
  geodesy, *Manuscr. Geod.* 20, 379--385, 1995.
