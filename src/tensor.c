/*
 * tensor.c
 *
 * The gradient tensor of a potential for the front-ends (magnetic, gravity): its five
 * functionals, and the outputs of a model that ends with them
 *
 * The tensor is symmetric and without trace, so that five functionals give its six
 * components (rr, rt, rp, tt, tp, pp). Two of the five are its horizontal shear,
 * (T_tt - T_pp, T_tp), which the front-ends also give as it is: T_tt and T_pp are
 * formed from T_rr and the difference, and where they are much larger than the
 * difference (a gravity model with its central term) their rounding hides it.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdlib.h>

#include "potsynth_internal.h"

/*
potsynth_tensor_functionals()
  Define the five functionals of the gradient tensor T = grad grad V of
V = sum (a/r)^(l+1) Pbar_l^m [C cos(m phi) + S sin(m phi)], scaled by f:

T_rr = f (l+1)(l+2) u^(l+3) P,      T_rt = -f (l+2) u^(l+3) dP/dtheta,
T_rp = -f (l+2) u^(l+3) P/sin d/dphi,
D    = T_tt - T_pp = f u^(l+3) S2A,  T_tp = f u^(l+3) S2B d/dphi

Inputs: lmax - maximum SH degree
        f    - scale factor (1/a^2 for the unit potential above)
        func - (output) 5 functionals
        rfac - (output) per-degree factors referenced by func, length 5*(lmax+1)

Notes:
1) See the documentation, "The gradient tensor"; potsynth_tensor_outputs()
gives the six components from the five functionals
*/

void
potsynth_tensor_functionals(const size_t lmax, const double f, potsynth_functional * func, double * rfac)
{
  const size_t L1 = lmax + 1;
  const int ops[5] = { POTSYNTH_THETA_P, POTSYNTH_THETA_DP, POTSYNTH_THETA_PSIN,
                       POTSYNTH_THETA_S2A, POTSYNTH_THETA_S2B };
  const int dphi[5] = { 0, 0, 1, 0, 1 };
  size_t c, l;

  for (l = 0; l <= lmax; ++l)
    {
      const double dl = (double) l;

      rfac[0 * L1 + l] = f * (dl + 1.0) * (dl + 2.0);
      rfac[1 * L1 + l] = -f * (dl + 2.0);
      rfac[2 * L1 + l] = -f * (dl + 2.0);
      rfac[3 * L1 + l] = f;
      rfac[4 * L1 + l] = f;
    }

  for (c = 0; c < 5; ++c)
    {
      func[c].rpow = 3;
      func[c].rfac = rfac + c * L1;
      func[c].theta = ops[c];
      func[c].dphi = dphi[c];
    }
}

/*
potsynth_shear_functionals()
  Define the two functionals of the horizontal shear alone, in the order of the
outputs: T_tp, then D = T_tt - T_pp (see potsynth_tensor_functionals())

Inputs: lmax - maximum SH degree
        f    - scale factor
        func - (output) 2 functionals
        rfac - (output) per-degree factors referenced by func, length lmax+1
*/

void
potsynth_shear_functionals(const size_t lmax, const double f, potsynth_functional * func, double * rfac)
{
  size_t l;

  for (l = 0; l <= lmax; ++l)
    rfac[l] = f;

  func[0] = (potsynth_functional) { 3, rfac, POTSYNTH_THETA_S2B, 1 }; /* T_tp */
  func[1] = (potsynth_functional) { 3, rfac, POTSYNTH_THETA_S2A, 0 }; /* T_tt - T_pp */
}

/*
potsynth_tensor_nout()
  Number of outputs of the gradient tensor and its horizontal shear: 6 for the
tensor, and then 1 for the shear (T_tp is an output of the tensor), or 2 for the
shear alone

Inputs: tensor - 1 if the tensor is requested
        shear  - 1 if the shear is requested
*/

size_t
potsynth_tensor_nout(const int tensor, const int shear)
{
  return tensor ? 6 + (shear ? 1 : 0) : (shear ? 2 : 0);
}

/*
potsynth_tensor_add()
  Add the functionals of the gradient tensor (5), or of its horizontal shear alone
(2), scaled by f, to those of a front-end

Inputs: lmax   - maximum SH degree
        f      - scale factor (see potsynth_tensor_functionals())
        tensor - 1 if the tensor is requested
        shear  - 1 if the shear is requested
        func   - (output) the functionals, from the first free one
        rfac   - (output) per-degree factors referenced by func, length 5*(lmax+1)

Return: number of functionals added
*/

size_t
potsynth_tensor_add(const size_t lmax, const double f, const int tensor, const int shear,
                    potsynth_functional * func, double * rfac)
{
  if (tensor)
    {
      potsynth_tensor_functionals(lmax, f, func, rfac);
      return 5;
    }
  else if (shear)
    {
      potsynth_shear_functionals(lmax, f, func, rfac);
      return 2;
    }

  return 0;
}

/*
potsynth_tensor_outputs()
  Define the outputs of a model whose last five functionals are those of
potsynth_tensor_functionals(): the functionals before them, then the six tensor
components (rr, rt, rp, tt, tp, pp), with T_tt = (-T_rr + D)/2 and
T_pp = (-T_rr - D)/2 (zero trace), then D itself if the shear is requested.
Without the tensor nothing is to be done: the functionals are the outputs

Inputs: w      - workspace
        tensor - 1 if the tensor is requested
        shear  - 1 to add the output D = T_tt - T_pp

Return: success or error
*/

int
potsynth_tensor_outputs(potsynth_workspace * w, const int tensor, const int shear)
{
  const size_t nfunc = w->nfunc;
  const size_t nout = nfunc + (shear ? 2 : 1);
  const size_t c0 = nfunc - 5; /* first tensor functional */
  double * map, * t;
  size_t k;
  int status;

  if (!tensor)
    return POTSYNTH_SUCCESS;

  map = calloc(nout * nfunc, sizeof(double));
  t = map + c0 * nfunc; /* rows of the tensor components */
  if (map == NULL)
    {
      POTSYNTH_ERROR ("unable to allocate output map", POTSYNTH_ENOMEM);
    }

  for (k = 0; k < c0; ++k)
    map[k * nfunc + k] = 1.0;

  t[0 * nfunc + c0] = 1.0;
  t[1 * nfunc + c0 + 1] = 1.0;
  t[2 * nfunc + c0 + 2] = 1.0;
  t[3 * nfunc + c0] = -0.5;
  t[3 * nfunc + c0 + 3] = 0.5;
  t[4 * nfunc + c0 + 4] = 1.0;
  t[5 * nfunc + c0] = -0.5;
  t[5 * nfunc + c0 + 3] = -0.5;

  if (shear)
    t[6 * nfunc + c0 + 3] = 1.0;

  status = potsynth_set_outputs(w, nout, map);
  free(map);

  return status;
}
