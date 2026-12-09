/*
 * tensor.c
 *
 * The gradient tensor of a potential for the front-ends (magnetic, gravity): its five
 * functionals, and the outputs of a model that ends with them
 *
 * The tensor is symmetric and without trace, so that five functionals give its six
 * components (rr, rt, rp, tt, tp, pp).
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
potsynth_tensor_outputs()
  Define the outputs of a model whose last five functionals are those of
potsynth_tensor_functionals(): the functionals before them, then the six tensor
components (rr, rt, rp, tt, tp, pp), with T_tt = (-T_rr + D)/2 and
T_pp = (-T_rr - D)/2 (zero trace)

Inputs: w - workspace

Return: success or error
*/

int
potsynth_tensor_outputs(potsynth_workspace * w)
{
  const size_t nfunc = w->nfunc;
  const size_t c0 = nfunc - 5; /* first tensor functional */
  double * map = calloc((nfunc + 1) * nfunc, sizeof(double));
  double * t = map + c0 * nfunc; /* rows of the tensor components */
  size_t k;
  int status;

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

  status = potsynth_set_outputs(w, nfunc + 1, map);
  free(map);

  return status;
}
