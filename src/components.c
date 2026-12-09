/*
 * components.c
 *
 * Irreducible components of the functionals of a model, and their weights
 *
 * The functionals whose accuracy is controlled together form an irreducible
 * component: a scalar, the two functionals of a horizontal vector, or those of a
 * horizontal tensor. The weights per degree of a component (the root mean square
 * over the sphere of its degree-l part) are what the radial basis and the choice of
 * the window width are built on.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "potsynth_internal.h"

static int func_same_sets(const potsynth_workspace * w, const size_t c, const size_t c2);

/*
component_msq()
  Mean square over the sphere of the degree-l, order-m part of a component at
r = a

Inputs: w     - workspace
        funcs - functionals of the component
        nf    - number of functionals of the component
        l     - degree
        m   - order
        idx - index of (l, m) in a coefficient set

Notes:
1) In each functional, the parts with the same theta and phi operator are summed
with their coefficients before squaring, so that sets which cancel (e.g. the
difference of two models) give the power of their sum; parts with different
operators, and different functionals, add in power. With radial functions of the
caller, each function adds in power.
2) Each functional counts with its weight in the component (potsynth_func_weight;
spin 2: the component is (S2A, 2 S2B), with an m-independent norm)
*/

static double
component_msq(const potsynth_workspace * w, const size_t * funcs, const size_t nf, const size_t l, const size_t m,
         const size_t idx)
{
  const size_t L1 = w->lmax + 1;
  const size_t nsetr = potsynth_nsetr(w);
  double msq = 0.0;
  size_t k, p, p2, j;

  for (k = 0; k < nf; ++k)
    {
      const size_t c = funcs[k];
      const double wt = potsynth_func_weight(w, c);

      for (p = w->pbase[c]; p < w->pbase[c + 1]; ++p)
        {
          double q;
          int first = 1;

          /* the first part of the functional with this operator takes all of them */
          for (p2 = w->pbase[c]; p2 < p && first; ++p2)
            first = !(w->ptheta[p2] == w->ptheta[p] && w->pdphi[p2] == w->pdphi[p]);

          if (!first)
            continue;

          q = potsynth_op_msq(w->ptheta[p], w->pdphi[p], l, m);
          if (q == 0.0)
            continue;

          for (j = 0; j < nsetr; ++j)
            {
              double ac = 0.0, as = 0.0;

              for (p2 = p; p2 < w->pbase[c + 1]; ++p2)
                {
                  if (w->ptheta[p2] == w->ptheta[p] && w->pdphi[p2] == w->pdphi[p])
                    {
                      const double rf = w->prfac[p2 * L1 + l];
                      const size_t set = w->pset[p2] + j;

                      ac += rf * w->C[set * w->nalf + idx];
                      as += rf * w->S[set * w->nalf + idx];
                    }
                }

              msq += wt * wt * q * (ac * ac + as * as);
            }
        }
    }

  return msq;
}

/*
have_coef()
  Check that the coefficients of a model are there: they are freed after a fast
set-up, and the weights of its components cannot be computed again

Return: success, or POTSYNTH_EINVAL (reported)
*/

static int
have_coef(const potsynth_workspace * w)
{
  if (w->C == NULL || w->S == NULL)
    {
      POTSYNTH_ERROR ("the coefficients of the model were freed after its fast set-up", POTSYNTH_EINVAL);
    }

  return POTSYNTH_SUCCESS;
}

/*
potsynth_radial_weights()
  Weights of the radial basis (step 1). Functionals with the same radial power and
field family (scalar, surface gradient, spin-2 tensor) form one irreducible component; its
weight for degree l is the rms over the sphere of its degree-l part at r = a

Inputs: w         - workspace, with coefficients and functionals set
        normalize - 1: normalize the weights of each component over l to unit
                    sum of squares, so that the rank truncation is relative to
                    the size of each component (e.g. potential and acceleration
                    differ by a factor ~a); 0: rms values
        wn        - (output) weights wn[c*(lmax+1) + l], length nfunc*(lmax+1);
                    all functionals of a component get the same weights

Notes:
1) The radial basis takes the largest weight over the components sharing a
radial power (potsynth_radial_alloc)
*/

int
potsynth_radial_weights(const potsynth_workspace * w, const int normalize, double * wn)
{
  const size_t L = w->lmax;
  const size_t L1 = L + 1;
  const size_t nfunc = w->nfunc;
  size_t * grp = malloc(nfunc * sizeof(size_t));
  size_t * funcs = malloc(nfunc * sizeof(size_t));
  size_t ngrp, g, c, l, m;

  if (grp == NULL || funcs == NULL)
    {
      free(grp);
      free(funcs);
      POTSYNTH_ERROR ("unable to allocate components", POTSYNTH_ENOMEM);
    }

  if (have_coef(w) != POTSYNTH_SUCCESS)
    {
      free(grp);
      free(funcs);
      return POTSYNTH_EINVAL; /* reported by have_coef() */
    }

  memset(wn, 0, nfunc * L1 * sizeof(double));

  ngrp = potsynth_components(w, grp);

  for (g = 0; g < ngrp; ++g)
    {
      size_t nf = 0, c0;
      double norm = 0.0;

      for (c = 0; c < nfunc; ++c)
        {
          if (grp[c] == g)
            funcs[nf++] = c;
        }

      if (nf == 0)
        continue;

      c0 = funcs[0];

      for (l = w->lmin; l <= L; ++l)
        {
          const size_t M = (l < w->mmax) ? l : w->mmax;
          double msq = 0.0;

          for (m = 0; m <= M; ++m)
            msq += component_msq(w, funcs, nf, l, m, potsynth_alf_idx(l, m, L));

          wn[c0 * L1 + l] = sqrt(msq);
          norm += msq;
        }

      if (normalize && norm > 0.0)
        {
          norm = 1.0 / sqrt(norm);
          for (l = w->lmin; l <= L; ++l)
            wn[c0 * L1 + l] *= norm;
        }

      /* the other functionals of the component share its weights */
      for (c = 1; c < nf; ++c)
        memcpy(wn + funcs[c] * L1, wn + c0 * L1, L1 * sizeof(double));
    }

  free(grp);
  free(funcs);

  return POTSYNTH_SUCCESS;
}

/*
potsynth_func_weight()
  Weight of a functional in the magnitude of its component: given by the caller, or
1, and 2 for the off-diagonal part S2B of a spin-2 tensor (which counts twice)
*/

double
potsynth_func_weight(const potsynth_workspace * w, const size_t c)
{
  if (w->cwt[c] > 0.0)
    return w->cwt[c];

  return (potsynth_func_family(w, c) == 2 && w->ptheta[w->pbase[c]] == POTSYNTH_THETA_S2B) ? 2.0 : 1.0;
}

/*
potsynth_func_family()
  Field family of a functional (potsynth_op_family()): that of its parts, which
all have the same operators or are all of family 1 (potsynth_alloc_sets())
*/

int
potsynth_func_family(const potsynth_workspace * w, const size_t c)
{
  const size_t p = w->pbase[c];
  return potsynth_op_family(w->ptheta[p], w->pdphi[p]);
}

/*
potsynth_components()
  Irreducible components of the functionals: functionals with the same
component given by the caller; otherwise functionals with the same radial power,
field family (scalar, surface gradient, spin-2 tensor) and coefficient sets
form one component, and a functional without a family is a component of its own

Inputs: w   - workspace, with functionals set
        grp - (output) component of each functional, 0..ngrp-1, numbered in the order
              of their first functionals; length nfunc

Return: number of components
*/

size_t
potsynth_components(const potsynth_workspace * w, size_t * grp)
{
  size_t ngrp = 0;
  size_t c, c2;

  for (c = 0; c < w->nfunc; ++c)
    {
      const int fam = potsynth_func_family(w, c);

      grp[c] = ngrp;

      if (w->ccomp[c] > 0)
        {
          /* component given by the caller */
          for (c2 = 0; c2 < c; ++c2)
            {
              if (w->ccomp[c2] == w->ccomp[c])
                {
                  grp[c] = grp[c2];
                  break;
                }
            }
        }
      else
        {
          for (c2 = 0; c2 < c && fam >= 0; ++c2)
            {
              if (w->ccomp[c2] == 0 && w->rpow[c2] == w->rpow[c] && potsynth_func_family(w, c2) == fam &&
                  func_same_sets(w, c, c2))
                {
                  grp[c] = grp[c2];
                  break;
                }
            }
        }

      if (grp[c] == ngrp)
        ++ngrp;
    }

  return ngrp;
}

/* 1 if the parts of the functionals c and c2 use the same coefficient sets */
static int
func_same_sets(const potsynth_workspace * w, const size_t c, const size_t c2)
{
  size_t p, q;

  if (w->nset == 1)
    return 1;

  for (p = w->pbase[c]; p < w->pbase[c + 1]; ++p)
    {
      for (q = w->pbase[c2]; q < w->pbase[c2 + 1] && w->pset[q] != w->pset[p]; ++q)
        ;
      if (q == w->pbase[c2 + 1])
        return 0;
    }

  for (q = w->pbase[c2]; q < w->pbase[c2 + 1]; ++q)
    {
      for (p = w->pbase[c]; p < w->pbase[c + 1] && w->pset[p] != w->pset[q]; ++p)
        ;
      if (p == w->pbase[c + 1])
        return 0;
    }

  return 1;
}

/*
potsynth_radial_tol()
  Relative tolerance of the radial step: rank_tol, or eps/2 by default (the
other half of the error budget goes to the window), and at least 1e-16. The
radial basis bounds the maximum of each component's radial error over the shell
by it where the rounding floor allows (see potsynth_radial_alloc() in radial.c)
*/

double
potsynth_radial_tol(const potsynth_parameters * params)
{
  const double tol = (params->rank_tol > 0.0) ? params->rank_tol : 0.5 * params->eps;
  return (tol < 1.0e-16) ? 1.0e-16 : tol;
}
