/*
 * setup.c
 *
 * Model set-up: parameters, coefficients, method selection
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "potsynth_internal.h"

#define SETUP_EPS_DEFAULT            1.0e-10 /* requested accuracy when none is given */

static int auto_method(const size_t lmax, const size_t nfunc, const potsynth_parameters * params);
static int tol_status(const potsynth_workspace * w, double * claim);

/* 1 if a reserved field of the parameters is not zero */
static int
parameters_reserved(const potsynth_parameters * p)
{
  size_t k;

  for (k = 0; k < sizeof(p->reserved) / sizeof(p->reserved[0]); ++k)
    {
      if (p->reserved[k] != 0.0)
        return 1;
    }

  return 0;
}

/*
potsynth_default_parameters()
  Return default parameters
*/

potsynth_parameters
potsynth_default_parameters(void)
{
  potsynth_parameters params;

  memset(&params, 0, sizeof(params)); /* reserved fields too */
  params.eps = SETUP_EPS_DEFAULT;
  params.method = POTSYNTH_METHOD_AUTO;
  params.sigma = 0.0;
  params.w = 0;
  params.rank_tol = 0.0;
  params.nthreads = 0;
  params.npts_hint = 0;
  params.theta_min = 0.0;
  params.theta_max = 0.0;

  return params;
}

/*
potsynth_nlm()
  Number of SH coefficients for degrees lmin..lmax and orders up to mmax,
i.e. the length of a coefficient vector indexed by potsynth_idx()

Inputs: lmin - minimum SH degree
        lmax - maximum SH degree
        mmax - maximum SH order
*/

size_t
potsynth_nlm(const size_t lmin, const size_t lmax, const size_t mmax)
{
  /* sum of 2 min(l, mmax) + 1 over l = lmin..lmax, in closed form: the function is
   * also called with degrees that have not been checked */
  if (lmin > lmax)
    return 0;
  else if (mmax >= lmax)
    return (lmax + 1) * (lmax + 1) - lmin * lmin;
  else if (lmin > mmax)
    return (lmax - lmin + 1) * (2 * mmax + 1);
  else
    return (mmax + 1) * (mmax + 1) - lmin * lmin + (lmax - mmax) * (2 * mmax + 1);
}

/*
potsynth_alloc()
  Allocate a model workspace with user-defined functionals

Inputs: lmin   - minimum SH degree (>= 0)
        lmax   - maximum SH degree (<= POTSYNTH_LMAX)
        mmax   - maximum SH order (<= lmax)
        coef   - 4-pi fully normalized coefficients, indexed by potsynth_idx(l,m,lmin,mmax),
                 length potsynth_nlm(lmin,lmax,mmax); copied
        a      - reference radius (same unit as r)
        rmin   - minimum radius of evaluation points (fast method; ignored by direct method)
        rmax   - maximum radius of evaluation points (fast method; ignored by direct method)
        nfunc  - number of functionals
        func   - functional definitions, length nfunc; rfac arrays are copied
        params - parameters, or NULL for defaults

Return: pointer to workspace, or NULL on error

Notes:
1) Choose [rmin,rmax] as tight as the data allow: a narrower shell needs fewer
radial functions, so evaluation is faster
*/

potsynth_workspace *
potsynth_alloc(const size_t lmin, const size_t lmax, const size_t mmax, const double * coef,
               const double a, const double rmin, const double rmax,
               const size_t nfunc, const potsynth_functional * func, const potsynth_parameters * params)
{
  potsynth_workspace * w;
  potsynth_output * out;
  potsynth_term * term;
  size_t c;

  if (coef == NULL || func == NULL || nfunc == 0)
    {
      POTSYNTH_ERROR_NULL ("coef and functionals must be given", POTSYNTH_EINVAL);
    }

  out = malloc(nfunc * sizeof(potsynth_output));
  term = malloc(nfunc * sizeof(potsynth_term));
  if (out == NULL || term == NULL)
    {
      free(out);
      free(term);
      POTSYNTH_ERROR_NULL ("unable to allocate functional terms", POTSYNTH_ENOMEM);
    }

  /* each functional is one term of coefficient set 0 */
  for (c = 0; c < nfunc; ++c)
    {
      term[c].set = 0;
      term[c].fac = 1.0;
      term[c].rfac = func[c].rfac;
      term[c].theta = func[c].theta;
      term[c].dphi = func[c].dphi;

      out[c].rpow = func[c].rpow;
      out[c].nterm = 1;
      out[c].term = &term[c];
      out[c].component = 0;
      out[c].weight = 0.0;
    }

  w = potsynth_alloc_sets(lmin, lmax, mmax, 1, coef, a, rmin, rmax, NULL, nfunc, out, params);

  free(out);
  free(term);

  return w;
}

/*
potsynth_alloc_sets()
  Allocate a model workspace with several coefficient sets: each output is a
sum of terms, and a term applies one theta and phi operator to one set. All
outputs share one grid (fast method)

Inputs: lmin   - minimum SH degree (>= 0)
        lmax   - maximum SH degree (<= POTSYNTH_LMAX)
        mmax   - maximum SH order (<= lmax)
        nset   - number of coefficient sets
        coef   - 4-pi fully normalized coefficients of the sets, set-major: set s at
                 coef + s * potsynth_nlm(lmin,lmax,mmax), indexed by
                 potsynth_idx(l,m,lmin,mmax); copied
        a      - reference radius (same unit as r)
        rmin   - minimum radius of evaluation points (fast method; ignored by direct method)
        rmax   - maximum radius of evaluation points (fast method; ignored by direct method)
        radial - radial functions of the caller in place of the powers of a/r, or NULL:
                 each output is then sum_j f_j(r) x (its terms with the sets set + j), so
                 that the set of a term is the first of radial->n consecutive sets; a
                 and rpow are not used, and [rmin,rmax] must lie in the range of the
                 functions. radial->f = NULL with n = 1: no radial dependence
        nout   - number of outputs
        out    - output definitions, length nout; terms and rfac arrays are copied
        params - parameters, or NULL for defaults

Return: pointer to workspace, or NULL on error

Notes:
1) The terms of an output must form one field component: either all with the
same operators, or each one of (POTSYNTH_THETA_DP, dphi = 0) and
(POTSYNTH_THETA_PSIN, dphi = 1), the two operators of a horizontal vector, or,
for an output with a given component and weight, each one of
(POTSYNTH_THETA_S2A, dphi = 0) and (POTSYNTH_THETA_S2B, dphi = 1), the two
operators of a horizontal tensor

2) potsynth_alloc() is the case of one set and one term with factor 1 per output
*/

potsynth_workspace *
potsynth_alloc_sets(const size_t lmin, const size_t lmax, const size_t mmax,
                    const size_t nset, const double * coef,
                    const double a, const double rmin, const double rmax,
                    const potsynth_radial * radial,
                    const size_t nout, const potsynth_output * out, const potsynth_parameters * params)
{
  if (coef == NULL || nset == 0 || lmin > lmax || mmax > lmax)
    {
      POTSYNTH_ERROR_NULL ("coefficient sets must be given, with lmin <= lmax and mmax <= lmax", POTSYNTH_EINVAL);
    }
  else
    {
      const size_t nlm = potsynth_nlm(lmin, lmax, mmax);
      const double ** sets = malloc(nset * sizeof(double *));
      potsynth_workspace * w;
      size_t s;

      if (sets == NULL)
        {
          POTSYNTH_ERROR_NULL ("unable to allocate coefficient sets", POTSYNTH_ENOMEM);
        }

      for (s = 0; s < nset; ++s)
        sets[s] = coef + s * nlm;

      w = potsynth_alloc_setp(lmin, lmax, mmax, nset, sets, a, rmin, rmax, radial, nout, out, params);
      free(sets);

      return w;
    }
}

/*
setp_check()
  Check the arguments of potsynth_alloc_setp()

Inputs: params - parameters
        npart  - (output) number of terms of all outputs
        (the other arguments as potsynth_alloc_setp())

Return: success or error (reported)
*/

static int
setp_check(const size_t lmin, const size_t lmax, const size_t mmax,
           const size_t nset, const double * const * sets, const double a,
           const potsynth_radial * radial, const size_t nout, const potsynth_output * out,
           const potsynth_parameters * params, size_t * npart)
{
  const potsynth_parameters p = *params;
  const size_t nfunc = nout;
  const size_t nrad = (radial != NULL) ? radial->n : 0;
  size_t c, t;

  *npart = 0;

  if (lmin > lmax)
    {
      POTSYNTH_ERROR ("lmin must be <= lmax", POTSYNTH_EINVAL);
    }
  else if (mmax > lmax)
    {
      POTSYNTH_ERROR ("mmax must be <= lmax", POTSYNTH_EINVAL);
    }
  else if (lmax > POTSYNTH_LMAX)
    {
      POTSYNTH_ERROR ("lmax exceeds POTSYNTH_LMAX", POTSYNTH_EUNSUP);
    }
  else if (sets == NULL || out == NULL || nout == 0 || nset == 0)
    {
      POTSYNTH_ERROR ("coefficient sets and outputs must be given", POTSYNTH_EINVAL);
    }
  else if (radial != NULL && (radial->n == 0 || (radial->f == NULL && radial->n != 1)))
    {
      POTSYNTH_ERROR ("radial functions must be given (or one function without radial dependence)",
                           POTSYNTH_EINVAL);
    }
  else if (!(a > 0.0) || !isfinite(a))
    {
      POTSYNTH_ERROR ("reference radius must be positive", POTSYNTH_EINVAL);
    }
  else if (!(p.eps > 0.0) || !isfinite(p.eps) || !(p.sigma >= 0.0) || (p.sigma > 0.0 && p.sigma < 1.0) ||
           p.sigma > POTSYNTH_SIGMA_MAX || p.w < 0 || !(p.rank_tol >= 0.0) || p.nthreads < 0)
    {
      /* sigma below 1 would put the spectrum beyond the grid rows; the upper limit keeps
       * the grid size computable (NaN fails the comparisons written with !) */
      POTSYNTH_ERROR ("invalid parameters (eps, sigma, w, rank_tol or nthreads)", POTSYNTH_EINVAL);
    }
  else if (parameters_reserved(&p))
    {
      /* or a later version could not give the fields a meaning */
      POTSYNTH_ERROR ("the reserved fields of the parameters must be zero: start from "
                           "potsynth_default_parameters()", POTSYNTH_EINVAL);
    }
  else if (p.method != POTSYNTH_METHOD_AUTO && p.method != POTSYNTH_METHOD_FAST &&
           p.method != POTSYNTH_METHOD_DIRECT)
    {
      POTSYNTH_ERROR ("invalid method", POTSYNTH_EINVAL);
    }
  else if (!(p.theta_min >= 0.0) || !(p.theta_max >= 0.0) || p.theta_max > M_PI ||
           p.theta_min > ((p.theta_max > 0.0) ? p.theta_max : M_PI))
    {
      POTSYNTH_ERROR ("colatitude range must satisfy 0 <= theta_min <= theta_max <= pi", POTSYNTH_EINVAL);
    }

  for (c = 0; c < nfunc; ++c)
    {
      if (out[c].nterm == 0 || out[c].term == NULL)
        {
          POTSYNTH_ERROR ("each output needs at least one term", POTSYNTH_EINVAL);
        }
      else if (radial == NULL && (long) lmin + out[c].rpow < 0)
        {
          POTSYNTH_ERROR ("lmin + rpow must be >= 0", POTSYNTH_EINVAL);
        }
      else if (out[c].component < 0 || !(out[c].weight >= 0.0) || !isfinite(out[c].weight))
        {
          POTSYNTH_ERROR ("component and weight of an output must be >= 0", POTSYNTH_EINVAL);
        }

      for (t = 0; t < out[c].nterm; ++t)
        {
          const potsynth_term * tm = &(out[c].term[t]);

          if (tm->theta < POTSYNTH_THETA_P || tm->theta > POTSYNTH_THETA_S2B)
            {
              POTSYNTH_ERROR ("invalid theta operator", POTSYNTH_EINVAL);
            }
          else if (tm->dphi != 0 && tm->dphi != 1)
            {
              POTSYNTH_ERROR ("dphi must be 0 or 1", POTSYNTH_EINVAL);
            }
          else if (tm->set >= nset || tm->set + ((nrad > 0) ? nrad : 1) > nset)
            {
              POTSYNTH_ERROR ("coefficient set of a term out of range", POTSYNTH_EINVAL);
            }
          else if (!isfinite(tm->fac))
            {
              POTSYNTH_ERROR ("factor of a term must be finite", POTSYNTH_EINVAL);
            }
          else if (t > 0 &&
                   !(tm->theta == out[c].term[0].theta && tm->dphi == out[c].term[0].dphi) &&
                   !(potsynth_op_family(tm->theta, tm->dphi) == 1 &&
                     potsynth_op_family(out[c].term[0].theta, out[c].term[0].dphi) == 1) &&
                   !(out[c].component > 0 && out[c].weight > 0.0 &&
                     potsynth_op_family(tm->theta, tm->dphi) == 2 &&
                     potsynth_op_family(out[c].term[0].theta, out[c].term[0].dphi) == 2))
            {
              POTSYNTH_ERROR ("terms of an output must form one field component", POTSYNTH_EINVAL);
            }
        }

      *npart += out[c].nterm;
    }


  return POTSYNTH_SUCCESS;
}

/*
setp_functionals()
  The arrays of the functionals of a model, their parts and factors per degree, from
the outputs; and the (empty) arrays of its coefficients

Inputs: w      - workspace, with its degrees and number of functionals
        nset   - number of coefficient sets
        radial - radial functions of the caller, or NULL
        npart  - number of terms of all outputs
        out    - outputs

Return: success or POTSYNTH_ENOMEM (reported)
*/

static int
setp_functionals(potsynth_workspace * w, const size_t nset, const potsynth_radial * radial,
                 const size_t npart, const potsynth_output * out)
{
  const size_t lmax = w->lmax, L1 = lmax + 1, nfunc = w->nfunc;
  const size_t nlm = L1 * (lmax + 2) / 2;
  const size_t nrad = (radial != NULL) ? radial->n : 0;
  size_t c, l, t, k;

  w->nrad = nrad;
  w->rfn = (radial != NULL) ? radial->f : NULL;
  w->rfn_params = (radial != NULL) ? radial->params : NULL;
  w->nset = nset;
  w->nalf = nlm;
  w->npart = npart;
  w->rpow = malloc(nfunc * sizeof(int));
  w->ccomp = malloc(nfunc * sizeof(int));
  w->cwt = malloc(nfunc * sizeof(double));
  w->pbase = malloc((nfunc + 1) * sizeof(size_t));
  w->pset = malloc(npart * sizeof(size_t));
  w->ptheta = malloc(npart * sizeof(int));
  w->pdphi = malloc(npart * sizeof(int));
  w->prfac = potsynth_aligned_calloc(npart * L1 * sizeof(double));
  w->C = potsynth_aligned_calloc(nset * nlm * sizeof(double));
  w->S = potsynth_aligned_calloc(nset * nlm * sizeof(double));
  if (!w->rpow || !w->ccomp || !w->cwt || !w->pbase || !w->pset || !w->ptheta || !w->pdphi || !w->prfac || !w->C || !w->S)
    {
      POTSYNTH_ERROR ("unable to allocate model arrays", POTSYNTH_ENOMEM);
    }

  for (c = 0, k = 0; c < nfunc; ++c)
    {
      w->rpow[c] = (nrad > 0) ? 0 : out[c].rpow;
      w->ccomp[c] = out[c].component;
      w->cwt[c] = out[c].weight;
      w->pbase[c] = k;

      for (t = 0; t < out[c].nterm; ++t, ++k)
        {
          const potsynth_term * tm = &(out[c].term[t]);

          w->pset[k] = tm->set;
          w->ptheta[k] = tm->theta;
          w->pdphi[k] = tm->dphi;

          /* the constant factor is applied only when it is not 1, so that the per-degree
             factors of models of potsynth_alloc() are those of version 1bb53c5 bit for bit
             (the radial weights and hence the fast results may differ in the last bits) */
          for (l = 0; l <= lmax; ++l)
            {
              const double rf = (tm->rfac != NULL) ? tm->rfac[l] : 1.0;
              w->prfac[k * L1 + l] = (tm->fac == 1.0) ? rf : tm->fac * rf;
            }
        }
    }
  w->pbase[nfunc] = k;


  return POTSYNTH_SUCCESS;
}

/*
setp_components()
  Find the irreducible components of the functionals, and check those given by the
caller

Return: success or error (reported)
*/

static int
setp_components(potsynth_workspace * w)
{
  const size_t nfunc = w->nfunc;
  size_t * grp = malloc(nfunc * sizeof(size_t));
  size_t c, c2;
  int bad = 0;

  if (grp == NULL)
    {
      POTSYNTH_ERROR ("unable to allocate model arrays", POTSYNTH_ENOMEM);
    }

  w->ncomp = potsynth_components(w, grp);

  /* the outputs of a component given by the caller must have the same radial power (one
     radial basis bounds the error of the component) */
  for (c = 0; c < nfunc && !bad; ++c)
    {
      for (c2 = 0; c2 < c && !bad; ++c2)
        bad = (grp[c2] == grp[c] && w->rpow[c2] != w->rpow[c]);
    }

  free(grp);

  if (bad)
    {
      POTSYNTH_ERROR ("outputs of a component must have the same radial power", POTSYNTH_EINVAL);
    }

  return POTSYNTH_SUCCESS;
}

/*
setp_coefficients()
  Copy the coefficients of the sets from the public layout (degree by degree,
potsynth_idx()) to the internal one (order by order)

Inputs: w    - workspace
        sets - coefficients of each set
*/

static void
setp_coefficients(potsynth_workspace * w, const double * const * sets)
{
  const size_t lmin = w->lmin, lmax = w->lmax, mmax = w->mmax, nset = w->nset, nlm = w->nalf;
  size_t l, m, s;

  for (s = 0; s < nset; ++s)
    {
      const double * cs = sets[s];
      double * C = w->C + s * nlm;
      double * S = w->S + s * nlm;

      for (l = lmin; l <= lmax; ++l)
        {
          const size_t M = (l < mmax) ? l : mmax;

          for (m = 0; m <= M; ++m)
            {
              const size_t idx = potsynth_alf_idx(l, m, lmax);
              const long ll = (long) l, lm = (long) m, llmin = (long) lmin, lmmax = (long) mmax;

              C[idx] = cs[potsynth_idx(ll, lm, llmin, lmmax)];
              if (m > 0)
                S[idx] = cs[potsynth_idx(ll, -lm, llmin, lmmax)];
            }
        }
    }
}

/*
setp_fast()
  Set up the fast method: the grid, the check against the direct sum, and the
warning of a tolerance that was not reached

Return: success or error (reported)
*/

static int
setp_fast(potsynth_workspace * w)
{
  int status = potsynth_fast_init(w);

  /* check the set-up against the direct sum at points where the error of the window
   * is likely to be largest (potsynth_fast_check(); automatic width only). The check
   * reports: the width is the one of the rule before set-up, and the grid is not
   * built again */
  if (status == POTSYNTH_SUCCESS && w->params.w <= 0)
    {
      const double ratio = potsynth_fast_check(w);

      if (ratio < 0.0)
        {
          status = (int) -ratio;
          potsynth_error("the check after set-up failed (out of memory, or the radial "
                         "functions of the caller failed)", __FILE__, __LINE__, status);
        }
      else
        w->check_err = ratio;
    }

  /* a tolerance that was not reached is reported once; the set-up succeeds, and
   * potsynth_get_info() returns the flags and the accuracy that it supports */
  if (status == POTSYNTH_SUCCESS)
    {
      double claim;
      const int flags = tol_status(w, &claim);

      if (flags)
        {
          const double err = w->radial_workspace_p->err;
          char msg[320];
          int n;

          n = snprintf(msg, sizeof(msg), "requested accuracy not reached (eps = %.3g):", w->params.eps);
          if (flags & POTSYNTH_TOL_RADIAL)
            n += snprintf(msg + n, sizeof(msg) - (size_t) n, " bound of the radial error %.3g above its "
                          "tolerance %.3g;", err, potsynth_radial_tol(&(w->params)));
          if (flags & POTSYNTH_TOL_CHECK)
            n += snprintf(msg + n, sizeof(msg) - (size_t) n, " error of the check after set-up %.3g "
                          "above eps;", w->check_err);
          snprintf(msg + n, sizeof(msg) - (size_t) n, " the set-up supports eps = %.3g "
                   "(eps_claim of potsynth_get_info())", claim);
          potsynth_warning(msg, __FILE__, __LINE__, POTSYNTH_ETOL);
        }
    }

  return status;
}

/*
potsynth_alloc_setp()
  potsynth_alloc_sets() with the coefficient sets given by pointers, so that a
front-end can use the arrays of its caller without copying them into one block

Inputs: sets - coefficients of each set, sets[s] indexed by
               potsynth_idx(l,m,lmin,mmax); length nset; copied
        (the other arguments as for potsynth_alloc_sets())

Return: pointer to workspace, or NULL on error
*/

potsynth_workspace *
potsynth_alloc_setp(const size_t lmin, const size_t lmax, const size_t mmax,
                    const size_t nset, const double * const * sets,
                    const double a, const double rmin, const double rmax,
                    const potsynth_radial * radial,
                    const size_t nout, const potsynth_output * out, const potsynth_parameters * params)
{
  potsynth_parameters p = (params != NULL) ? *params : potsynth_default_parameters();
  const size_t nfunc = nout;
  potsynth_workspace * w;
  size_t npart;
  int status;

  /* as for the other parameters, 0 is the default: parameters that were set to zero
   * and not taken from potsynth_default_parameters() are valid */
  if (p.eps == 0.0)
    p.eps = SETUP_EPS_DEFAULT;

  if (setp_check(lmin, lmax, mmax, nset, sets, a, radial, nout, out, &p, &npart) != POTSYNTH_SUCCESS)
    return NULL; /* reported by setp_check() */

  w = calloc(1, sizeof(potsynth_workspace));
  if (w == NULL)
    {
      POTSYNTH_ERROR_NULL ("unable to allocate workspace", POTSYNTH_ENOMEM);
    }

  w->lmin = lmin;
  w->lmax = lmax;
  w->mmax = mmax;
  w->a = a;
  w->rmin = rmin;
  w->rmax = rmax;
  w->nfunc = nfunc;
  w->nout = nfunc;
  w->params = p;
  w->check_err = -1.0;
  w->nthreads = potsynth_max_threads(p.nthreads);
  w->th_lo = p.theta_min;
  w->th_hi = (p.theta_max > 0.0) ? p.theta_max : M_PI;

  if (p.method == POTSYNTH_METHOD_AUTO)
    {
      /* the fast method needs the radial range of the points */
      if (rmin > 0.0 && rmin <= rmax && isfinite(rmax))
        w->method = auto_method(lmax, nfunc, &p);
      else
        w->method = POTSYNTH_METHOD_DIRECT;
    }
  else
    w->method = p.method;

  if (w->method == POTSYNTH_METHOD_FAST && !(rmin > 0.0 && rmin <= rmax && isfinite(rmax)))
    {
      potsynth_free(w);
      POTSYNTH_ERROR_NULL ("fast method needs 0 < rmin <= rmax", POTSYNTH_EINVAL);
    }

  /* the functionals, their components, and the coefficients */
  if (setp_functionals(w, nset, radial, npart, out) != POTSYNTH_SUCCESS ||
      potsynth_op_table(w) != POTSYNTH_SUCCESS ||
      setp_components(w) != POTSYNTH_SUCCESS)
    {
      potsynth_free(w);
      return NULL; /* reported by the function that failed */
    }

  setp_coefficients(w, sets);

  w->alf_workspace_p = potsynth_alf_alloc(lmax);
  if (w->alf_workspace_p == NULL)
    {
      potsynth_free(w);
      return NULL; /* reported by potsynth_alf_alloc() */
    }

  status = (w->method == POTSYNTH_METHOD_FAST) ? setp_fast(w) : potsynth_direct_init(w);
  if (status)
    {
      potsynth_free(w);
      return NULL; /* reported above */
    }

  /* the fast method evaluates from the grid: its copy of the coefficients, which
     can be large for a model with many sets, is not needed any more */
  if (w->method == POTSYNTH_METHOD_FAST)
    {
      potsynth_aligned_free(w->C);
      potsynth_aligned_free(w->S);
      w->C = NULL;
      w->S = NULL;
    }

  return w;
}

/*
potsynth_radial_eval()
  Radial functions of the caller at a radius (models with w->nrad > 0)

Inputs: w     - workspace
        r     - radius
        first - (output) first function that is nonzero at r
        n     - (output) number of functions that are nonzero at r
        f     - (output) their values, f[0..n-1]; length nrad

Return: success, or POTSYNTH_EDOM if r is outside of the range of the functions
*/

int
potsynth_radial_eval(const potsynth_workspace * w, const double r, size_t * first, size_t * n, double * f)
{
  *first = 0;
  *n = 1;

  if (w->rfn == NULL)
    {
      f[0] = 1.0; /* no radial dependence */
      return POTSYNTH_SUCCESS;
    }

  if (w->rfn(r, first, n, f, NULL, w->rfn_params) != POTSYNTH_SUCCESS || *n == 0 || *n > w->nrad || *first > w->nrad - *n)
    return POTSYNTH_EDOM;

  return POTSYNTH_SUCCESS;
}

/*
potsynth_free()
  Free model workspace
*/

void
potsynth_free(potsynth_workspace * w)
{
  if (w == NULL)
    return; /* as free(NULL) */

  free(w->rpow);
  free(w->ccomp);
  free(w->cwt);
  free(w->pbase);
  free(w->pset);
  free(w->ptheta);
  free(w->obase);
  free(w->ofunc);
  free(w->opart);
  free(w->osub);
  free(w->oterm);
  free(w->pdphi);
  potsynth_aligned_free(w->prfac);
  potsynth_aligned_free(w->C);
  potsynth_aligned_free(w->S);
  potsynth_alf_free(w->alf_workspace_p);
  potsynth_aligned_free(w->grid);
  potsynth_radial_free(w->radial_workspace_p);
  potsynth_direct_free(w);
  free(w->omap);
  free(w);
}

/*
potsynth_get_info()
  Return parameters chosen during set-up

Inputs: info - (output) parameters
        w    - workspace

Notes:
1) The fast method fields are 0 for the direct method
*/

int
potsynth_get_info(potsynth_info * info, const potsynth_workspace * w)
{
  if (info == NULL || w == NULL)
    {
      POTSYNTH_ERROR ("info and model must be given", POTSYNTH_EINVAL);
    }

  memset(info, 0, sizeof(potsynth_info));

  info->lmin = w->lmin;
  info->lmax = w->lmax;
  info->mmax = w->mmax;
  info->nfunc = w->nfunc;
  info->nout = w->nout;
  info->method = w->method;

  if (w->method == POTSYNTH_METHOD_FAST)
    {
      info->w = w->w;
      info->sigma = w->sigma;
      info->rho = w->radial_workspace_p->rho;
      info->ncheb = w->radial_workspace_p->ncheb;
      info->nf1 = w->nf1;
      info->nf2 = w->nf2;
      info->nrows = w->nrows;
      info->grid_bytes = w->nrows * w->ncols * w->nlayp * sizeof(double);
      info->err_radial = w->radial_workspace_p->err;
      info->err_check = w->check_err;
      info->tol_status = tol_status(w, &(info->eps_claim));
    }

  info->ncomp = w->ncomp;
  info->rmin = w->rmin;
  info->rmax = w->rmax;
  info->eps = w->params.eps;
  info->theta_min = w->th_lo;
  info->theta_max = w->th_hi;

  return POTSYNTH_SUCCESS;
}

/*
tol_status()
  The tolerances a set-up of the fast method did not reach, and the accuracy it
supports

Inputs: w     - workspace (fast method)
        claim - (output) smallest eps the set-up supports: the largest of eps,
                twice the bound of the radial error (the radial step has half of
                eps) and the error of the check after set-up, of those that are
                known; -1 if neither is known (radial functions of the caller with
                a given window width, or a model file written before the errors were
                stored); HUGE_VAL if an error is not a number

Return: 0, or the sum of POTSYNTH_TOL_RADIAL (the bound of the radial error is
above the tolerance of the radial step) and POTSYNTH_TOL_CHECK (the error of
the check after set-up is above eps)
*/

static int
tol_status(const potsynth_workspace * w, double * claim)
{
  const double err = w->radial_workspace_p->err, chk = w->check_err, eps = w->params.eps;
  int flags = 0;

  /* -1: not known. An error that is not a number counts as a tolerance not reached */
  const int have_err = !(err < 0.0), have_chk = !(chk < 0.0);

  *claim = (have_err || have_chk) ? eps : -1.0;

  if (have_err)
    {
      if (!(err <= potsynth_radial_tol(&(w->params))))
        flags |= POTSYNTH_TOL_RADIAL;
      *claim = fmax(*claim, 2.0 * err);
    }

  if (have_chk)
    {
      if (!(chk <= eps))
        flags |= POTSYNTH_TOL_CHECK;
      *claim = fmax(*claim, chk);
    }

  /* fmax() ignores a NaN: an error that is not a number supports no eps */
  if (isnan(err) || isnan(chk))
    *claim = HUGE_VAL;

  return flags;
}

/*
auto_method()
  Choose the evaluation method for POTSYNTH_METHOD_AUTO

Inputs: lmax   - maximum SH degree
        nfunc  - number of functionals
        params - parameters (eps, npts_hint)

Return: POTSYNTH_METHOD_FAST or POTSYNTH_METHOD_DIRECT

Notes:
1) Without a hint (npts_hint = 0), the fast method is used for
lmax >= POTSYNTH_AUTO_LMIN

2) With a hint, the method with the smaller estimated total time for
npts_hint points is chosen:

fast:   t_setup + n t_fast,   direct: n t_direct

with the empirical cost models (seconds on one thread; the choice depends on
their ratios, which change little with the number of threads):

t_setup  = 2.3e-10 nlay L^3 + 1.4e-7 nlay L^2 + 2.8e-4 nfunc + 1.1e-3
t_direct = (2.3e-10 L^2 + 7.8e-9 L) (1 + (nfunc - 1)/2)
t_fast   = 9.3e-11 w^2 nlay + 1.3e-7

where nlay = nfunc * rho is the number of grid functionals; the radial rank is
estimated from eps as rho ~ 2 + 0.7 log10(1/eps)

3) The constants were fitted in December 2026 to times on one thread of an Intel
Core Ultra 7 265H, for magnetic models of degrees 13 to 360 with 1, 3 and 8
functionals at eps = 1e-6 and 1e-10 on a shell 500 km thick. For these 60 models and
1e2 to 1e9 points, the method chosen took at most 1.45 times the time of the
faster one; near the break-even both methods cost about the same
*/

static int
auto_method(const size_t lmax, const size_t nfunc, const potsynth_parameters * params)
{
  if (params->npts_hint == 0)
    {
      return (lmax >= POTSYNTH_AUTO_LMIN) ? POTSYNTH_METHOD_FAST : POTSYNTH_METHOD_DIRECT;
    }
  else
    {
      const double L = (double) lmax;
      const double n = (double) params->npts_hint;
      const double sigma = (params->sigma > 0.0) ? params->sigma : 2.0;
      const double ww = (params->w > 0) ? (double) params->w :
                        (double) potsynth_window_choose(params->eps, sigma);
      const double rho = 2.0 + 0.7 * fmax(0.0, -log10(params->eps));
      const double nlay = (double) nfunc * rho;
      const double t_setup = 2.3e-10 * nlay * L * L * L + 1.4e-7 * nlay * L * L + 2.8e-4 * (double) nfunc + 1.1e-3;
      const double t_direct = (2.3e-10 * L * L + 7.8e-9 * L) * (1.0 + 0.5 * ((double) nfunc - 1.0));
      const double t_fast = 9.3e-11 * ww * ww * nlay + 1.3e-7;

      return (t_setup + n * t_fast < n * t_direct) ? POTSYNTH_METHOD_FAST : POTSYNTH_METHOD_DIRECT;
    }
}

/*
potsynth_set_outputs()
  Define the outputs of a model as linear combinations of its functionals; used
by the front-ends (e.g. 6 tensor components from 5 functionals)

Inputs: w    - workspace
        nout - number of outputs per point
        map  - output k = sum_c map[k*nfunc + c] functional c, length nout*nfunc; copied

Return: success or error

Notes:
1) potsynth_eval() then writes nout outputs per point, out[k*n + i]
*/

int
potsynth_set_outputs(potsynth_workspace * w, const size_t nout, const double * map)
{
  if (nout < w->nfunc || map == NULL)
    {
      POTSYNTH_ERROR ("invalid output map", POTSYNTH_EINVAL);
    }

  free(w->omap); /* a map set before */
  w->omap = malloc(nout * w->nfunc * sizeof(double));
  if (w->omap == NULL)
    {
      POTSYNTH_ERROR ("unable to allocate output map", POTSYNTH_ENOMEM);
    }

  memcpy(w->omap, map, nout * w->nfunc * sizeof(double));
  w->nout = nout;

  return POTSYNTH_SUCCESS;
}
