/*
 * ops.c
 *
 * The theta operators of the functionals: their terms, the factors and weights of the
 * terms, their mean squares over the sphere and the family they belong to
 *
 * A functional applies one theta operator (POTSYNTH_THETA_xxx) and possibly d/dphi to
 * the surface harmonics. An operator is a sum of terms; each term is a column of the
 * Legendre recursion (Q, E or G) times a factor depending on l and m and a power of
 * sin(theta) (and x), applied at the nodes or points by both methods.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdlib.h>
#include <math.h>

#include "potsynth_internal.h"

/*
 * The operators, in the order of their codes POTSYNTH_THETA_xxx. With s = sin(theta),
 * x = cos(theta), Q = Pbar / s^m and G = -dQ/dx:
 *
 * P:    s^m Q
 * DP:   s^(m-1) E,  E = (dPbar/dtheta) / s^(m-1)
 * PSIN: s^(m-1) Q
 * S2A:  2m(m-1) s^(m-2) Q + (2m - l(l+1)) s^m Q - 2 x s^m G
 * S2B:  (m-1) x s^(m-2) Q + s^m G
 *
 * The factors in front (functions of l and m) are those of potsynth_op_factor()
 */
static const potsynth_op op_table[] =
{
  /* nterm, terms { column, sdef, xpow },                                    family, dphi, even, swap, m0 */
  { 1, { { POTSYNTH_COL_Q, 0, 0 } },                                              0, 0,    1,    0,    1 }, /* P */
  { 1, { { POTSYNTH_COL_E, 1, 0 } },                                              1, 0,    0,    1,    1 }, /* DP */
  { 1, { { POTSYNTH_COL_Q, 1, 0 } },                                              1, 1,    0,    0,    0 }, /* PSIN */
  { 3, { { POTSYNTH_COL_Q, 2, 0 }, { POTSYNTH_COL_Q, 0, 0 }, { POTSYNTH_COL_G, 0, 1 } }, 2, 0, 1, 0,    1 }, /* S2A */
  { 2, { { POTSYNTH_COL_Q, 2, 1 }, { POTSYNTH_COL_G, 0, 0 } },                    2, 1,    1,    1,    0 }  /* S2B */
};

/* the operator with code op, POTSYNTH_THETA_P <= op <= POTSYNTH_THETA_S2B */
const potsynth_op *
potsynth_op_info(const int op)
{
  return &op_table[op - POTSYNTH_THETA_P];
}

/* number of terms of a theta operator */
size_t
potsynth_op_nterm(const int op)
{
  return potsynth_op_info(op)->nterm;
}

/*
potsynth_op_factor()
  Factor multiplying the weights of term sub at degree l and order m
*/

double
potsynth_op_factor(const int op, const size_t sub, const size_t l, const size_t m)
{
  const double dl = (double) l;
  const double dm = (double) m;

  if (op == POTSYNTH_THETA_S2A)
    {
      if (sub == 0)
        return 2.0 * dm * (dm - 1.0);
      else if (sub == 1)
        return 2.0 * dm - dl * (dl + 1.0);
      else
        return -2.0;
    }
  else if (op == POTSYNTH_THETA_S2B)
    {
      return (sub == 0) ? dm - 1.0 : 1.0;
    }

  return 1.0;
}

/*
potsynth_op_msq()
  Mean square over the sphere of a functional operator applied to one
4-pi normalized harmonic Pbar_l^m(cos theta) cos(m phi) (or sin(m phi))

Inputs: op   - operator in theta (POTSYNTH_THETA_xxx)
        dphi - number of phi derivatives (0 or 1)
        l    - degree
        m    - order

Return: mean square (1 for op = P, dphi = 0)

Notes:
1) Exact, from the orthogonality of the spherical harmonics. Spin 1:
dP and Psin d/dphi (the theta and phi components of the surface gradient)
give l(l+1) - m(2l+1)/2 and m(2l+1)/2, with sum l(l+1). Spin 2: S2A and
S2B d/dphi give (l-1)l(l+1)(l+2) - 4 b and b, b = m(2l+1)(l(l+1) - 1 - m^2)/4,
so that S2A^2 + 4 S2B^2 has mean square (l-1)l(l+1)(l+2). A phi derivative
multiplies by m^2.
2) Psin and S2B vanish for m = 0.
*/

double
potsynth_op_msq(const int op, const int dphi, const size_t l, const size_t m)
{
  const double dl = (double) l, dm = (double) m;
  const double ll = dl * (dl + 1.0);
  const double m2 = (dphi > 0) ? dm * dm : 1.0;
  double q;

  if (op == POTSYNTH_THETA_P)
    q = 1.0;
  else if (op == POTSYNTH_THETA_DP)
    q = ll - 0.5 * dm * (2.0 * dl + 1.0);
  else if (op == POTSYNTH_THETA_PSIN)
    q = (m == 0) ? 0.0 : 0.5 * (2.0 * dl + 1.0) / dm;
  else if (op == POTSYNTH_THETA_S2A)
    q = (dl - 1.0) * ll * (dl + 2.0) - dm * (2.0 * dl + 1.0) * (ll - 1.0 - dm * dm);
  else if (op == POTSYNTH_THETA_S2B)
    q = (m == 0) ? 0.0 : 0.25 * (2.0 * dl + 1.0) * (ll - 1.0 - dm * dm) / dm;
  else
    q = 0.0;

  return (l < m) ? 0.0 : fmax(q, 0.0) * m2;
}

/*
potsynth_op_family()
  Field family of a functional operator: 0 = scalar (P), 1 = surface gradient
(dP, Psin d/dphi), 2 = spin-2 horizontal tensor (S2A, S2B d/dphi), -1 = none
(the functional forms a family of its own)
*/

int
potsynth_op_family(const int op, const int dphi)
{
  const potsynth_op * o = potsynth_op_info(op);

  return (dphi == o->dphi) ? o->family : -1;
}

/*
potsynth_op_table()
  The operator terms of the parts (w->nop, obase, ofunc, opart, osub, oterm),
functional-major, then part, then term of the operator; built once, used by both
methods

Return: success or error
*/

int
potsynth_op_table(potsynth_workspace * w)
{
  size_t c, p, t, q;

  w->nop = 0;
  for (p = 0; p < w->npart; ++p)
    w->nop += potsynth_op_nterm(w->ptheta[p]);

  w->obase = malloc((w->nfunc + 1) * sizeof(size_t));
  w->ofunc = malloc((w->nop + 1) * sizeof(size_t));
  w->opart = malloc((w->nop + 1) * sizeof(size_t));
  w->osub = malloc((w->nop + 1) * sizeof(size_t));
  w->oterm = malloc((w->nop + 1) * sizeof(const potsynth_opterm *));
  if (!w->obase || !w->ofunc || !w->opart || !w->osub || !w->oterm)
    {
      POTSYNTH_ERROR ("unable to allocate the operator terms", POTSYNTH_ENOMEM);
    }

  for (c = 0, q = 0; c < w->nfunc; ++c)
    {
      w->obase[c] = q;
      for (p = w->pbase[c]; p < w->pbase[c + 1]; ++p)
        {
          for (t = 0; t < potsynth_op_nterm(w->ptheta[p]); ++t, ++q)
            {
              w->ofunc[q] = c;
              w->opart[q] = p;
              w->osub[q] = t;
              w->oterm[q] = &(potsynth_op_info(w->ptheta[p])->term[t]);
            }
        }
    }
  w->obase[w->nfunc] = q;

  return POTSYNTH_SUCCESS;
}

/*
potsynth_term_factors()
  Factors per degree of one term of a part for order m, used by both methods to
build their weight rows: f[l - m] = beta[l] rfac[l] x (factor of the operator
term), for l from lstart to lmax, and 0 below lstart

Inputs: w    - workspace
        p    - part
        sub  - term of the theta operator of the part
        m    - order
        beta - factors per degree beta[l] (radial expansion, fast method), or NULL
        f    - (output) factors, f[l - m] for l = m..lmax

Return: lstart, the first degree with a nonzero factor: max(lmin, m), or lmax + 1
for P/sin and S2B at m = 0, where they are not defined
*/

size_t
potsynth_term_factors(const potsynth_workspace * w, const size_t p, const size_t sub,
                      const size_t m, const double * beta, double * f)
{
  const size_t L = w->lmax;
  const int op = w->ptheta[p];
  const double * rfac = w->prfac + p * (L + 1);
  size_t lstart = (w->lmin > m) ? w->lmin : m;
  size_t l;

  if (m == 0 && !potsynth_op_info(op)->m0)
    lstart = L + 1;

  for (l = m; l <= L; ++l)
    {
      if (l < lstart)
        f[l - m] = 0.0;
      else if (beta != NULL)
        f[l - m] = beta[l] * rfac[l] * potsynth_op_factor(op, sub, l, m);
      else
        f[l - m] = rfac[l] * potsynth_op_factor(op, sub, l, m);
    }

  return lstart;
}

/*
potsynth_term_weights()
  Weight rows of one term of a part for order m, used by both methods: the
factors of potsynth_term_factors() times the coefficients of one set, so that
wa[l - m] and wb[l - m] multiply the two parts (cos m phi, sin m phi) of the
Legendre column; 0 below lstart

Inputs: w    - workspace
        p    - part
        sub  - term of the theta operator of the part
        set  - coefficient set
        m    - order
        beta - factors per degree beta[l] (radial expansion, fast method), or NULL
        wa   - (output) wa[l - m], l = m..lmax
        wb   - (output) wb[l - m], l = m..lmax

Return: lstart, as potsynth_term_factors()

Notes:
1) A phi derivative turns C cos + S sin into m (S cos - C sin)
*/

size_t
potsynth_term_weights(const potsynth_workspace * w, const size_t p, const size_t sub, const size_t set,
                      const size_t m, const double * beta, double * wa, double * wb)
{
  const size_t L = w->lmax;
  const double dm = (double) m;
  const double * C = w->C + set * w->nalf;
  const double * S = w->S + set * w->nalf;
  const size_t lstart = potsynth_term_factors(w, p, sub, m, beta, wa);
  size_t l;

  for (l = m; l < lstart && l <= L; ++l)
    wb[l - m] = 0.0;

  for (l = lstart; l <= L; ++l)
    {
      const size_t idx = potsynth_alf_idx(l, m, L);
      const double f = wa[l - m];

      if (w->pdphi[p] == 0)
        {
          wa[l - m] = f * C[idx];
          wb[l - m] = f * S[idx];
        }
      else
        {
          wa[l - m] = f * dm * S[idx];
          wb[l - m] = -f * dm * C[idx];
        }
    }

  return lstart;
}
