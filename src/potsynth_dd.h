/*
 * potsynth_dd.h
 *
 * Double-double arithmetic in portable C99 (about 31 significant digits), for the set-up of
 * the radial basis (radial.c)
 *
 * A number is the unevaluated sum h + l of two doubles with |l| <= ulp(h)/2. The error-free
 * sum needs only IEEE addition; the error-free product uses fma() where the target has it in
 * hardware and Dekker's splitting otherwise, so nothing here depends on long double or
 * __float128. Compiling with -ffast-math would break the error-free sums.
 *
 * Contraction (-ffp-contract=fast, which the library is built with): a compiler that may
 * fuse a multiplication into a later addition can replace the rounded product p = a * b,
 * where it is added to something, by the exact one. That breaks an error-free
 * transformation, which needs the same rounded p everywhere (seen with clang -O1 on arm64:
 * the results were then accurate to 16 digits, not 31). So wherever the target has an fma
 * instruction, and contraction is therefore possible, a product that has to be rounded is
 * formed as fma(a, b, +0.0) (dd_prod()), which is not a multiplication the compiler can
 * fuse, and which it cannot turn back into one, because a * b + (+0.0) differs from a * b
 * in the sign of a zero. Without an fma instruction nothing can be contracted and Dekker's
 * splitting is safe. tests/test_dd.c checks the arithmetic to 30 digits in every build.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#ifndef POTSYNTH_DD_H
#define POTSYNTH_DD_H

#include <math.h>

#include "potsynth_internal.h" /* POTSYNTH_HAVE_FMA: the target has an fma instruction */

#ifdef __FAST_MATH__
#error "potsynth_dd.h: the error-free transformations do not survive -ffast-math"
#endif

typedef struct
{
  double h, l;
} dd;

/* a * b rounded to double, in a form that cannot be contracted with a later addition */
static inline double
dd_prod(const double a, const double b)
{
#ifdef POTSYNTH_HAVE_FMA
  return fma(a, b, 0.0);
#else
  return a * b;
#endif
}

static inline dd
dd_set(const double a)
{
  dd r = { a, 0.0 };
  return r;
}

static inline dd
dd_two_sum(const double a, const double b)
{
  const double s = a + b, bb = s - a;
  dd r = { s, (a - (s - bb)) + (b - bb) };
  return r;
}

/* |a| >= |b| */
static inline dd
dd_fast_two_sum(const double a, const double b)
{
  const double s = a + b;
  dd r = { s, b - (s - a) };
  return r;
}

static inline dd
dd_two_prod(const double a, const double b)
{
  const double p = dd_prod(a, b);
#ifdef POTSYNTH_HAVE_FMA
  dd r = { p, fma(a, b, -p) };
#else
  const double ca = 134217729.0 * a, cb = 134217729.0 * b;   /* 2^27 + 1 */
  const double ah = ca - (ca - a), al = a - ah, bh = cb - (cb - b), bl = b - bh;
  dd r = { p, ((ah * bh - p) + ah * bl + al * bh) + al * bl };
#endif
  return r;
}

static inline dd
dd_neg(const dd a)
{
  dd r = { -a.h, -a.l };
  return r;
}

static inline dd
dd_add(const dd a, const dd b)
{
  dd s = dd_two_sum(a.h, b.h);
  const dd t = dd_two_sum(a.l, b.l);

  s = dd_fast_two_sum(s.h, s.l + t.h);
  return dd_fast_two_sum(s.h, s.l + t.l);
}

static inline dd
dd_sub(const dd a, const dd b)
{
  return dd_add(a, dd_neg(b));
}

static inline dd
dd_mul(const dd a, const dd b)
{
  const dd p = dd_two_prod(a.h, b.h);
  return dd_fast_two_sum(p.h, p.l + (a.h * b.l + a.l * b.h));
}

static inline dd
dd_mul_d(const dd a, const double b)
{
  const dd p = dd_two_prod(a.h, b);
  return dd_fast_two_sum(p.h, p.l + a.l * b);
}

static inline dd
dd_div(const dd a, const dd b)
{
  const double q1 = a.h / b.h;
  dd r = dd_sub(a, dd_mul_d(b, q1));
  const double q2 = r.h / b.h;
  double q3;

  r = dd_sub(r, dd_mul_d(b, q2));
  q3 = r.h / b.h;
  return dd_add(dd_fast_two_sum(q1, q2), dd_set(q3));
}

static inline dd
dd_sqrt(const dd a)
{
  double x, ax;

  if (!(a.h > 0.0))
    return dd_set(0.0);
  x = 1.0 / sqrt(a.h);
  ax = dd_prod(a.h, x);
  return dd_two_sum(ax, dd_sub(a, dd_two_prod(ax, ax)).h * (x * 0.5));
}

static inline double
dd_dbl(const dd a)
{
  return a.h + a.l;
}

/* a^n, n >= 0 */
static inline dd
dd_powi(dd a, unsigned long n)
{
  dd r = dd_set(1.0);

  while (n)
    {
      if (n & 1UL)
        r = dd_mul(r, a);
      a = dd_mul(a, a);
      n >>= 1;
    }
  return r;
}

/* cos(pi j / K), 0 <= j <= K: exactly antisymmetric about j = K/2 */
static inline dd
dd_cospi(const unsigned long j, const unsigned long K)
{
  static const dd pi = { 3.141592653589793116e+00, 1.224646799147353207e-16 };
  unsigned long num, den = 2 * K;       /* the angle is pi num / den */
  int neg = 0, sine = 0, k;
  dd x, x2, term, sum;

  num = 2 * j;
  if (num > K)                          /* cos(pi - y) = -cos(y) */
    {
      num = den - num;
      neg = 1;
    }
  if (2 * num > K)                      /* cos(y) = sin(pi/2 - y), y > pi/4 */
    {
      num = K - num;
      sine = 1;
    }

  x = dd_div(dd_mul_d(pi, (double) num), dd_set((double) den));
  x2 = dd_mul(x, x);
  term = sine ? x : dd_set(1.0);
  sum = term;
  for (k = sine ? 3 : 2; k < 40; k += 2)
    {
      term = dd_div(dd_mul(term, x2), dd_set(-(double) (k * (k - 1))));
      sum = dd_add(sum, term);
    }

  return neg ? dd_neg(sum) : sum;
}

/* radial.c: the triangular factor and the Jacobi method of the radial basis; not static,
 * for tests/test_svd.c */
#define POTSYNTH_DD_SWEEPS           100 /* most sweeps of the Jacobi method (it takes about 10) */

void potsynth_dd_qr(const size_t N, const size_t P, dd * X, dd * R);
size_t potsynth_dd_jacobi(const size_t P, dd * R, dd * V);

#endif
