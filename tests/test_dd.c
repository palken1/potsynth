/*
 * test_dd.c
 *
 * Double-double arithmetic of the radial set-up (src/potsynth_dd.h), to 30 digits.
 * The header is compiled here with the flags of the library, so a build whose compiler
 * contracts or reorders the error-free transformations fails these tests: potsynth_dd.h
 * as first written, with clang -O1 -ffp-contract=fast on arm64, gave products accurate
 * to 16 digits only, and the rank at the floor of the radial bound then depended on the
 * build (23 or 24 radial functions in place of 16 on the topographic shell).
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include "potsynth_dd.h"

/* |a - b| */
static double
test_dd_diff(const dd a, const dd b)
{
  const dd d = dd_sub(a, b);

  return fabs(d.h + d.l);
}

static void
test_dd(void)
{
  const dd one = dd_set(1.0);
  size_t i;

  /* error-free product: (1 + 2^-30)^2 = 1 + 2^-29 + 2^-60 */
  {
    const double a = 1.0 + ldexp(1.0, -30);
    const dd p = dd_two_prod(a, a);

    ps_test(!(p.h == 1.0 + ldexp(1.0, -29) && p.l == ldexp(1.0, -60)),
            "dd: two_prod (1 + 2^-30)^2 = %.17g + %.17g", p.h, p.l);
  }

  /* product with low parts: (1 + 2^-30 + 2^-80) (1 - 2^-30) = 1 - 2^-60 + 2^-80 - 2^-110 */
  {
    const dd a = { 1.0 + ldexp(1.0, -30), ldexp(1.0, -80) }, b = { 1.0 - ldexp(1.0, -30), 0.0 };
    const double l = -ldexp(1.0, -60) + ldexp(1.0, -80) - ldexp(1.0, -110);
    const dd p = dd_mul(a, b);

    ps_test(!(p.h == 1.0 && fabs(p.l - l) <= ldexp(1.0, -112)),
            "dd: mul with low parts, 1 + %.17g (expected 1 + %.17g)", p.l, l);
  }

  /* sqrt(2) = 1.41421356237309504880168872420969808 */
  {
    const dd s = dd_sqrt(dd_set(2.0));

    ps_test(!(s.h == 1.4142135623730951 && fabs(s.l - (-9.667293313452913e-17)) <= 1.0e-31),
            "dd: sqrt(2) = %.17g %+.17g", s.h, s.l);
    ps_test(!(test_dd_diff(dd_mul(s, s), dd_set(2.0)) <= 1.0e-31), "dd: sqrt(2)^2 - 2 = %.3g",
            test_dd_diff(dd_mul(s, s), dd_set(2.0)));
  }

  /* 1/3 = 0.333333333333333333333333333333333 */
  {
    const dd t = dd_div(one, dd_set(3.0));

    ps_test(!(t.h == 0.3333333333333333 && fabs(t.l - 1.850371707708594e-17) <= 1.0e-32),
            "dd: 1/3 = %.17g %+.17g", t.h, t.l);
    ps_test(!(test_dd_diff(dd_mul_d(t, 3.0), one) <= 1.0e-31), "dd: 3 (1/3) - 1 = %.3g",
            test_dd_diff(dd_mul_d(t, 3.0), one));
  }

  /* products, quotients and roots of random numbers: (a b) / b = a, sqrt(a)^2 = a */
  {
    double emul = 0.0, esqrt = 0.0;

    for (i = 0; i < 1000; ++i)
      {
        const dd a = dd_add(dd_set(1.0 + test_urand()), dd_set(ldexp(test_urand(), -55)));
        const dd b = dd_add(dd_set(1.0 + test_urand()), dd_set(ldexp(test_urand(), -55)));
        const dd r = dd_sqrt(a);

        emul = fmax(emul, test_dd_diff(dd_div(dd_mul(a, b), b), a));
        esqrt = fmax(esqrt, test_dd_diff(dd_mul(r, r), a));
      }

    ps_test(!(emul <= 1.0e-30), "dd: (a b) / b - a, largest of 1000: %.3g", emul);
    ps_test(!(esqrt <= 1.0e-30), "dd: sqrt(a)^2 - a, largest of 1000: %.3g", esqrt);
  }

  /* powers as the set-up forms them: u^n (1/u)^n = 1 for n = 2193, u = a / (a - 21 km) */
  {
    const dd u = dd_div(dd_set(6378.1363), dd_set(6357.1363));
    const dd p = dd_mul(dd_powi(u, 2193), dd_powi(dd_div(one, u), 2193));

    ps_test(!(test_dd_diff(p, one) <= 1.0e-27), "dd: u^2193 (1/u)^2193 - 1 = %.3g", test_dd_diff(p, one));
  }

  /* cosines of the Chebyshev nodes: cos(pi/3) = 1/2, cos(pi/4) = sqrt(2)/2, and
     cos^2 + sin^2 = 1 at the nodes of K = 46 (sin(pi j / K) = cos(pi (K/2 - j) / K)) */
  {
    const dd c3 = dd_cospi(1, 3), c4 = dd_cospi(1, 4);
    double e = 0.0;

    ps_test(!(test_dd_diff(c3, dd_set(0.5)) <= 1.0e-31), "dd: cos(pi/3) - 1/2 = %.3g",
            test_dd_diff(c3, dd_set(0.5)));
    ps_test(!(test_dd_diff(c4, dd_mul_d(dd_sqrt(dd_set(2.0)), 0.5)) <= 1.0e-31),
            "dd: cos(pi/4) - sqrt(2)/2 = %.3g", test_dd_diff(c4, dd_mul_d(dd_sqrt(dd_set(2.0)), 0.5)));

    for (i = 0; i <= 23; ++i)
      {
        const dd c = dd_cospi(i, 46), s = dd_cospi(23 - i, 46);

        e = fmax(e, test_dd_diff(dd_add(dd_mul(c, c), dd_mul(s, s)), one));
      }
    ps_test(!(e <= 1.0e-30), "dd: cos^2 + sin^2 - 1 at the nodes of K = 46, largest %.3g", e);
  }
}
