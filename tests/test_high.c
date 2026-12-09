/*
 * test_high.c
 *
 * Both methods at high degree against a closed form: degree 2190 (that of EGM2008)
 * and POTSYNTH_LMAX.
 *
 * Above degree 1370 the Legendre columns are scaled, and above about 1930 there are
 * colatitudes where sin^m(theta) is below the smallest double for orders m whose
 * functions are not small there (near 25 degrees from a pole at degree 2190). The
 * other tests of values stop at degree 360.
 *
 * The model is a zonal kernel about an oblique axis (theta0, phi0). With
 *
 *   C_lm = c_l Pbar_l^m(cos theta0) cos(m phi0),  S_lm = c_l Pbar_l^m(cos theta0) sin(m phi0)
 *
 * the addition theorem gives, on the sphere r = a,
 *
 *   V = F(t) = sum_l c_l (2l+1) P_l(t),
 *   t = cos(theta) cos(theta0) + sin(theta) sin(theta0) cos(phi - phi0)
 *
 * with the Legendre polynomials P_l, which need no scaling. With
 *
 *   t1 = dt/dtheta = -sin(theta) cos(theta0) + cos(theta) sin(theta0) cos(phi - phi0),
 *   t2 = (dt/dphi) / sin(theta) = -sin(theta0) sin(phi - phi0)
 *
 * the five operators of the library applied to V are
 *
 *   P: F,   DP: F' t1,   PSIN d/dphi: F' t2,   S2A: F'' (t1^2 - t2^2),   S2B d/dphi: F'' t1 t2
 *
 * (the terms in F' of the last two cancel). The coefficients are formed with the
 * columns of the library at theta0, where no power of sin(theta0) is small; a wrong
 * value of a column at theta0 or at a point breaks the identity.
 */

#define TEST_HIGH_THETA0             1.2
#define TEST_HIGH_PHI0               0.7

/* coefficients c_l (2l+1) = al[l] of the kernel, layout of potsynth_idx(l,m,0,L) */
static double *
test_high_coef(const size_t L, const double * al)
{
  const double x0 = cos(TEST_HIGH_THETA0), s0 = sin(TEST_HIGH_THETA0);
  double * coef = malloc(potsynth_nlm(0, L, L) * sizeof(double));
  double * Q = malloc((L + 1) * POTSYNTH_NB * sizeof(double));
  potsynth_alf_workspace * w = potsynth_alf_alloc(L);
  double x[POTSYNTH_NB], s[POTSYNTH_NB];
  size_t j, l, m;

  for (j = 0; j < POTSYNTH_NB; ++j)
    {
      x[j] = x0;
      s[j] = s0;
    }

  for (m = 0; m <= L; ++m)
    {
      /* Pbar = Q sin^m 2^scale; Q 2^scale = Pbar / sin^m is far from overflow at theta0 */
      const double sm = pow(s0, (double) m);
      const double cm = cos((double) m * TEST_HIGH_PHI0), sn = sin((double) m * TEST_HIGH_PHI0);

      potsynth_alf_column(m, x, s, Q, NULL, NULL, w);

      for (l = m; l <= L; ++l)
        {
          const double q = Q[(l - m) * POTSYNTH_NB];
          const double p = (m > 0) ? ldexp(q, w->scale[m]) * sm : q;
          const double c = al[l] / (2.0 * (double) l + 1.0) * p;

          coef[potsynth_idx((long) l, (long) m, 0L, (long) L)] = c * cm;
          if (m > 0)
            coef[potsynth_idx((long) l, -(long) m, 0L, (long) L)] = c * sn;
        }
    }

  potsynth_alf_free(w);
  free(Q);

  return coef;
}

/* the five operators applied to the kernel at a point: P, DP, PSIN d/dphi, S2A, S2B d/dphi */
static void
test_high_ref(const size_t L, const double * al, const double theta, const double phi, double * v)
{
  const double st = sin(theta), ct = cos(theta), dp = phi - TEST_HIGH_PHI0;
  const double s0 = sin(TEST_HIGH_THETA0), c0 = cos(TEST_HIGH_THETA0);
  const double t = ct * c0 + st * s0 * cos(dp);
  const double t1 = -st * c0 + ct * s0 * cos(dp), t2 = -s0 * sin(dp);
  double p0 = 1.0, p1 = t, d0 = 0.0, d1 = 1.0, e0 = 0.0, e1 = 0.0; /* P, P', P'' of l-2, l-1 */
  double F = al[0] + ((L >= 1) ? al[1] * t : 0.0), F1 = (L >= 1) ? al[1] : 0.0, F2 = 0.0;
  size_t l;

  for (l = 2; l <= L; ++l)
    {
      const double dl = (double) l;
      const double p = ((2.0 * dl - 1.0) * t * p1 - (dl - 1.0) * p0) / dl;
      const double d = d0 + (2.0 * dl - 1.0) * p1;
      const double e = e0 + (2.0 * dl - 1.0) * d1;

      F += al[l] * p;
      F1 += al[l] * d;
      F2 += al[l] * e;

      p0 = p1;
      p1 = p;
      d0 = d1;
      d1 = d;
      e0 = e1;
      e1 = e;
    }

  v[0] = F;
  v[1] = F1 * t1;
  v[2] = F1 * t2;
  v[3] = F2 * (t1 * t1 - t2 * t2);
  v[4] = F2 * t1 * t2;
}

/* the five functionals, on the sphere r = a */
static void
test_high_func(const double * ones, potsynth_functional * func)
{
  const int ops[5] = { POTSYNTH_THETA_P, POTSYNTH_THETA_DP, POTSYNTH_THETA_PSIN,
                       POTSYNTH_THETA_S2A, POTSYNTH_THETA_S2B };
  const int dphi[5] = { 0, 0, 1, 0, 1 };
  size_t c;

  for (c = 0; c < 5; ++c)
    func[c] = (potsynth_functional) { 1, ones, ops[c], dphi[c] };
}

/* direct method, all five operators, at points over the sphere: the colatitudes where
 * the scaling matters, both poles and the equator */
static void
test_high_direct(const size_t L, const double tol)
{
  const size_t n = 40;
  const double a = 6371.2;
  double * al = malloc((L + 1) * sizeof(double));
  double * ones = malloc((L + 1) * sizeof(double));
  double r[40], theta[40], phi[40], out[5 * 40], ref[5];
  double e[3] = { 0.0, 0.0, 0.0 }, vmax[3] = { 0.0, 0.0, 0.0 };
  potsynth_parameters params = potsynth_default_parameters();
  potsynth_functional func[5];
  potsynth_workspace * w;
  potsynth_eval_workspace * ew;
  double * coef;
  size_t i, l;

  for (l = 0; l <= L; ++l)
    {
      al[l] = 2.0 * test_urand() - 1.0;
      ones[l] = 1.0;
    }

  for (i = 0; i < n; ++i)
    {
      r[i] = a;
      phi[i] = 2.0 * M_PI * test_urand();
      theta[i] = 0.2 + 0.4 * test_urand();   /* sin^m(theta) small, functions not */
      if (i >= 16)
        theta[i] = M_PI - theta[i];
      if (i >= 30)
        theta[i] = acos(2.0 * test_urand() - 1.0);
    }

  theta[37] = 0.0;
  theta[38] = M_PI;
  theta[39] = 0.5 * M_PI;

  coef = test_high_coef(L, al);
  test_high_func(ones, func);
  params.method = POTSYNTH_METHOD_DIRECT;
  w = potsynth_alloc(0, L, L, coef, a, a, a, 5, func, &params);
  ew = potsynth_eval_alloc(0, w);
  ps_test_int(potsynth_eval(n, r, theta, phi, out, ew), POTSYNTH_SUCCESS, "high: direct method, L=%zu", L);

  /* errors of the scalar, the horizontal vector and the horizontal tensor */
  for (i = 0; i < n; ++i)
    {
      test_high_ref(L, al, theta[i], phi[i], ref);

      e[0] = fmax(e[0], fabs(out[i] - ref[0]));
      e[1] = fmax(e[1], hypot(out[n + i] - ref[1], out[2 * n + i] - ref[2]));
      e[2] = fmax(e[2], hypot(out[3 * n + i] - ref[3], 2.0 * (out[4 * n + i] - ref[4])));
      vmax[0] = fmax(vmax[0], fabs(ref[0]));
      vmax[1] = fmax(vmax[1], hypot(ref[1], ref[2]));
      vmax[2] = fmax(vmax[2], hypot(ref[3], 2.0 * ref[4]));
    }

  ps_test(!(e[0] <= tol * vmax[0]), "high: direct L=%zu, P vs closed form (error %.2e)", L, e[0] / vmax[0]);
  ps_test(!(e[1] <= tol * vmax[1]), "high: direct L=%zu, DP and PSIN vs closed form (error %.2e)", L,
          e[1] / vmax[1]);
  ps_test(!(e[2] <= tol * vmax[2]), "high: direct L=%zu, S2A and S2B vs closed form (error %.2e)", L,
          e[2] / vmax[2]);

  potsynth_eval_free(ew);
  potsynth_free(w);
  free(coef);
  free(al);
  free(ones);
}

/* fast method at degree 2190 on the sphere r = a, for the colatitudes where the scaling
 * matters: DP (columns E) and S2A (columns Q and G) */
static void
test_high_fast(void)
{
  const size_t L = 2190, n = 400;
  const double a = 6371.2, th_lo = 0.40, th_hi = 0.52, eps = 1.0e-8;
  double * al = malloc((L + 1) * sizeof(double));
  double * ones = malloc((L + 1) * sizeof(double));
  double * r = malloc(n * sizeof(double));
  double * theta = malloc(n * sizeof(double));
  double * phi = malloc(n * sizeof(double));
  double * out = malloc(2 * n * sizeof(double));
  double e[2] = { 0.0, 0.0 }, vmax[2] = { 0.0, 0.0 }, ref[5];
  potsynth_parameters params = potsynth_default_parameters();
  potsynth_functional five[5], func[2];
  potsynth_workspace * w;
  potsynth_eval_workspace * ew;
  potsynth_info info;
  double * coef;
  size_t i, l;

  for (l = 0; l <= L; ++l)
    {
      al[l] = 2.0 * test_urand() - 1.0;
      ones[l] = 1.0;
    }

  for (i = 0; i < n; ++i)
    {
      r[i] = a;
      theta[i] = th_lo + (th_hi - th_lo) * test_urand();
      phi[i] = 2.0 * M_PI * test_urand();
    }

  coef = test_high_coef(L, al);
  test_high_func(ones, five);
  func[0] = five[1];
  func[1] = five[3];

  params.method = POTSYNTH_METHOD_FAST;
  params.eps = eps;
  params.theta_min = th_lo;
  params.theta_max = th_hi;
  w = potsynth_alloc(0, L, L, coef, a, a, a, 2, func, &params);
  potsynth_get_info(&info, w);
  ps_test_int(info.tol_status, 0, "high: fast L=%zu, the set-up reaches eps = %.0e", L, eps);
  ew = potsynth_eval_alloc(0, w);
  ps_test_int(potsynth_eval(n, r, theta, phi, out, ew), POTSYNTH_SUCCESS, "high: fast method, L=%zu", L);

  for (i = 0; i < n; ++i)
    {
      test_high_ref(L, al, theta[i], phi[i], ref);

      e[0] = fmax(e[0], fabs(out[i] - ref[1]));
      e[1] = fmax(e[1], fabs(out[n + i] - ref[3]));
      vmax[0] = fmax(vmax[0], fabs(ref[1]));
      vmax[1] = fmax(vmax[1], fabs(ref[3]));
    }

  ps_test(!(e[0] <= eps * vmax[0]), "high: fast L=%zu, DP vs closed form (error %.2e)", L, e[0] / vmax[0]);
  ps_test(!(e[1] <= eps * vmax[1]), "high: fast L=%zu, S2A vs closed form (error %.2e)", L, e[1] / vmax[1]);

  potsynth_eval_free(ew);
  potsynth_free(w);
  free(coef);
  free(al);
  free(ones);
  free(r);
  free(theta);
  free(phi);
  free(out);
}

static void
test_high(void)
{
  test_high_direct(60, 1.0e-12);
  test_high_direct(2190, 1.0e-10);
  test_high_direct(POTSYNTH_LMAX, 1.0e-10);
  test_high_fast();
}
