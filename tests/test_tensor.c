/*
 * test_tensor.c
 *
 * Gradient tensors of the front-ends (POTSYNTH_MAG_GRADB, POTSYNTH_GRAV_T)
 * and the tensor frame conversions:
 *
 * - gravity tensor against the 40-digit reference values (GM = a = 1, so the
 *   potential is that of tests/gen_hessian_ref.py), point mass closed form
 * - magnetic grad B against finite differences of B, and against the
 *   gravity front-end for the same potential (grad B = -T)
 * - B and grad B evaluated together equal separate models (direct, bitwise)
 * - fast method against direct method for both front-ends, poles included
 * - horizontal shear given directly (POTSYNTH_GRAV_T_SHEAR, POTSYNTH_MAG_GRADB_SHEAR): against
 *   40-digit reference values of T_tt - T_pp for an Earth-like model on a satellite
 *   shell, where the difference of the outputs T_tt and T_pp is limited by their rounding
 * - output counts, NEC conversion, and Cartesian components that do not
 *   depend on the longitude given for a polar point
 */

/* read a Hessian reference file (format of tests/gen_hessian_ref.py) with nrow rows of
 * tensor values: 6, or 7 with the difference T_tt - T_pp */
static int
test_tensor_read(const char * file, const size_t nrow, size_t * L, size_t * n, double * a, double ** coef,
                 double ** r, double ** theta, double ** phi, double ** T)
{
  char filename[1024];
  int64_t hdr[2];
  size_t nlm;
  FILE * fp;
  int ok;

  snprintf(filename, sizeof(filename), "%s/%s", TEST_DATA_DIR, file);
  fp = fopen(filename, "rb");
  if (fp == NULL)
    return -1;

  ok = fread(hdr, sizeof(int64_t), 2, fp) == 2 && fread(a, sizeof(double), 1, fp) == 1;
  *L = (size_t) hdr[0];
  *n = (size_t) hdr[1];
  nlm = potsynth_nlm(0, *L, *L);
  *coef = malloc(nlm * sizeof(double));
  *r = malloc(*n * sizeof(double));
  *theta = malloc(*n * sizeof(double));
  *phi = malloc(*n * sizeof(double));
  *T = malloc(nrow * *n * sizeof(double));
  ok = ok && fread(*coef, sizeof(double), nlm, fp) == nlm;
  ok = ok && fread(*r, sizeof(double), *n, fp) == *n;
  ok = ok && fread(*theta, sizeof(double), *n, fp) == *n;
  ok = ok && fread(*phi, sizeof(double), *n, fp) == *n;
  ok = ok && fread(*T, sizeof(double), nrow * *n, fp) == nrow * *n;
  fclose(fp);

  return ok ? 0 : -1;
}

/* gravity tensor: reference values, point mass */
static void
test_tensor_grav(void)
{
  size_t L, n, i, k;
  double a, * coef, * r, * theta, * phi, * Tref, * T;
  potsynth_parameters params = potsynth_default_parameters();
  potsynth_workspace * w;
  potsynth_eval_workspace * ew;
  potsynth_info info;
  double emax = 0.0, tmax = 0.0;

  ps_test(test_tensor_read("hess_L24_s12.bin", 6, &L, &n, &a, &coef, &r, &theta, &phi, &Tref) != 0,
          "tensor: read reference");

  /* V = GM/r sum (a/r)^l ... with GM = a = 1 is the reference potential */
  params.method = POTSYNTH_METHOD_DIRECT;
  w = potsynth_grav_alloc(0, L, L, coef, 1.0, 1.0, 0.0, 0.0, POTSYNTH_GRAV_T, &params);
  potsynth_get_info(&info, w);
  ps_test_int((int) info.nfunc, 5, "tensor: GRAV_T uses 5 functionals");
  ps_test_int((int) info.nout, 6, "tensor: GRAV_T gives 6 outputs");

  T = malloc(6 * n * sizeof(double));
  ew = potsynth_eval_alloc(0, w);
  potsynth_eval(n, r, theta, phi, T, ew);

  for (k = 0; k < 6 * n; ++k)
    {
      emax = fmax(emax, fabs(T[k] - Tref[k]));
      tmax = fmax(tmax, fabs(Tref[k]));
    }

  ps_test(emax / tmax > 1.0e-13, "tensor: GRAV_T vs reference (error %.2e)", emax / tmax);

  potsynth_eval_free(ew);
  potsynth_free(w);

  /* point mass: T_rr = 2 GM/r^3, T_tt = T_pp = -GM/r^3, off-diagonal 0 */
  {
    const double GM = 3.986004415e14, ae = 6378136.3;
    double one = 1.0, rr[4] = { 6.4e6, 7.0e6, 6.4e6, 6.5e6 }, tt[4] = { 0.0, 1.0, M_PI, 2.0 };
    double pp[4] = { 0.0, 2.0, 1.0, 5.0 }, out[24];
    double e = 0.0;

    w = potsynth_grav_alloc(0, 0, 0, &one, GM, ae, 0.0, 0.0, POTSYNTH_GRAV_T, &params);
    ew = potsynth_eval_alloc(0, w);
    potsynth_eval(4, rr, tt, pp, out, ew);

    for (i = 0; i < 4; ++i)
      {
        const double g3 = GM / (rr[i] * rr[i] * rr[i]);
        const double ref[6] = { 2.0 * g3, 0.0, 0.0, -g3, 0.0, -g3 };

        for (k = 0; k < 6; ++k)
          e = fmax(e, fabs(out[k * 4 + i] - ref[k]) / g3);
      }

    ps_test(e > 1.0e-14, "tensor: point mass (error %.2e)", e);

    potsynth_eval_free(ew);
    potsynth_free(w);
  }

  /* V, g and T together: the first 4 outputs equal the V|G model (bitwise) */
  {
    double * F1 = malloc(10 * n * sizeof(double));
    double * F2 = malloc(4 * n * sizeof(double));
    potsynth_workspace * w2;
    potsynth_eval_workspace * ew2;

    w = potsynth_grav_alloc(0, L, L, coef, 1.0, 1.0, 0.0, 0.0,
                            POTSYNTH_GRAV_V | POTSYNTH_GRAV_G | POTSYNTH_GRAV_T, &params);
    w2 = potsynth_grav_alloc(0, L, L, coef, 1.0, 1.0, 0.0, 0.0, POTSYNTH_GRAV_V | POTSYNTH_GRAV_G, &params);
    ew = potsynth_eval_alloc(0, w);
    ew2 = potsynth_eval_alloc(0, w2);
    potsynth_eval(n, r, theta, phi, F1, ew);
    potsynth_eval(n, r, theta, phi, F2, ew2);

    ps_test(memcmp(F1, F2, 4 * n * sizeof(double)) != 0, "tensor: V, g unchanged with T (bitwise)");
    ps_test(memcmp(F1 + 4 * n, T, 6 * n * sizeof(double)) != 0, "tensor: T unchanged with V, g (bitwise)");
    ps_test_int((int) potsynth_grav_nout(POTSYNTH_GRAV_V | POTSYNTH_GRAV_G | POTSYNTH_GRAV_T), 10,
                "tensor: grav nout V|G|T");

    potsynth_eval_free(ew);
    potsynth_eval_free(ew2);
    potsynth_free(w);
    potsynth_free(w2);
    free(F1);
    free(F2);
  }

  free(coef);
  free(r);
  free(theta);
  free(phi);
  free(Tref);
  free(T);
}

/* magnetic grad B: finite differences of B, consistency with gravity, B unchanged */
static void
test_tensor_mag(void)
{
  const double a = 6371.2, rmin = a + 250.0, rmax = a + 800.0;
  const size_t L = 60, n = 500;
  const size_t nlm = potsynth_nlm(1, L, L);
  double * gh = test_random_coef(1, L, L);
  double * coef = malloc(nlm * sizeof(double));
  double * r = malloc(n * sizeof(double));
  double * theta = malloc(n * sizeof(double));
  double * phi = malloc(n * sizeof(double));
  double * BT = malloc(9 * n * sizeof(double));
  double * B = malloc(3 * n * sizeof(double));
  double * Tg = malloc(6 * n * sizeof(double));
  potsynth_parameters params = potsynth_default_parameters();
  potsynth_workspace * w, * wb, * wg;
  potsynth_eval_workspace * ew, * ewb, * ewg;
  size_t i, k, l, m;
  double e, tmax;

  test_random_points(n, rmin, rmax, r, theta, phi);
  params.method = POTSYNTH_METHOD_DIRECT;

  w = potsynth_mag_alloc(1, L, L, gh, a, rmin, rmax, POTSYNTH_MAG_B | POTSYNTH_MAG_GRADB, &params);
  wb = potsynth_mag_alloc(1, L, L, gh, a, rmin, rmax, POTSYNTH_MAG_B, &params);
  ew = potsynth_eval_alloc(0, w);
  ewb = potsynth_eval_alloc(0, wb);
  potsynth_eval(n, r, theta, phi, BT, ew);
  potsynth_eval(n, r, theta, phi, B, ewb);
  ps_test(memcmp(BT, B, 3 * n * sizeof(double)) != 0, "tensor: B unchanged with grad B (bitwise)");
  ps_test_int((int) potsynth_mag_nout(POTSYNTH_MAG_B | POTSYNTH_MAG_GRADB), 9, "tensor: mag nout B|GRADB");
  ps_test_int((int) potsynth_mag_nout(POTSYNTH_MAG_GRADB), 6, "tensor: mag nout GRADB");
  ps_test_int((int) potsynth_mag_nout(POTSYNTH_MAG_GRADB_SHEAR << 1), 0, "tensor: mag nout invalid flag");

  /* same potential with the gravity front-end: C = g/sqrt(2l+1), GM = a^2 -> grad B = -T */
  for (l = 1; l <= L; ++l)
    {
      for (m = 0; m <= l; ++m)
        {
          const size_t ip = potsynth_idx((long) l, (long) m, 1L, (long) L);
          const size_t im = potsynth_idx((long) l, -(long) m, 1L, (long) L);

          coef[ip] = gh[ip] / sqrt(2.0 * l + 1.0);
          if (m > 0)
            coef[im] = gh[im] / sqrt(2.0 * l + 1.0);
        }
    }

  wg = potsynth_grav_alloc(1, L, L, coef, a * a, a, rmin, rmax, POTSYNTH_GRAV_T, &params);
  ewg = potsynth_eval_alloc(0, wg);
  potsynth_eval(n, r, theta, phi, Tg, ewg);

  e = 0.0;
  tmax = 0.0;
  for (k = 0; k < 6 * n; ++k)
    {
      e = fmax(e, fabs(BT[3 * n + k] + Tg[k]));
      tmax = fmax(tmax, fabs(Tg[k]));
    }

  ps_test(e / tmax > 1.0e-13, "tensor: grad B = -T of the gravity front-end (error %.2e)", e / tmax);

  /* the shear given directly: dB_tp and dB_tt - dB_pp, alone and after the tensor */
  {
    const int qall = POTSYNTH_MAG_B | POTSYNTH_MAG_GRADB | POTSYNTH_MAG_GRADB_SHEAR;
    double * BS = malloc(10 * n * sizeof(double));
    double * S = malloc(2 * n * sizeof(double));
    potsynth_workspace * ws = potsynth_mag_alloc(1, L, L, gh, a, rmin, rmax, POTSYNTH_MAG_GRADB_SHEAR, &params);
    potsynth_workspace * wa = potsynth_mag_alloc(1, L, L, gh, a, rmin, rmax, qall, &params);
    potsynth_eval_workspace * ews = potsynth_eval_alloc(0, ws);
    potsynth_eval_workspace * ewa = potsynth_eval_alloc(0, wa);

    potsynth_eval(n, r, theta, phi, S, ews);
    potsynth_eval(n, r, theta, phi, BS, ewa);

    ps_test_int((int) potsynth_mag_nout(POTSYNTH_MAG_GRADB_SHEAR), 2, "tensor: mag nout SHEAR");
    ps_test_int((int) potsynth_mag_nout(qall), 10, "tensor: mag nout B|GRADB|SHEAR");
    ps_test_int((int) potsynth_mag_nout(POTSYNTH_MAG_BH | POTSYNTH_MAG_GRADB_SHEAR), 4, "tensor: mag nout BH|SHEAR");
    ps_test(memcmp(BS, BT, 9 * n * sizeof(double)) != 0, "tensor: B, grad B unchanged with the shear (bitwise)");
    ps_test(memcmp(S, BS + 7 * n, n * sizeof(double)) != 0 || memcmp(S + n, BS + 9 * n, n * sizeof(double)) != 0,
            "tensor: mag SHEAR alone equals dB_tp and dB_tt - dB_pp of the full request (bitwise)");

    e = 0.0;
    for (i = 0; i < n; ++i)
      e = fmax(e, fabs(BS[9 * n + i] - (BS[6 * n + i] - BS[8 * n + i])));

    ps_test(e / tmax > 1.0e-14, "tensor: dB_tt - dB_pp given directly vs formed (error %.2e)", e / tmax);

    potsynth_eval_free(ews);
    potsynth_eval_free(ewa);
    potsynth_free(ws);
    potsynth_free(wa);
    free(BS);
    free(S);
  }

  /* finite differences of B (covariant derivative formulas, B any vector field) */
  {
    const double hr = 1.0e-3, ht = 2.0e-6;
    double Fd[3 * 7];

    e = 0.0;
    tmax = 0.0;
    for (i = 20; i < 70; ++i)
      {
        const double r0 = r[i], t0 = theta[i], p0 = phi[i];
        const double st = sin(t0), ct = cos(t0);
        double rr[7] = { r0, r0 + hr, r0 - hr, r0, r0, r0, r0 };
        double tt[7] = { t0, t0, t0, t0 + ht, t0 - ht, t0, t0 };
        double pp[7] = { p0, p0, p0, p0, p0, p0 + ht, p0 - ht };
        double fd[6];

        if (st < 0.2)
          continue;

        potsynth_eval(7, rr, tt, pp, Fd, ewb);

#define TEST_TENSOR_B(c, j) Fd[(c) * 7 + (j)]
        fd[0] = (TEST_TENSOR_B(0, 1) - TEST_TENSOR_B(0, 2)) / (2.0 * hr);
        fd[1] = (TEST_TENSOR_B(1, 1) - TEST_TENSOR_B(1, 2)) / (2.0 * hr);
        fd[2] = (TEST_TENSOR_B(2, 1) - TEST_TENSOR_B(2, 2)) / (2.0 * hr);
        fd[3] = ((TEST_TENSOR_B(1, 3) - TEST_TENSOR_B(1, 4)) / (2.0 * ht) + TEST_TENSOR_B(0, 0)) / r0;
        fd[4] = (TEST_TENSOR_B(1, 5) - TEST_TENSOR_B(1, 6)) / (2.0 * ht * r0 * st) -
                TEST_TENSOR_B(2, 0) * ct / (st * r0);
        fd[5] = (TEST_TENSOR_B(2, 5) - TEST_TENSOR_B(2, 6)) / (2.0 * ht * r0 * st) +
                TEST_TENSOR_B(0, 0) / r0 + TEST_TENSOR_B(1, 0) * ct / (st * r0);
#undef TEST_TENSOR_B

        for (k = 0; k < 6; ++k)
          {
            e = fmax(e, fabs(BT[(3 + k) * n + i] - fd[k]));
            tmax = fmax(tmax, fabs(BT[(3 + k) * n + i]));
          }
      }

    ps_test(e / tmax > 1.0e-7, "tensor: grad B vs finite differences of B (error %.2e)", e / tmax);
  }

  potsynth_eval_free(ew);
  potsynth_eval_free(ewb);
  potsynth_eval_free(ewg);
  potsynth_free(w);
  potsynth_free(wb);
  potsynth_free(wg);
  free(gh);
  free(coef);
  free(r);
  free(theta);
  free(phi);
  free(BT);
  free(B);
  free(Tg);
}

/* fast method against direct method for both front-ends, every output */
static void
test_tensor_fast(void)
{
  const double a = 6371.2, rmin = a + 250.0, rmax = a + 800.0;
  const size_t L = 90, n = 2000;
  double * gh = test_random_coef(1, L, L);
  double * r = malloc(n * sizeof(double));
  double * theta = malloc(n * sizeof(double));
  double * phi = malloc(n * sizeof(double));
  double * D = malloc(10 * n * sizeof(double));
  double * F = malloc(10 * n * sizeof(double));
  potsynth_parameters params = potsynth_default_parameters();
  size_t f;

  test_random_points(n, rmin, rmax, r, theta, phi);

  for (f = 0; f < 2; ++f)
    {
      const size_t nout = (f == 0) ? 9 : 10;
      potsynth_workspace * wd, * wf;
      potsynth_eval_workspace * ewd, * ewf;
      double emax = 0.0;
      size_t k, i;

      params.method = POTSYNTH_METHOD_DIRECT;
      params.eps = 1.0e-10;
      if (f == 0)
        wd = potsynth_mag_alloc(1, L, L, gh, a, rmin, rmax, POTSYNTH_MAG_B | POTSYNTH_MAG_GRADB, &params);
      else
        wd = potsynth_grav_alloc(1, L, L, gh, 3.986004415e14, 6378136.3, rmin * 1.0e3, rmax * 1.0e3,
                                 POTSYNTH_GRAV_V | POTSYNTH_GRAV_G | POTSYNTH_GRAV_T, &params);

      params.method = POTSYNTH_METHOD_FAST;
      if (f == 0)
        wf = potsynth_mag_alloc(1, L, L, gh, a, rmin, rmax, POTSYNTH_MAG_B | POTSYNTH_MAG_GRADB, &params);
      else
        wf = potsynth_grav_alloc(1, L, L, gh, 3.986004415e14, 6378136.3, rmin * 1.0e3, rmax * 1.0e3,
                                 POTSYNTH_GRAV_V | POTSYNTH_GRAV_G | POTSYNTH_GRAV_T, &params);

      ewd = potsynth_eval_alloc(0, wd);
      ewf = potsynth_eval_alloc(0, wf);

      if (f == 1)
        {
          for (i = 0; i < n; ++i)
            r[i] *= 1.0e3;
        }

      potsynth_eval(n, r, theta, phi, D, ewd);
      potsynth_eval(n, r, theta, phi, F, ewf);

      if (f == 1)
        {
          for (i = 0; i < n; ++i)
            r[i] *= 1.0e-3;
        }

      for (k = 0; k < nout; ++k)
        {
          double e = 0.0, vmax = 0.0;

          for (i = 0; i < n; ++i)
            {
              e = fmax(e, fabs(F[k * n + i] - D[k * n + i]));
              vmax = fmax(vmax, fabs(D[k * n + i]));
            }

          /* off-diagonal and difference outputs: relative to the tensor size */
          emax = fmax(emax, e / vmax);
        }

      ps_test(emax > 1.0e-9, "tensor: %s fast vs direct, all %zu outputs (error %.2e)",
              (f == 0) ? "mag B|GRADB" : "grav V|G|T", nout, emax);

      potsynth_eval_free(ewd);
      potsynth_eval_free(ewf);
      potsynth_free(wd);
      potsynth_free(wf);
    }

  free(gh);
  free(r);
  free(theta);
  free(phi);
  free(D);
  free(F);
}

/* frame conversions */
static void
test_tensor_frames(void)
{
  const double a = 1.0;
  size_t L, n, i, k;
  double ar, * coef, * r, * theta, * phi, * Tref;
  potsynth_parameters params = potsynth_default_parameters();
  potsynth_workspace * w;
  potsynth_eval_workspace * ew;

  /* NEC mapping on known values */
  {
    double T[6] = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }; /* rr rt rp tt tp pp */
    const double nec[6] = { 4.0, -5.0, 2.0, 6.0, -3.0, 1.0 }; /* NN NE NC EE EC CC */
    int ok = 1;

    potsynth_tensor_rtp2nec(1, T);
    for (k = 0; k < 6; ++k)
      ok = ok && (T[k] == nec[k]);

    ps_test(!ok, "tensor: rtp2nec mapping");
  }

  if (test_tensor_read("hess_L8_s11.bin", 6, &L, &n, &ar, &coef, &r, &theta, &phi, &Tref) != 0)
    {
      ps_test(1, "tensor: read reference for frames");
      return;
    }

  /* the reference starts with 4 longitudes x (0, 1e-12, 1e-6, pi/2, pi - 1e-12, pi):
   * Cartesian components at theta = 0 (and pi) must not depend on phi */
  {
    double rr[8], tt[8], pp[8], out[48], ec = 0.0, tmax = 0.0;
    const double phis[4] = { 0.0, 1.0, 2.5, -2.0 };

    for (i = 0; i < 4; ++i)
      {
        rr[i] = rr[4 + i] = 1.2;
        tt[i] = 0.0;
        tt[4 + i] = M_PI;
        pp[i] = pp[4 + i] = phis[i];
      }

    params.method = POTSYNTH_METHOD_DIRECT;
    w = potsynth_grav_alloc(0, L, L, coef, 1.0, a, 0.0, 0.0, POTSYNTH_GRAV_T, &params);
    ew = potsynth_eval_alloc(0, w);
    potsynth_eval(8, rr, tt, pp, out, ew);
    potsynth_tensor_rtp2xyz(8, tt, pp, out);

    for (k = 0; k < 6; ++k)
      {
        for (i = 1; i < 4; ++i)
          {
            ec = fmax(ec, fabs(out[k * 8 + i] - out[k * 8]));
            ec = fmax(ec, fabs(out[k * 8 + 4 + i] - out[k * 8 + 4]));
          }

        for (i = 0; i < 8; ++i)
          tmax = fmax(tmax, fabs(out[k * 8 + i]));
      }

    ps_test(ec / tmax > 1.0e-14, "tensor: Cartesian components at the poles independent of phi (%.2e)",
            ec / tmax);

    /* trace and Frobenius norm are frame invariants (reference, all points) */
    {
      double * X = malloc(6 * n * sizeof(double));
      double einv = 0.0;

      memcpy(X, Tref, 6 * n * sizeof(double));
      potsynth_tensor_rtp2xyz(n, theta, phi, X);

      for (i = 0; i < n; ++i)
        {
          const double * s = Tref + i;
          const double * x = X + i;
          const double fs = s[0] * s[0] + s[3 * n] * s[3 * n] + s[5 * n] * s[5 * n] +
                            2.0 * (s[n] * s[n] + s[2 * n] * s[2 * n] + s[4 * n] * s[4 * n]);
          const double fx = x[0] * x[0] + x[3 * n] * x[3 * n] + x[5 * n] * x[5 * n] +
                            2.0 * (x[n] * x[n] + x[2 * n] * x[2 * n] + x[4 * n] * x[4 * n]);

          einv = fmax(einv, fabs(x[0] + x[3 * n] + x[5 * n]) / sqrt(fs));
          einv = fmax(einv, fabs(fx - fs) / fs);
        }

      ps_test(einv > 1.0e-14, "tensor: rtp2xyz keeps trace and norm (%.2e)", einv);
      free(X);
    }

    potsynth_eval_free(ew);
    potsynth_free(w);
  }

  free(coef);
  free(r);
  free(theta);
  free(phi);
  free(Tref);
}

/* largest error of the shear (D, 2 T_tp), D = T_tt - T_pp, against reference values */
static double
test_shear_error(const size_t n, const double * D, const double * Ttp, const double * Dref,
                 const double * Ttpref)
{
  double e = 0.0;
  size_t i;

  for (i = 0; i < n; ++i)
    e = fmax(e, hypot(D[i] - Dref[i], 2.0 * (Ttp[i] - Ttpref[i])));

  return e;
}

/* horizontal shear given directly: reference values, the difference of the outputs
 * T_tt and T_pp, fast method at eps = 1e-14, magnetic front-end */
static void
test_tensor_shear(void)
{
  const int qT = POTSYNTH_GRAV_T, qS = POTSYNTH_GRAV_T_SHEAR;
  size_t L, n, i, k;
  double a, * coef, * r, * theta, * phi, * Tref;
  const double * Dref, * Ttpref;
  potsynth_parameters params = potsynth_default_parameters();
  potsynth_workspace * w;
  potsynth_eval_workspace * ew;
  potsynth_info info;
  double * T7, * T6, * S, * dif;
  double smax = 0.0, rmin, rmax, e;

  if (test_tensor_read("shear_L24_s13.bin", 7, &L, &n, &a, &coef, &r, &theta, &phi, &Tref) != 0)
    {
      ps_test(1, "shear: read reference");
      return;
    }

  Ttpref = Tref + 4 * n;
  Dref = Tref + 6 * n;
  T7 = malloc(7 * n * sizeof(double));
  T6 = malloc(6 * n * sizeof(double));
  S = malloc(2 * n * sizeof(double));
  dif = calloc(n, sizeof(double));

  rmin = rmax = r[0];
  for (i = 0; i < n; ++i)
    {
      smax = fmax(smax, hypot(Dref[i], 2.0 * Ttpref[i]));
      rmin = fmin(rmin, r[i]);
      rmax = fmax(rmax, r[i]);
    }

  ps_test_int((int) potsynth_grav_nout(qS), 2, "shear: grav nout SHEAR");
  ps_test_int((int) potsynth_grav_nout(qT | qS), 7, "shear: grav nout T|SHEAR");
  ps_test_int((int) potsynth_grav_nout(POTSYNTH_GRAV_G | qS), 5, "shear: grav nout G|SHEAR");

  /* direct method: the tensor and the shear together */
  params.method = POTSYNTH_METHOD_DIRECT;
  w = potsynth_grav_alloc(0, L, L, coef, 1.0, 1.0, 0.0, 0.0, qT | qS, &params);
  potsynth_get_info(&info, w);
  ps_test(info.nfunc != 5 || info.nout != 7, "shear: T|SHEAR uses 5 functionals for 7 outputs");
  ew = potsynth_eval_alloc(0, w);
  potsynth_eval(n, r, theta, phi, T7, ew);
  potsynth_eval_free(ew);
  potsynth_free(w);

  w = potsynth_grav_alloc(0, L, L, coef, 1.0, 1.0, 0.0, 0.0, qT, &params);
  ew = potsynth_eval_alloc(0, w);
  potsynth_eval(n, r, theta, phi, T6, ew);
  potsynth_eval_free(ew);
  potsynth_free(w);

  ps_test(memcmp(T7, T6, 6 * n * sizeof(double)) != 0, "shear: T unchanged with the shear (bitwise)");

  /* the output T_tt - T_pp is accurate to rounding; the difference of the outputs T_tt
   * and T_pp, each about 300 times larger, is not */
  e = test_shear_error(n, T7 + 6 * n, T7 + 4 * n, Dref, Ttpref) / smax;
  ps_test(e > 5.0e-15, "shear: T_tt - T_pp given directly vs reference (error %.2e)", e);

  for (i = 0; i < n; ++i)
    dif[i] = T7[3 * n + i] - T7[5 * n + i];

  e = test_shear_error(n, dif, T7 + 4 * n, Dref, Ttpref) / smax;
  ps_test(!(e > 1.0e-14), "shear: T_tt - T_pp formed from the outputs has their rounding (error %.2e)", e);

  /* the shear alone: two functionals, T_tp then T_tt - T_pp */
  w = potsynth_grav_alloc(0, L, L, coef, 1.0, 1.0, 0.0, 0.0, qS, &params);
  potsynth_get_info(&info, w);
  ps_test(info.nfunc != 2 || info.nout != 2, "shear: SHEAR uses 2 functionals for 2 outputs");
  ew = potsynth_eval_alloc(0, w);
  potsynth_eval(n, r, theta, phi, S, ew);
  potsynth_eval_free(ew);
  potsynth_free(w);

  ps_test(memcmp(S, T7 + 4 * n, n * sizeof(double)) != 0 || memcmp(S + n, T7 + 6 * n, n * sizeof(double)) != 0,
          "shear: SHEAR alone equals T_tp and T_tt - T_pp of T|SHEAR (bitwise)");

  /* fast method at eps = 1e-14 on the shell: the shear is within eps of the reference */
  params.method = POTSYNTH_METHOD_FAST;
  params.eps = 1.0e-14;

  for (k = 0; k < 2; ++k)
    {
      const int q = (k == 0) ? qS : (qT | qS);

      w = potsynth_grav_alloc(0, L, L, coef, 1.0, 1.0, rmin, rmax, q, &params);
      ew = potsynth_eval_alloc(0, w);
      potsynth_eval(n, r, theta, phi, T7, ew);

      if (k == 0)
        e = test_shear_error(n, T7 + n, T7, Dref, Ttpref) / smax;
      else
        e = test_shear_error(n, T7 + 6 * n, T7 + 4 * n, Dref, Ttpref) / smax;

      ps_test(e > 1.0e-14, "shear: fast method at eps = 1e-14, %s (error %.2e)", (k == 0) ? "SHEAR" : "T|SHEAR", e);

      potsynth_eval_free(ew);
      potsynth_free(w);
    }

  free(coef);
  free(r);
  free(theta);
  free(phi);
  free(Tref);
  free(T7);
  free(T6);
  free(S);
  free(dif);
}

static void
test_tensor(void)
{
  test_tensor_grav();
  test_tensor_mag();
  test_tensor_fast();
  test_tensor_shear();
  test_tensor_frames();
}
