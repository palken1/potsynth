/*
 * test_rule.c
 *
 * The rules of the set-up that choose the number of radial functions rho and the
 * window width w, and the status of a set-up that does not reach a tolerance:
 *
 * - rho and w do not decrease as eps does, eps = 1e-3 .. 1e-14 (the bound of the
 *   radial error of a rank does not depend on the tolerance; potsynth 6523ec7 chose
 *   the number of nodes from the tolerance and returns, for the GOCE shell of this
 *   test, rho = 16 at eps = 1e-13 and rho = 13 at eps = 1e-14)
 * - rho and the number of Chebyshev terms are the same when every weight and the
 *   two ends of the shell change in the last place (no step of the rule compares a
 *   rounding residue with a threshold)
 * - a set-up that cannot reach its tolerance succeeds, reports POTSYNTH_ETOL once
 *   through the warning handler, is flagged in potsynth_info, and its error is within
 *   eps_claim; a set-up that reaches eps reports nothing
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

/*
test_rule_weights()
  Weights of g_r, g_h (radial power 2), T_rr and the spin-2 part of the gradient
tensor (radial power 3) of a Kaula model to degree L: degree rms 1 (l = 0),
4.8e-4 (C20), 1e-5 / l^2, each normalized to unit sum of squares (as
potsynth_radial_weights() does)
*/

static void
test_rule_weights(const size_t L, double * wn, int * rpow)
{
  const size_t L1 = L + 1;
  size_t l, c;

  rpow[0] = 2;
  rpow[1] = 2;
  rpow[2] = 3;
  rpow[3] = 3;

  for (l = 0; l <= L; ++l)
    {
      const double dl = (double) l;
      const double sig = (l == 0) ? 1.0 : (l == 1) ? 0.0 : (l == 2) ? 4.8e-4 : 1.0e-5 / (dl * dl);
      const double s2l = sqrt(2.0 * dl + 1.0) * sig;

      wn[l] = (dl + 1.0) * s2l;
      wn[L1 + l] = sqrt(dl * (dl + 1.0)) * s2l;
      wn[2 * L1 + l] = (dl + 1.0) * (dl + 2.0) * s2l;
      wn[3 * L1 + l] = (l < 2) ? 0.0 : sqrt((dl - 1.0) * dl * (dl + 1.0) * (dl + 2.0)) * s2l;
    }

  for (c = 0; c < 4; ++c)
    {
      double norm = 0.0;

      for (l = 0; l <= L; ++l)
        norm += wn[c * L1 + l] * wn[c * L1 + l];
      for (l = 0; l <= L; ++l)
        wn[c * L1 + l] /= sqrt(norm);
    }
}

/*
test_rule_choice()
  rho and w against eps, and rho and the number of Chebyshev terms against a
change of the input in the last place, on three shells: the GOCE shell
(220-281 km) and the topographic surface (21 km inside r = a to 10 km above it)
at L = 2190, and a thick shell (0-2000 km) at L = 360. The GOCE shell reaches
every tolerance; at the tightest tolerances the other two are at the floor of
the bound of the radial error, where the bound stays above the tolerance
*/

static void
test_rule_choice(void)
{
  const double a = 6378.1363, R = 6371.2;
  const double u0s[3] = { a / (R + 281.0), a / (a + 10.0), a / (a + 2000.0) };
  const double u1s[3] = { a / (R + 220.0), a / (a - 21.0), 1.0 };
  const size_t Ls[3] = { 2190, 2190, 360 };
  const char * name[3] = { "GOCE shell", "surface", "thick shell" };
  const double epss[12] = { 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14 };
  uint64_t state = 7;
  size_t s, k, i;

  for (s = 0; s < 3; ++s)
    {
      const size_t L = Ls[s], L1 = L + 1;
      const size_t nf = potsynth_next_smooth((size_t) ceil(2.0 * (2.0 * (double) L + 1.0)), 2);
      const double u0 = u0s[s], u1 = u1s[s];
      double * wn = malloc(4 * L1 * sizeof(double)), * wp = malloc(4 * L1 * sizeof(double));
      size_t lastrho = 0, nfloor = 0, ndiff = 0;
      int lastw = 0, rpow[4];

      if (!wn || !wp)
        {
          ps_test(1, "rule: allocation");
          free(wn);
          free(wp);
          continue;
        }

      /* every weight one unit in the last place up or down */
      test_rule_weights(L, wn, rpow);
      for (i = 0; i < 4 * L1; ++i)
        {
          state = state * 6364136223846793005ULL + 1442695040888963407ULL;
          wp[i] = nextafter(wn[i], (state >> 63) ? 2.0 : 0.0);
        }

      for (k = 0; k < 12; ++k)
        {
          const double eps = epss[k], tol = 0.5 * eps;
          potsynth_radial_workspace * rw = potsynth_radial_alloc(u0, u1, 0, L, 4, rpow, wn, tol);
          potsynth_radial_workspace * rp =
            potsynth_radial_alloc(nextafter(u0, 0.0), nextafter(u1, 2.0), 0, L, 4, rpow, wp, tol);
          const int w = potsynth_window_choose_shell(eps, 2.0, L, nf, 0, 4, rpow, wn, u0, u1);

          ps_test(rw == NULL || rp == NULL, "rule: %s eps=%g allocation", name[s], eps);
          if (rw != NULL && rp != NULL)
            {
              ps_test(rw->rho < lastrho, "rule: %s eps=%g rho=%zu does not fall as eps tightens (was %zu)",
                      name[s], eps, rw->rho, lastrho);
              ps_test(w < lastw, "rule: %s eps=%g w=%d does not fall as eps tightens (was %d)", name[s],
                      eps, w, lastw);
              ps_test(!(rw->err > 0.0 && (rw->err <= tol || (s > 0 && k >= 6))),
                      "rule: %s eps=%g rho=%zu err_radial %.2e (tolerance %.0e)", name[s], eps, rw->rho,
                      rw->err, tol);

              if (rw->err > tol)
                ++nfloor;
              if (rp->rho != rw->rho || rp->ncheb != rw->ncheb)
                ++ndiff;

              lastrho = rw->rho;
              lastw = w;
            }

          if (rw != NULL)
            potsynth_radial_free(rw);
          if (rp != NULL)
            potsynth_radial_free(rp);
        }

      ps_test(ndiff != 0, "rule: %s rho and ncheb unchanged by a change of the input in the last place "
              "(%zu of 12 tolerances differ)", name[s], ndiff);
      ps_test((nfloor > 0) != (s > 0), "rule: %s bound of the radial error above the tolerance at %zu of "
              "12 tolerances (the floor of the bound)", name[s], nfloor);

      free(wn);
      free(wp);
    }
}

/* warning handler of test_rule_status(): count the calls, keep the last code */
static int test_rule_ncall, test_rule_code;

static void
test_rule_handler(const char * reason, const char * file, int line, int potsynth_errno)
{
  (void) reason;
  (void) file;
  (void) line;

  ++test_rule_ncall;
  test_rule_code = potsynth_errno;
}

/*
test_rule_status()
  Status of the set-up of a small gravity model (g, L = 48, 0-300 km):

  0) eps = 1e-8: nothing is reported, tol_status = 0, eps_claim = eps
  1) eps = 1e-15: the bound of the radial error cannot go below the rounding of
     the stored basis, so the radial step is flagged
  2) eps = 1e-10 with rank_tol = 1e-6: the radial step meets its tolerance, and
     the check after set-up, which sees the radial error, is above eps

In 1) and 2) the set-up succeeds, POTSYNTH_ETOL is reported once, and the largest
error at 2000 points of the shell is within eps_claim
*/

static void
test_rule_status(void)
{
  const size_t L = 48, n = 2000;
  const double GM = 3.986004415e14, a = 6378136.3, rmin = a, rmax = a + 300.0e3;
  const double epss[3] = { 1.0e-8, 1.0e-15, 1.0e-10 }, rtol[3] = { 0.0, 0.0, 1.0e-6 };
  double * coef = calloc(potsynth_nlm(0, L, L), sizeof(double));
  double * r = malloc(n * sizeof(double)), * th = malloc(n * sizeof(double)), * ph = malloc(n * sizeof(double));
  double * out = malloc(3 * n * sizeof(double)), * ref = malloc(3 * n * sizeof(double));
  potsynth_parameters p = potsynth_default_parameters();
  potsynth_workspace * wd;
  potsynth_eval_workspace * ewd;
  size_t l, m, i;
  int k;

  for (l = 2; l <= L; ++l)
    {
      const double sd = sqrt(3.0) * 1.0e-5 / ((double) l * l);

      for (m = 0; m <= l; ++m)
        {
          coef[potsynth_idx((long) l, (long) m, 0L, (long) L)] = sd * (2.0 * test_urand() - 1.0);
          if (m > 0)
            coef[potsynth_idx((long) l, -(long) m, 0L, (long) L)] = sd * (2.0 * test_urand() - 1.0);
        }
    }
  coef[potsynth_idx(0L, 0L, 0L, (long) L)] = 1.0;

  for (i = 0; i < n; ++i)
    {
      r[i] = rmin + (rmax - rmin) * test_urand();
      th[i] = acos(2.0 * test_urand() - 1.0);
      ph[i] = 2.0 * M_PI * test_urand();
    }

  p.method = POTSYNTH_METHOD_DIRECT;
  wd = potsynth_grav_alloc(0, L, L, coef, GM, a, rmin, rmax, POTSYNTH_GRAV_G, &p);
  ewd = potsynth_eval_alloc(0, wd);
  potsynth_eval(n, r, th, ph, ref, ewd);

  for (k = 0; k < 3; ++k)
    {
      potsynth_workspace * w;
      potsynth_eval_workspace * ew;
      potsynth_info info;
      double er = 0.0, eh = 0.0, vr = 0.0, vh = 0.0, worst, claim;
      int expect;

      p = potsynth_default_parameters();
      p.method = POTSYNTH_METHOD_FAST;
      p.eps = epss[k];
      p.rank_tol = rtol[k];

      test_rule_ncall = 0;
      test_rule_code = 0;
      test_last_error();
      potsynth_set_warning_handler(test_rule_handler);
      w = potsynth_grav_alloc(0, L, L, coef, GM, a, rmin, rmax, POTSYNTH_GRAV_G, &p);
      potsynth_set_warning_handler_off();
      ps_test_int(test_last_error(), 0, "rule status: case %d the error handler is not called", k);

      ps_test(w == NULL, "rule status: case %d set-up succeeds", k);
      if (w == NULL)
        continue;

      potsynth_get_info(&info, w);
      ew = potsynth_eval_alloc(0, w);
      potsynth_eval(n, r, th, ph, out, ew);

      for (i = 0; i < n; ++i)
        {
          er = fmax(er, fabs(out[i] - ref[i]));
          eh = fmax(eh, hypot(out[n + i] - ref[n + i], out[2 * n + i] - ref[2 * n + i]));
          vr = fmax(vr, fabs(ref[i]));
          vh = fmax(vh, hypot(ref[n + i], ref[2 * n + i]));
        }
      worst = fmax(er / vr, eh / vh);

      claim = fmax(fmax(p.eps, 2.0 * info.err_radial), info.err_check);
      ps_test(info.eps_claim != claim, "rule status: case %d eps_claim %.3e is the largest of eps %.0e, "
              "2 err_radial %.3e and err_check %.3e", k, info.eps_claim, p.eps, 2.0 * info.err_radial,
              info.err_check);
      ps_test(!(worst <= info.eps_claim), "rule status: case %d error %.2e within eps_claim %.2e", k, worst,
              info.eps_claim);

      expect = ((info.err_radial > potsynth_radial_tol(&p)) ? POTSYNTH_TOL_RADIAL : 0) |
               ((info.err_check > p.eps) ? POTSYNTH_TOL_CHECK : 0);
      ps_test_int(info.tol_status, expect, "rule status: case %d tol_status", k);

      if (k == 0)
        {
          ps_test_int(info.tol_status, 0, "rule status: eps = %.0e is reached", p.eps);
          ps_test_int(test_rule_ncall, 0, "rule status: eps = %.0e nothing is reported", p.eps);
          ps_test(info.eps_claim != p.eps, "rule status: eps = %.0e eps_claim = eps", p.eps);
        }
      else
        {
          ps_test(!(info.tol_status & ((k == 1) ? POTSYNTH_TOL_RADIAL : POTSYNTH_TOL_CHECK)),
                  "rule status: case %d the %s is flagged (tol_status %d, err_radial %.2e, err_check %.2e)", k,
                  (k == 1) ? "radial step" : "check", info.tol_status, info.err_radial, info.err_check);
          if (k == 2)
            ps_test(info.tol_status & POTSYNTH_TOL_RADIAL, "rule status: case %d the radial step meets "
                    "rank_tol", k);
          ps_test_int(test_rule_ncall, 1, "rule status: case %d reported once", k);
          ps_test_int(test_rule_code, POTSYNTH_ETOL, "rule status: case %d reported as POTSYNTH_ETOL", k);
          ps_test(!(info.eps_claim > p.eps), "rule status: case %d eps_claim %.2e above eps %.0e", k,
                  info.eps_claim, p.eps);
        }

      potsynth_eval_free(ew);
      potsynth_free(w);
    }

  potsynth_eval_free(ewd);
  potsynth_free(wd);

  free(coef);
  free(r);
  free(th);
  free(ph);
  free(out);
  free(ref);
}

static void
test_rule(void)
{
  test_rule_choice();
  test_rule_status();
}
