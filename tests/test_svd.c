/*
 * test_svd.c
 *
 * The triangular factor and the Jacobi method of the radial basis (potsynth_dd_qr() and
 * potsynth_dd_jacobi() of src/radial.c), in double-double, on their own: matrices with
 * known singular values, to 28 digits.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

/* y = (I - 2 v v^T / v^T v) x, vectors of length n */
static void
test_svd_reflect(const size_t n, const dd * v, const dd * x, dd * y)
{
  dd vv = dd_set(0.0), vx = dd_set(0.0), f;
  size_t i;

  for (i = 0; i < n; ++i)
    {
      vv = dd_add(vv, dd_mul(v[i], v[i]));
      vx = dd_add(vx, dd_mul(v[i], x[i]));
    }

  f = dd_div(dd_mul_d(vx, 2.0), vv);
  for (i = 0; i < n; ++i)
    y[i] = dd_sub(x[i], dd_mul(f, v[i]));
}

/*
test_svd()
  A = H1 D H2 with reflections H1, H2 and D = diag(d): its singular values are d.
(1) The triangular factor R of a tall matrix with the same columns has the Gram matrix
of the columns, R^T R = X^T X. (2) After the Jacobi method the vectors are orthogonal,
their lengths are d (the small ones to the rounding of the largest), the rotations are
orthogonal and reproduce the vectors from the input, and the sweeps did not run out
*/

static void
test_svd(void)
{
  const size_t sizes[3] = { 3, 12, 40 };
  size_t t;

  for (t = 0; t < 3; ++t)
    {
      const size_t P = sizes[t], N = 2 * P + 3;
      dd * v1 = malloc(P * sizeof(dd)), * v2 = malloc(P * sizeof(dd)), * d = malloc(P * sizeof(dd));
      dd * A = calloc(P * P, sizeof(dd)), * A0 = malloc(P * P * sizeof(dd)), * V = calloc(P * P, sizeof(dd));
      dd * X = calloc(N * P, sizeof(dd)), * X0 = malloc(N * P * sizeof(dd)), * R = calloc(P * P, sizeof(dd));
      dd * x = malloc(P * sizeof(dd)), * y = malloc(P * sizeof(dd));
      double * sv = malloc(P * sizeof(double));
      double eqr = 0.0, eorth = 0.0, esv = 0.0, evorth = 0.0, erec = 0.0;
      size_t i, j, k, sweeps;

      /* singular values over 24 orders of magnitude, as those of a radial basis */
      for (i = 0; i < P; ++i)
        {
          v1[i] = dd_set(1.0 + 0.37 * (double) i + 0.11 * (double) ((i * i) % 7));
          v2[i] = dd_set(2.0 - 0.21 * (double) i + 0.13 * (double) ((3 * i) % 5));
          d[i] = dd_set(pow(10.0, -24.0 * (double) i / (double) P) * (1.0 + 0.3 * (double) (i % 3)));
        }

      /* vector p of A: row p of H1 D H2 */
      for (i = 0; i < P; ++i)
        {
          for (j = 0; j < P; ++j)
            x[j] = dd_set((j == i) ? 1.0 : 0.0);
          test_svd_reflect(P, v1, x, y);     /* row i of H1 */
          for (j = 0; j < P; ++j)
            x[j] = dd_mul(y[j], d[j]);       /* times D */
          test_svd_reflect(P, v2, x, y);     /* times H2 (symmetric) */
          for (j = 0; j < P; ++j)
            A[i * P + j] = A0[i * P + j] = y[j];
        }

      /* (1) a tall matrix whose columns are the vectors of A, padded with small values */
      for (j = 0; j < P; ++j)
        {
          for (i = 0; i < N; ++i)
            X[j * N + i] = X0[j * N + i] = (i < P) ? A0[j * P + i] : dd_set(1.0e-3 * sin(1.0 + (double) (i * (j + 2))));
        }

      potsynth_dd_qr(N, P, X, R);

      for (j = 0; j < P; ++j)
        {
          for (k = 0; k <= j; ++k)
            {
              dd gx = dd_set(0.0), gr = dd_set(0.0), nj = dd_set(0.0), nk = dd_set(0.0);

              for (i = 0; i < N; ++i)
                {
                  gx = dd_add(gx, dd_mul(X0[j * N + i], X0[k * N + i]));
                  nj = dd_add(nj, dd_mul(X0[j * N + i], X0[j * N + i]));
                  nk = dd_add(nk, dd_mul(X0[k * N + i], X0[k * N + i]));
                }
              for (i = 0; i <= k; ++i)
                gr = dd_add(gr, dd_mul(R[j * P + i], R[k * P + i]));

              eqr = fmax(eqr, test_dd_diff(gx, gr) / sqrt(nj.h * nk.h));
            }
        }

      ps_test(!(eqr < 1.0e-28), "svd: QR, P = %zu: R^T R against X^T X, %.1e of the column norms", P, eqr);

      /* (2) the Jacobi method on the vectors of A */
      sweeps = potsynth_dd_jacobi(P, A, V);

      for (j = 0; j < P; ++j)
        {
          dd s2 = dd_set(0.0);

          for (i = 0; i < P; ++i)
            s2 = dd_add(s2, dd_mul(A[j * P + i], A[j * P + i]));
          sv[j] = dd_dbl(dd_sqrt(s2));
        }

      for (j = 0; j < P; ++j)
        {
          double best = HUGE_VAL;

          for (k = 0; k < P; ++k)
            {
              dd ar = dd_set(0.0), vr = dd_set(0.0);

              /* the length of vector j is one of the values d: to the rounding of a double,
                 and of double-double relative to the largest value (in units of both) */
              best = fmin(best, fabs(sv[j] - d[k].h) / (4.0e-16 * d[k].h + 1.0e-28 * d[0].h));

              for (i = 0; i < P; ++i)
                {
                  ar = dd_add(ar, dd_mul(A[j * P + i], A[k * P + i]));
                  vr = dd_add(vr, dd_mul(V[j * P + i], V[k * P + i]));
                }

              if (k != j)
                eorth = fmax(eorth, fabs(ar.h) / (sv[j] * sv[k]));
              evorth = fmax(evorth, fabs(vr.h - ((k == j) ? 1.0 : 0.0)));
            }

          esv = fmax(esv, best);

          /* vector j is row j of V times the input vectors */
          for (i = 0; i < P; ++i)
            {
              dd sum = dd_set(0.0);

              for (k = 0; k < P; ++k)
                sum = dd_add(sum, dd_mul(V[j * P + k], A0[k * P + i]));
              erec = fmax(erec, test_dd_diff(sum, A[j * P + i]) / d[0].h);
            }
        }

      ps_test(!(sweeps < POTSYNTH_DD_SWEEPS), "svd: Jacobi, P = %zu: %zu sweeps", P, sweeps);
      ps_test(!(eorth < 1.0e-28), "svd: Jacobi, P = %zu: vectors orthogonal to %.1e", P, eorth);
      ps_test(!(esv < 1.0), "svd: Jacobi, P = %zu: singular values, %.2f of the rounding allowed", P, esv);
      ps_test(!(evorth < 1.0e-28), "svd: Jacobi, P = %zu: rotations orthogonal to %.1e", P, evorth);
      ps_test(!(erec < 1.0e-28), "svd: Jacobi, P = %zu: rotations reproduce the vectors to %.1e", P, erec);

      free(v1); free(v2); free(d); free(A); free(A0); free(V); free(X); free(X0); free(R);
      free(x); free(y); free(sv);
    }
}
