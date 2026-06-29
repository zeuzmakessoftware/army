/* out[b,t,o] = sum_i inp[b,t,i] * w[o,i]   (no bias) */
static void matmul_forward(real* out, const real* inp, const real* w, int B,
                           int T, int C, int OC) {
#ifdef USE_ACCELERATE
  int BT = B * T;
  real one = 1.0f, zero = 0.0f;
#ifdef USE_DOUBLE
  cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, BT, OC, C, one, inp, C,
              w, C, zero, out, OC);
#else
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, BT, OC, C, one, inp, C,
              w, C, zero, out, OC);
#endif
#else
#pragma omp parallel for collapse(2)
  for (int b = 0; b < B; b++)
    for (int t = 0; t < T; t++) {
      const real* ip = inp + static_cast<size_t>(b * T + t) * C;
      real* op = out + static_cast<size_t>(b * T + t) * OC;
      for (int o = 0; o < OC; o++) {
        const real* wr = w + static_cast<size_t>(o) * C;
        real v = 0;
        for (int i = 0; i < C; i++) v += ip[i] * wr[i];
        op[o] = v;
      }
    }
#endif
}
/* Accumulates input and weight gradients (dinp and dw must be pre-zeroed by the
   caller when fresh; here dw is always accumulated). */
static void matmul_backward(real* dinp, real* dw, const real* dout,
                            const real* inp, const real* w, int B, int T, int C,
                            int OC) {
#ifdef USE_ACCELERATE
  int BT = B * T;
  real one = 1.0f;
#ifdef USE_DOUBLE
  cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, BT, C, OC, one, dout,
              OC, w, C, one, dinp, C);
  cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, OC, C, BT, one, dout, OC,
              inp, C, one, dw, C);
#else
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, BT, C, OC, one, dout,
              OC, w, C, one, dinp, C);
  cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, OC, C, BT, one, dout, OC,
              inp, C, one, dw, C);
#endif
#else
#pragma omp parallel for collapse(2)
  for (int b = 0; b < B; b++)
    for (int t = 0; t < T; t++) {
      const real* dop = dout + static_cast<size_t>(b * T + t) * OC;
      real* dip = dinp + static_cast<size_t>(b * T + t) * C;
      for (int o = 0; o < OC; o++) {
        const real* wr = w + static_cast<size_t>(o) * C;
        real d = dop[o];
        for (int i = 0; i < C; i++) dip[i] += wr[i] * d;
      }
    }
#pragma omp parallel for /* one output row per thread: no races on dw */
  for (int o = 0; o < OC; o++) {
    real* dwr = dw + static_cast<size_t>(o) * C;
    for (int b = 0; b < B; b++)
      for (int t = 0; t < T; t++) {
        const real* ip = inp + static_cast<size_t>(b * T + t) * C;
        real d = dout[static_cast<size_t>(b * T + t) * OC + o];
        for (int i = 0; i < C; i++) dwr[i] += d * ip[i];
      }
  }
#endif
}
