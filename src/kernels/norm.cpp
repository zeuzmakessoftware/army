/* RMSNorm: out = x / rms(x) * gain, with rms(x) = sqrt(mean(x^2) + eps). */
static void rmsnorm_forward(real* out, real* rstd, const real* inp,
                            const real* g, int B, int T, int C) {
  for (int bt = 0; bt < B * T; bt++) {
    const real* x = inp + static_cast<size_t>(bt) * C;
    real* o = out + static_cast<size_t>(bt) * C;
    real s = 0;
    for (int i = 0; i < C; i++) s += x[i] * x[i];
    real rs = 1.0f / sqrtf(s / C + 1e-5f);
    for (int i = 0; i < C; i++) o[i] = x[i] * rs * g[i];
    rstd[bt] = rs;
  }
}
static void rmsnorm_backward(real* dinp, real* dg, const real* dout,
                             const real* inp, const real* g, const real* rstd,
                             int B, int T, int C) {
  for (int bt = 0; bt < B * T; bt++) {
    const real *x = inp + static_cast<size_t>(bt) * C,
               *dop = dout + static_cast<size_t>(bt) * C;
    real* dip = dinp + static_cast<size_t>(bt) * C;
    real rs = rstd[bt];
    real q = 0;
    for (int i = 0; i < C; i++) q += dop[i] * g[i] * x[i];
    q *= rs * rs * rs / C;
    for (int i = 0; i < C; i++) {
      dg[i] += dop[i] * x[i] * rs;
      dip[i] += g[i] * dop[i] * rs - x[i] * q;
    }
  }
}
