/* Causal multi-head attention with grouped-query attention: NH query heads
   share NKV key/value heads (grp = NH/NKV query heads per kv head). */
static void attention_forward(real* out, real* preatt, real* att,
                              const real* qkv, int B, int T, int C, int NH,
                              int NKV) {
  int hs = C / NH, kvd = NKV * hs, QKV = C + 2 * kvd, grp = NH / NKV;
  real scale = 1.0f / sqrtf(static_cast<real>(hs));
#pragma omp parallel for collapse(3)
  for (int b = 0; b < B; b++)
    for (int h = 0; h < NH; h++)
      for (int t = 0; t < T; t++) {
        int kh = h / grp;
        const real* q = qkv + static_cast<size_t>(b * T + t) * QKV + h * hs;
        real *pa = preatt + ((static_cast<size_t>(b) * NH + h) * T + t) * T,
             *a = att + ((static_cast<size_t>(b) * NH + h) * T + t) * T;
        real maxv = -1e30f;
        for (int t2 = 0; t2 <= t; t2++) {
          const real* k =
              qkv + static_cast<size_t>(b * T + t2) * QKV + C + kh * hs;
          real v = 0;
          for (int i = 0; i < hs; i++) v += q[i] * k[i];
          v *= scale;
          pa[t2] = v;
          if (v > maxv) maxv = v;
        }
        real sum = 0;
        for (int t2 = 0; t2 <= t; t2++) {
          real e = expf(pa[t2] - maxv);
          a[t2] = e;
          sum += e;
        }
        real inv = sum > 0 ? 1.0f / sum : 0.0f;
        for (int t2 = 0; t2 <= t; t2++) a[t2] *= inv;
        for (int t2 = t + 1; t2 < T; t2++) {
          a[t2] = 0;
          pa[t2] = 0;
        }
        real* o = out + static_cast<size_t>(b * T + t) * C + h * hs;
        for (int i = 0; i < hs; i++) o[i] = 0;
        for (int t2 = 0; t2 <= t; t2++) {
          const real* v =
              qkv + static_cast<size_t>(b * T + t2) * QKV + C + kvd + kh * hs;
          real aw = a[t2];
          for (int i = 0; i < hs; i++) o[i] += aw * v[i];
        }
      }
}
static void attention_backward(real* dqkv, real* dpreatt, real* datt,
                               const real* dout, const real* qkv,
                               const real* att, int B, int T, int C, int NH,
                               int NKV) {
  int hs = C / NH, kvd = NKV * hs, QKV = C + 2 * kvd, grp = NH / NKV;
  real scale = 1.0f / sqrtf(static_cast<real>(hs));
#pragma omp parallel for
  for (int b = 0; b < B; b++)
    for (int h = 0; h < NH; h++)
      for (int t = 0; t < T; t++) {
        int kh = h / grp;
        const real* a = att + ((static_cast<size_t>(b) * NH + h) * T + t) * T;
        real *da = datt + ((static_cast<size_t>(b) * NH + h) * T + t) * T,
             *dpa = dpreatt + ((static_cast<size_t>(b) * NH + h) * T + t) * T;
        const real* dop = dout + static_cast<size_t>(b * T + t) * C + h * hs;
        for (int t2 = 0; t2 <= t; t2++) {
          const real* v =
              qkv + static_cast<size_t>(b * T + t2) * QKV + C + kvd + kh * hs;
          real* dv =
              dqkv + static_cast<size_t>(b * T + t2) * QKV + C + kvd + kh * hs;
          real dat = 0;
          for (int i = 0; i < hs; i++) {
            dat += dop[i] * v[i];
            dv[i] += a[t2] * dop[i];
          }
          da[t2] = dat;
        }
        for (int t2 = 0; t2 <= t; t2++) {
          real d = 0; /* softmax Jacobian */
          for (int t3 = 0; t3 <= t; t3++) {
            real ind = (t2 == t3) ? 1.0f : 0.0f;
            d += a[t3] * (ind - a[t2]) * da[t3];
          }
          dpa[t2] = d;
        }
        const real* q = qkv + static_cast<size_t>(b * T + t) * QKV + h * hs;
        real* dq = dqkv + static_cast<size_t>(b * T + t) * QKV + h * hs;
        for (int t2 = 0; t2 <= t; t2++) {
          const real* k =
              qkv + static_cast<size_t>(b * T + t2) * QKV + C + kh * hs;
          real* dk = dqkv + static_cast<size_t>(b * T + t2) * QKV + C + kh * hs;
          real dp = dpa[t2] * scale;
          for (int i = 0; i < hs; i++) {
            dq[i] += dp * k[i];
            dk[i] += dp * q[i];
          }
        }
      }
}
