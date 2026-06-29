static inline real sigmoidf(real x) { return 1.0f / (1.0f + expf(-x)); }
static void encoder_forward(real* out, const int* ids, const real* tok, int B,
                            int T, int C) {
  for (int b = 0; b < B; b++)
    for (int t = 0; t < T; t++) {
      int id = ids[b * T + t];
      real* o = out + static_cast<size_t>(b * T + t) * C;
      const real* e = tok + static_cast<size_t>(id) * C;
      for (int i = 0; i < C; i++) o[i] = e[i];
    }
}
static void encoder_backward(real* dtok, const real* dout, const int* ids,
                             int B, int T, int C) {
  for (int b = 0; b < B; b++)
    for (int t = 0; t < T; t++) {
      int id = ids[b * T + t];
      const real* d = dout + static_cast<size_t>(b * T + t) * C;
      real* dt = dtok + static_cast<size_t>(id) * C;
      for (int i = 0; i < C; i++) dt[i] += d[i];
    }
}
static void softmax_crossentropy(real* probs, real* losses, const real* logits,
                                 const int* tg, int B, int T, int V, int K) {
  for (int bt = 0; bt < B * T; bt++) {
    real ltot = 0;
    for (int j = 0; j < K; j++) {
      const real* l =
          logits + static_cast<size_t>(bt) * K * V + static_cast<size_t>(j) * V;
      real* p =
          probs + static_cast<size_t>(bt) * K * V + static_cast<size_t>(j) * V;
      real maxv = -1e30f;
      for (int i = 0; i < V; i++)
        if (l[i] > maxv) maxv = l[i];
      real sum = 0;
      for (int i = 0; i < V; i++) {
        real e = expf(l[i] - maxv);
        p[i] = e;
        sum += e;
      }
      real inv = 1.0f / sum;
      for (int i = 0; i < V; i++) p[i] *= inv;
      int t = tg[bt * K + j];
      ltot += -logf(p[t] > 1e-12f ? p[t] : 1e-12f);
    }
    losses[bt] = ltot / K;
  }
}
