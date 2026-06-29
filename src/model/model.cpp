/* ----------------------------------------------------------------- Model ---
 */
struct Model {
  Config cfg;
  size_t nparams;
  real *params, *grads, *m, *v;
  Params w, g;
  real mean_loss;
};
static void model_init(Model* M, Config c) {
  M->cfg = c;
  M->nparams = total_params(c);
  M->params = static_cast<real*>(calloc(M->nparams, sizeof(real)));
  M->grads = static_cast<real*>(calloc(M->nparams, sizeof(real)));
  M->m = static_cast<real*>(calloc(M->nparams, sizeof(real)));
  M->v = static_cast<real*>(calloc(M->nparams, sizeof(real)));
  set_pp(&M->w, M->params, c);
  set_pp(&M->g, M->grads, c);
  int C = c.C, V = c.V, NL = c.NL, H = c.H, QKV = qkv_dim(c);
  real rs = 0.02f / sqrtf(2.0f * NL); /* scaled init for residual projections */
  for (size_t i = 0; i < static_cast<size_t>(V) * C; i++)
    M->w.tok[i] = 0.02f * rng_normal();
  for (size_t i = 0; i < static_cast<size_t>(NL) * QKV * C; i++)
    M->w.qkvw[i] = 0.02f * rng_normal();
  for (size_t i = 0; i < static_cast<size_t>(NL) * C * C; i++)
    M->w.attprojw[i] = rs * rng_normal();
  for (size_t i = 0; i < static_cast<size_t>(NL) * H * C; i++) {
    M->w.gatew[i] = 0.02f * rng_normal();
    M->w.upw[i] = 0.02f * rng_normal();
  }
  for (size_t i = 0; i < static_cast<size_t>(NL) * C * H; i++)
    M->w.downw[i] = rs * rng_normal();
  for (size_t i = 0; i < static_cast<size_t>(V) * C; i++)
    M->w.headw[i] = 0.02f * rng_normal();
  for (int i = 0; i < NL * C; i++) {
    M->w.rms1g[i] = 1.0f;
    M->w.rms2g[i] = 1.0f;
  }
  for (int i = 0; i < C; i++) M->w.rmsfg[i] = 1.0f;
}
static real model_forward(Model* M, Acts* a, const int* inp, const int* tgt,
                          int B) {
  Config c = M->cfg;
  int C = c.C, T = c.T, NL = c.NL, NH = c.NH, NKV = c.NKV, V = c.V, H = c.H,
      K = c.K;
  Params w = M->w;
  int hs = C / NH, QKV = qkv_dim(c);
  size_t BT = static_cast<size_t>(B) * T, BTC = BT * C,
         ATT = static_cast<size_t>(B) * NH * T * T, BTH = BT * H;
  encoder_forward(a->encoded, inp, w.tok, B, T, C);
  real* res = a->encoded;
  for (int l = 0; l < NL; l++) {
    real *rms1 = a->rms1 + static_cast<size_t>(l) * BTC,
         *rms1rs = a->rms1_rs + static_cast<size_t>(l) * BT;
    real *qkv = a->qkv + static_cast<size_t>(l) * BT * QKV,
         *atty = a->atty + static_cast<size_t>(l) * BTC;
    real *pre = a->preatt + static_cast<size_t>(l) * ATT,
         *att = a->att + static_cast<size_t>(l) * ATT;
    real *aproj = a->attproj + static_cast<size_t>(l) * BTC,
         *res2 = a->res2 + static_cast<size_t>(l) * BTC;
    real *rms2 = a->rms2 + static_cast<size_t>(l) * BTC,
         *rms2rs = a->rms2_rs + static_cast<size_t>(l) * BT;
    real *gate = a->gate + static_cast<size_t>(l) * BTH,
         *up = a->up + static_cast<size_t>(l) * BTH,
         *hsil = a->hsil + static_cast<size_t>(l) * BTH;
    real *mlpo = a->mlpout + static_cast<size_t>(l) * BTC,
         *res3 = a->res3 + static_cast<size_t>(l) * BTC;
    rmsnorm_forward(rms1, rms1rs, res, w.rms1g + l * C, B, T, C);
    matmul_forward(qkv, rms1, w.qkvw + static_cast<size_t>(l) * QKV * C, B, T,
                   C, QKV);
    rope_apply(qkv, 0, QKV, NH, hs, B, T, 0);
    rope_apply(qkv, C, QKV, NKV, hs, B, T, 0); /* RoPE on q and k */
    attention_forward(atty, pre, att, qkv, B, T, C, NH, NKV);
    matmul_forward(aproj, atty, w.attprojw + static_cast<size_t>(l) * C * C, B,
                   T, C, C);
    for (size_t i = 0; i < BTC; i++)
      res2[i] = res[i] + aproj[i]; /* residual = forward-Euler step */
    rmsnorm_forward(rms2, rms2rs, res2, w.rms2g + l * C, B, T, C);
    matmul_forward(gate, rms2, w.gatew + static_cast<size_t>(l) * H * C, B, T,
                   C, H);
    matmul_forward(up, rms2, w.upw + static_cast<size_t>(l) * H * C, B, T, C,
                   H);
    for (size_t i = 0; i < BTH; i++)
      hsil[i] =
          (gate[i] * sigmoidf(gate[i])) * up[i]; /* SwiGLU: silu(gate)*up */
    matmul_forward(mlpo, hsil, w.downw + static_cast<size_t>(l) * C * H, B, T,
                   H, C);
    for (size_t i = 0; i < BTC; i++)
      res3[i] = res2[i] + mlpo[i]; /* residual = forward-Euler step */
    res = res3;
  }
  rmsnorm_forward(a->rmsf, a->rmsf_rs, res, w.rmsfg, B, T, C);
  matmul_forward(a->logits, a->rmsf, w.headw, B, T, C,
                 K * V); /* K stacked MTP heads */
  if (tgt) {
    softmax_crossentropy(a->probs, a->losses, a->logits, tgt, B, T, V, K);
    real s = 0;
    for (size_t i = 0; i < BT; i++) s += a->losses[i];
    M->mean_loss = s / BT;
    return M->mean_loss;
  }
  return -1.0f;
}
static void model_zero_grad(Model* M) {
  memset(M->grads, 0, M->nparams * sizeof(real));
}
static void model_backward(Model* M, Acts* a, const int* inp, const int* tgt,
                           int B) {
  Config c = M->cfg;
  int C = c.C, T = c.T, NL = c.NL, NH = c.NH, NKV = c.NKV, V = c.V, H = c.H,
      K = c.K;
  Params w = M->w, g = M->g;
  int hs = C / NH, QKV = qkv_dim(c);
  size_t BT = static_cast<size_t>(B) * T, BTC = BT * C,
         ATT = static_cast<size_t>(B) * NH * T * T, BTH = BT * H;
  /* Scratch buffers for activation gradients, grown on demand and reused. */
  static real *dres = nullptr, *drms = nullptr, *dqkv = nullptr,
              *datty = nullptr, *dpre = nullptr, *datt = nullptr, *dG = nullptr,
              *dU = nullptr, *dHs = nullptr, *dlog = nullptr;
  static size_t cap = 0;
  if (cap < BTH) {
    free(dres);
    free(drms);
    free(dqkv);
    free(datty);
    free(dpre);
    free(datt);
    free(dG);
    free(dU);
    free(dHs);
    free(dlog);
    dres = static_cast<real*>(malloc(BTC * sizeof(real)));
    drms = static_cast<real*>(malloc(BTC * sizeof(real)));
    dqkv = static_cast<real*>(
        malloc(static_cast<size_t>(BT) * QKV * sizeof(real)));
    datty = static_cast<real*>(malloc(BTC * sizeof(real)));
    dpre = static_cast<real*>(malloc(ATT * sizeof(real)));
    datt = static_cast<real*>(malloc(ATT * sizeof(real)));
    dG = static_cast<real*>(malloc(BTH * sizeof(real)));
    dU = static_cast<real*>(malloc(BTH * sizeof(real)));
    dHs = static_cast<real*>(malloc(BTH * sizeof(real)));
    dlog = static_cast<real*>(
        malloc(static_cast<size_t>(BT) * K * V * sizeof(real)));
    cap = BTH;
  }
  /* Gradient of the mean cross-entropy w.r.t. logits, for every MTP head. */
  real sc = 1.0f / (static_cast<real>(BT) * K);
  for (size_t bt = 0; bt < BT; bt++)
    for (int j = 0; j < K; j++) {
      real* dl = dlog + bt * K * V + static_cast<size_t>(j) * V;
      const real* p = a->probs + bt * K * V + static_cast<size_t>(j) * V;
      int t = tgt[bt * K + j];
      for (int i = 0; i < V; i++) dl[i] = (p[i] - (i == t ? 1.0f : 0.0f)) * sc;
    }
  memset(drms, 0, BTC * sizeof(real));
  matmul_backward(drms, g.headw, dlog, a->rmsf, w.headw, B, T, C, K * V);
  memset(dres, 0, BTC * sizeof(real));
  real* lastres =
      (NL > 0) ? a->res3 + static_cast<size_t>(NL - 1) * BTC : a->encoded;
  rmsnorm_backward(dres, g.rmsfg, drms, lastres, w.rmsfg, a->rmsf_rs, B, T, C);
  for (int l = NL - 1; l >= 0; l--) {
    real* res_in =
        (l == 0) ? a->encoded : a->res3 + static_cast<size_t>(l - 1) * BTC;
    real *rms1 = a->rms1 + static_cast<size_t>(l) * BTC,
         *rms1rs = a->rms1_rs + static_cast<size_t>(l) * BT;
    real *qkv = a->qkv + static_cast<size_t>(l) * BT * QKV,
         *atty = a->atty + static_cast<size_t>(l) * BTC,
         *att = a->att + static_cast<size_t>(l) * ATT;
    real *res2 = a->res2 + static_cast<size_t>(l) * BTC,
         *rms2 = a->rms2 + static_cast<size_t>(l) * BTC,
         *rms2rs = a->rms2_rs + static_cast<size_t>(l) * BT;
    real *gate = a->gate + static_cast<size_t>(l) * BTH,
         *up = a->up + static_cast<size_t>(l) * BTH,
         *hsil = a->hsil + static_cast<size_t>(l) * BTH;
    /* feed-forward (SwiGLU) backward; res3 = res2 + mlpout, so dres currently
     * holds d(res3) */
    memset(dHs, 0, BTH * sizeof(real));
    matmul_backward(dHs, g.downw + static_cast<size_t>(l) * C * H, dres, hsil,
                    w.downw + static_cast<size_t>(l) * C * H, B, T, H, C);
    for (size_t i = 0; i < BTH; i++) {
      real ge = gate[i], ue = up[i], sig = sigmoidf(ge), sg = ge * sig;
      real dsg = sig * (1.0f + ge * (1.0f - sig));
      dU[i] = dHs[i] * sg;
      dG[i] = dHs[i] * ue * dsg;
    } /* silu derivative */
    memset(drms, 0, BTC * sizeof(real));
    matmul_backward(drms, g.gatew + static_cast<size_t>(l) * H * C, dG, rms2,
                    w.gatew + static_cast<size_t>(l) * H * C, B, T, C, H);
    matmul_backward(drms, g.upw + static_cast<size_t>(l) * H * C, dU, rms2,
                    w.upw + static_cast<size_t>(l) * H * C, B, T, C, H);
    rmsnorm_backward(dres, g.rms2g + l * C, drms, res2, w.rms2g + l * C, rms2rs,
                     B, T, C); /* dres now holds d(res2) */
    /* attention backward; res2 = res_in + attproj */
    memset(datty, 0, BTC * sizeof(real));
    matmul_backward(datty, g.attprojw + static_cast<size_t>(l) * C * C, dres,
                    atty, w.attprojw + static_cast<size_t>(l) * C * C, B, T, C,
                    C);
    memset(dqkv, 0, static_cast<size_t>(BT) * QKV * sizeof(real));
    memset(dpre, 0, ATT * sizeof(real));
    memset(datt, 0, ATT * sizeof(real));
    attention_backward(dqkv, dpre, datt, datty, qkv, att, B, T, C, NH, NKV);
    rope_apply(dqkv, 0, QKV, NH, hs, B, T, 1);
    rope_apply(dqkv, C, QKV, NKV, hs, B, T, 1); /* RoPE backward */
    memset(drms, 0, BTC * sizeof(real));
    matmul_backward(drms, g.qkvw + static_cast<size_t>(l) * QKV * C, dqkv, rms1,
                    w.qkvw + static_cast<size_t>(l) * QKV * C, B, T, C, QKV);
    rmsnorm_backward(dres, g.rms1g + l * C, drms, res_in, w.rms1g + l * C,
                     rms1rs, B, T, C); /* dres now holds d(res_in) */
  }
  encoder_backward(g.tok, dres, inp, B, T, C);
}
static void adamw(Model* M, real lr, real b1, real b2, real eps, real wd,
                  int t) {
  real c1 = 1.0f - powf(b1, t), c2 = 1.0f - powf(b2, t); /* bias correction */
#pragma omp parallel for
  for (size_t i = 0; i < M->nparams; i++) {
    real gr = M->grads[i];
    M->m[i] = b1 * M->m[i] + (1 - b1) * gr;
    M->v[i] = b2 * M->v[i] + (1 - b2) * gr * gr;
    real mh = M->m[i] / c1, vh = M->v[i] / c2;
    M->params[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * M->params[i]);
  }
}
