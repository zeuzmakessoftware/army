/* ------------------------------------------------------------ Activations ---
 */
/* Forward activations are kept for every layer so the backward pass can reuse
   them. Like the parameters, they are packed into one allocation. */
struct Acts {
  real* encoded;        /* [B,T,C]                                  */
  real *rms1, *rms1_rs; /* [NL][B,T,C], [NL][B,T] (1/rms)           */
  real* qkv;            /* [NL][B,T,QKV] (RoPE applied in place)     */
  real *atty, *preatt, *att, *attproj, *res2;
  real *rms2, *rms2_rs;
  real *gate, *up, *hsil; /* [NL][B,T,H] SwiGLU intermediates          */
  real *mlpout, *res3;
  real *rmsf, *rmsf_rs;          /* [B,T,C],[B,T]                            */
  real *logits, *probs, *losses; /* [B,T,K*V], [B,T,K*V], [B,T]              */
};
static real* acts_alloc(Acts* a, Config c, int B) {
  int C = c.C, T = c.T, NL = c.NL, NH = c.NH, V = c.V, H = c.H, K = c.K,
      QKV = qkv_dim(c);
  size_t BT = static_cast<size_t>(B) * T, BTC = BT * C,
         ATT = static_cast<size_t>(B) * NH * T * T, BTH = BT * H;
  size_t need =
      BTC + static_cast<size_t>(NL) * BTC + static_cast<size_t>(NL) * BT +
      static_cast<size_t>(NL) * BT * QKV + static_cast<size_t>(NL) * BTC +
      static_cast<size_t>(NL) * ATT + static_cast<size_t>(NL) * ATT +
      static_cast<size_t>(NL) * BTC + static_cast<size_t>(NL) * BTC +
      static_cast<size_t>(NL) * BTC + static_cast<size_t>(NL) * BT +
      static_cast<size_t>(NL) * BTH + static_cast<size_t>(NL) * BTH +
      static_cast<size_t>(NL) * BTH + static_cast<size_t>(NL) * BTC +
      static_cast<size_t>(NL) * BTC + BTC + BT + BT * K * V + BT * K * V + BT;
  real* base = static_cast<real*>(malloc(need * sizeof(real)));
  if (!base) {
    fprintf(stderr, "out of memory\n");
    exit(1);
  }
  real* p = base;
  a->encoded = p;
  p += BTC;
  a->rms1 = p;
  p += static_cast<size_t>(NL) * BTC;
  a->rms1_rs = p;
  p += static_cast<size_t>(NL) * BT;
  a->qkv = p;
  p += static_cast<size_t>(NL) * BT * QKV;
  a->atty = p;
  p += static_cast<size_t>(NL) * BTC;
  a->preatt = p;
  p += static_cast<size_t>(NL) * ATT;
  a->att = p;
  p += static_cast<size_t>(NL) * ATT;
  a->attproj = p;
  p += static_cast<size_t>(NL) * BTC;
  a->res2 = p;
  p += static_cast<size_t>(NL) * BTC;
  a->rms2 = p;
  p += static_cast<size_t>(NL) * BTC;
  a->rms2_rs = p;
  p += static_cast<size_t>(NL) * BT;
  a->gate = p;
  p += static_cast<size_t>(NL) * BTH;
  a->up = p;
  p += static_cast<size_t>(NL) * BTH;
  a->hsil = p;
  p += static_cast<size_t>(NL) * BTH;
  a->mlpout = p;
  p += static_cast<size_t>(NL) * BTC;
  a->res3 = p;
  p += static_cast<size_t>(NL) * BTC;
  a->rmsf = p;
  p += BTC;
  a->rmsf_rs = p;
  p += BT;
  a->logits = p;
  p += BT * K * V;
  a->probs = p;
  p += BT * K * V;
  a->losses = p;
  p += BT;
  return base;
}
