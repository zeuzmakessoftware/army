/* ---------------------------------------------------------------- Config ---
 */
/* V=vocab, C=model dim, NH=query heads, NKV=key/value heads (GQA),
   NL=layers, T=context length, H=SwiGLU hidden dim, K=MTP heads. */
struct Config {
  int V, C, NH, NKV, NL, T, H, K;
};
/* Width of the concatenated qkv projection under GQA:
   q (C) + k (NKV*head_size) + v (NKV*head_size). */
static inline int qkv_dim(Config c) {
  int hs = c.C / c.NH;
  return c.C + 2 * c.NKV * hs;
}

/* ------------------------------------------------------------- Parameters ---
 */
/* All parameters live in one flat array; this struct holds typed views into it,
   which makes the optimizer step and the gradient check trivial to write. */
#define NPT 10
struct Params {
  real* tok;      /* [V][C]      token embedding                          */
  real* rms1g;    /* [NL][C]     RMSNorm gain, attention sub-layer        */
  real* qkvw;     /* [NL][QKV][C] fused q,k,v projection (QKV = qkv_dim)  */
  real* attprojw; /* [NL][C][C]  attention output projection              */
  real* rms2g;    /* [NL][C]     RMSNorm gain, feed-forward sub-layer     */
  real* gatew;    /* [NL][H][C]  SwiGLU gate projection                   */
  real* upw;      /* [NL][H][C]  SwiGLU up projection                     */
  real* downw;    /* [NL][C][H]  SwiGLU down projection                   */
  real* rmsfg;    /* [C]         final RMSNorm gain                       */
  real* headw;    /* [K*V][C]    K stacked output heads (MTP)             */
};
static size_t psz[NPT];
static void fill_psz(Config c) {
  int C = c.C, V = c.V, NL = c.NL, H = c.H, K = c.K, QKV = qkv_dim(c);
  size_t* s = psz;
  s[0] = static_cast<size_t>(V) * C;
  s[1] = static_cast<size_t>(NL) * C;
  s[2] = static_cast<size_t>(NL) * QKV * C;
  s[3] = static_cast<size_t>(NL) * C * C;
  s[4] = static_cast<size_t>(NL) * C;
  s[5] = static_cast<size_t>(NL) * H * C;
  s[6] = static_cast<size_t>(NL) * H * C;
  s[7] = static_cast<size_t>(NL) * C * H;
  s[8] = static_cast<size_t>(C);
  s[9] = static_cast<size_t>(K) * V * C;
}
static void set_pp(Params* p, real* b, Config c) {
  fill_psz(c);
  real* x = b;
  p->tok = x;
  x += psz[0];
  p->rms1g = x;
  x += psz[1];
  p->qkvw = x;
  x += psz[2];
  p->attprojw = x;
  x += psz[3];
  p->rms2g = x;
  x += psz[4];
  p->gatew = x;
  x += psz[5];
  p->upw = x;
  x += psz[6];
  p->downw = x;
  x += psz[7];
  p->rmsfg = x;
  x += psz[8];
  p->headw = x;
  x += psz[9];
}
static size_t total_params(Config c) {
  fill_psz(c);
  size_t n = 0;
  for (int i = 0; i < NPT; i++) n += psz[i];
  return n;
}
