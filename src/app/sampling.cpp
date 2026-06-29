static int sample_logits(const real* logits, int V, real temp) {
  static real* pr = nullptr;
  static int cap = 0;
  if (cap < V) {
    free(pr);
    pr = static_cast<real*>(malloc(static_cast<size_t>(V) * sizeof(real)));
    cap = V;
  }
  real maxv = -1e30f;
  for (int i = 0; i < V; i++)
    if (logits[i] > maxv) maxv = logits[i];
  real sum = 0;
  for (int i = 0; i < V; i++) {
    real e = expf((logits[i] - maxv) / temp);
    pr[i] = e;
    sum += e;
  }
  real r = rng_uniform() * sum, acc = 0;
  for (int i = 0; i < V; i++) {
    acc += pr[i];
    if (acc >= r) return i;
  }
  return V - 1;
}
static void generate(Model* M, const char* prompt, int n, real temp) {
  Config c = M->cfg;
  int T = c.T, V = c.V, K = c.K;
  int* ctx = static_cast<int*>(malloc(static_cast<size_t>(T) * sizeof(int)));
  for (int i = 0; i < T; i++) ctx[i] = 0;
  int len = 0;
  fputs(prompt, stdout);
  int penc[4096];
  int np = bpe_encode(prompt, penc); /* prompt -> token ids */
  for (int i = 0; i < np; i++) {
    if (len < T) {
      ctx[len++] = penc[i];
    } else {
      memmove(ctx, ctx + 1, (T - 1) * sizeof(int));
      ctx[T - 1] = penc[i];
    }
  }
  if (len == 0) {
    int id = data_ids[rng_u32() % data_n];
    ctx[len++] = id;
    for (int q = 0; q < tok_len[id]; q++) putchar(tok_bytes[id][q]);
  }
  Acts a;
  real* ab = acts_alloc(&a, c, 1);
  for (int s = 0; s < n; s++) {
    int curT = len < T ? len : T;
    int* inp = static_cast<int*>(malloc(static_cast<size_t>(T) * sizeof(int)));
    for (int i = 0; i < T; i++)
      inp[i] = (i < T - curT) ? 0 : ctx[i - (T - curT)];
    model_forward(M, &a, inp, nullptr, 1);
    free(inp);
    int id = sample_logits(a.logits + static_cast<size_t>(T - 1) * K * V, V,
                           temp); /* head 0 = next token */
    for (int q = 0; q < tok_len[id]; q++) putchar(tok_bytes[id][q]);
    fflush(stdout); /* decode token -> bytes */
    if (len < T) {
      ctx[len++] = id;
    } else {
      memmove(ctx, ctx + 1, (T - 1) * sizeof(int));
      ctx[T - 1] = id;
    }
  }
  putchar('\n');
  free(ab);
  free(ctx);
}
