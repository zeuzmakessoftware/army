static void run_gradcheck() {
  printf("=== gradient check (tiny config) ===\n");
  load_data("shakespeare.txt");
  Config c = {VOCAB, 16, 2, 1, 2, 8, 24, 2};
  Model M;
  model_init(&M, c);
  int B = 2, T = c.T;
  int *inp =
          static_cast<int*>(malloc(static_cast<size_t>(B) * T * sizeof(int))),
      *tgt = static_cast<int*>(
          malloc(static_cast<size_t>(B) * T * c.K * sizeof(int)));
  get_batch(inp, tgt, B, T, c.K);
  Acts a;
  real* ab = acts_alloc(&a, c, B);
  model_forward(&M, &a, inp, tgt, B);
  model_zero_grad(&M);
  model_backward(&M, &a, inp, tgt, B);
  const char* nm[NPT] = {"tok",   "rms1g", "qkvw",  "attprojw", "rms2g",
                         "gatew", "upw",   "downw", "rmsfg",    "headw"};
  size_t off[NPT + 1];
  off[0] = 0;
  for (int i = 0; i < NPT; i++) off[i + 1] = off[i] + psz[i];
  real eps = 1e-3f;
  double maxrel = 0;
  for (int ti = 0; ti < NPT; ti++) {
    size_t n = psz[ti];
    int ns = n < 30 ? static_cast<int>(n) : 30;
    double tmax = 0;
    for (int s = 0; s < ns; s++) {
      size_t i = off[ti] + (rng_u32() % n);
      real orig = M.params[i];
      M.params[i] = orig + eps;
      real lp = model_forward(&M, &a, inp, tgt, B);
      M.params[i] = orig - eps;
      real lm = model_forward(&M, &a, inp, tgt, B);
      M.params[i] = orig;
      real num = (lp - lm) / (2 * eps), ana = M.grads[i];
      real den = fmaxf(1e-4f, fabsf(num) + fabsf(ana));
      double rel = fabsf(num - ana) / den;
      if (rel > tmax) tmax = rel;
      if (rel > maxrel) maxrel = rel;
    }
    printf("  %-9s: max rel err %.2e\n", nm[ti], tmax);
  }
  printf("max relative error: %.2e\n", maxrel);
  printf(maxrel < 1e-2 ? ">>> backward OK (error < 1e-2)\n"
                       : ">>> FAIL: error too large\n");
  free(ab);
  free(inp);
  free(tgt);
}
