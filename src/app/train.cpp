/* Two presets: "small" is the showcase model; "big" is a larger CPU stress
 * test. */
static void run_train(const char* size, int step_override,
                      const char* corpus_path) {
  load_data(corpus_path);
  Config c;
  int B, steps;
  if (!strcmp(size, "big")) {
    int C = 384;
    c = Config{VOCAB, C, 6, 2, 6, 256, (8 * C) / 3, 4};
    B = 16;
    steps = 5000;
  } else {
    int C = 128;
    c = Config{VOCAB, C, 4, 2, 4, 128, (8 * C) / 3, 4};
    B = 32;
    steps = 3000;
  }
  if (step_override > 0) steps = step_override;
  Model M;
  model_init(&M, c);
  printf(
      "[model:%s] C=%d query_heads=%d kv_heads=%d layers=%d ctx=%d swiglu=%d "
      "mtp=%d | %.2fM params\n",
      size, c.C, c.NH, c.NKV, c.NL, c.T, c.H, c.K, total_params(c) / 1e6);
  printf("[corpus] %s\n", corpus_path);
  int T = c.T, warm = 150;
  real lr0 = 6e-4f;
  int *inp =
          static_cast<int*>(malloc(static_cast<size_t>(B) * T * sizeof(int))),
      *tgt = static_cast<int*>(
          malloc(static_cast<size_t>(B) * T * c.K * sizeof(int)));
  Acts a;
  real* ab = acts_alloc(&a, c, B);
  clock_t t0 = clock();
  for (int step = 1; step <= steps; step++) {
    real lr = step < warm
                  ? lr0 * step / warm
                  : lr0 * 0.5f *
                        (1 + cosf(3.14159265f * (step - warm) /
                                  (steps - warm))); /* warmup + cosine */
    get_batch(inp, tgt, B, T, c.K);
    real loss = model_forward(&M, &a, inp, tgt, B);
    model_zero_grad(&M);
    model_backward(&M, &a, inp, tgt, B);
    adamw(&M, lr, 0.9f, 0.95f, 1e-8f, 0.1f, step);
    if (step % 50 == 0 || step == 1 || step == steps) {
      double sec = static_cast<double>(clock() - t0) / CLOCKS_PER_SEC;
      printf("step %4d | loss %.4f | lr %.1e | %.1fs\n", step, loss, lr, sec);
      fflush(stdout);
    }
    if (step % 500 == 0) {
      printf("--- sample ---\n");
      generate(&M, "\n", 200, 0.8f);
      printf("--------------\n");
    }
  }
  FILE* f = fopen("army.bin", "wb");
  fwrite(&c, sizeof(Config), 1, f);
  fwrite(&VOCAB, sizeof(int), 1, f);
  fwrite(&n_merges, sizeof(int), 1, f);
  fwrite(bpe_a, sizeof(int), n_merges, f);
  fwrite(bpe_b, sizeof(int), n_merges, f);
  fwrite(M.params, sizeof(real), M.nparams, f);
  fclose(f);
  printf("[saved] army.bin\n");
  free(ab);
  free(inp);
  free(tgt);
}
