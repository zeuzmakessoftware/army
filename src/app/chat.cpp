static void run_chat() {
  FILE* f = fopen("army.bin", "rb");
  if (!f) {
    fprintf(stderr, "train first: ./army train\n");
    exit(1);
  }
  Config c;
  if (fread(&c, sizeof(Config), 1, f) != 1) {
    exit(1);
  }
  if (fread(&VOCAB, sizeof(int), 1, f) != 1) {
    exit(1);
  }
  if (fread(&n_merges, sizeof(int), 1, f) != 1) {
    exit(1);
  }
  if (fread(bpe_a, sizeof(int), n_merges, f) != static_cast<size_t>(n_merges)) {
    exit(1);
  }
  if (fread(bpe_b, sizeof(int), n_merges, f) != static_cast<size_t>(n_merges)) {
    exit(1);
  }
  bpe_build_decode();
  Model M;
  model_init(&M, c);
  if (fread(M.params, sizeof(real), M.nparams, f) != M.nparams) {
    exit(1);
  }
  fclose(f);
  printf("army ready. Enter a prompt (empty line to quit).\n");
  char line[1024];
  while (1) {
    printf("\n> ");
    if (!fgets(line, sizeof(line), stdin)) break;
    size_t L = strlen(line);
    if (L && line[L - 1] == '\n') line[L - 1] = 0;
    if (line[0] == 0) break;
    generate(&M, line, 300, 0.8f);
  }
}
