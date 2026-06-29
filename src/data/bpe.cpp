/* Byte-level BPE tokenizer. Base vocabulary is the 256 byte values; training
   repeatedly merges the most frequent adjacent token pair into a new token. */
#define VOCAB_MAX 1024
#define BPE_MERGES 256
static int* data_ids = nullptr;
static size_t data_n = 0;
static int VOCAB = 0;
static int bpe_a[VOCAB_MAX], bpe_b[VOCAB_MAX],
    n_merges = 0; /* merge m: (bpe_a[m],bpe_b[m]) -> 256+m */
static unsigned char* tok_bytes[VOCAB_MAX];
static int tok_len[VOCAB_MAX];

static void bpe_build_decode() {
  for (int i = 0; i < 256; i++) {
    tok_bytes[i] = static_cast<unsigned char*>(malloc(1));
    tok_bytes[i][0] = static_cast<unsigned char>(i);
    tok_len[i] = 1;
  }
  for (int m = 0; m < n_merges; m++) {
    int id = 256 + m, a = bpe_a[m], b = bpe_b[m];
    tok_len[id] = tok_len[a] + tok_len[b];
    tok_bytes[id] =
        static_cast<unsigned char*>(malloc(static_cast<size_t>(tok_len[id])));
    memcpy(tok_bytes[id], tok_bytes[a], tok_len[a]);
    memcpy(tok_bytes[id] + tok_len[a], tok_bytes[b], tok_len[b]);
  }
}
static size_t bpe_apply(int* seq, size_t n) {
  for (int m = 0; m < n_merges; m++) {
    int a = bpe_a[m], b = bpe_b[m], id = 256 + m;
    size_t j = 0;
    for (size_t i = 0; i < n;) {
      if (i + 1 < n && seq[i] == a && seq[i + 1] == b) {
        seq[j++] = id;
        i += 2;
      } else {
        seq[j++] = seq[i++];
      }
    }
    n = j;
  }
  return n;
}
static int bpe_encode(const char* text, int* out) {
  size_t n = strlen(text);
  for (size_t i = 0; i < n; i++) out[i] = static_cast<unsigned char>(text[i]);
  return static_cast<int>(bpe_apply(out, n));
}

static void load_data(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path);
    exit(1);
  }
  fseek(f, 0, SEEK_END);
  size_t n = static_cast<size_t>(ftell(f));
  fseek(f, 0, SEEK_SET);
  unsigned char* buf =
      static_cast<unsigned char*>(malloc(static_cast<size_t>(n)));
  if (fread(buf, 1, n, f) != static_cast<size_t>(n)) {
    fprintf(stderr, "read error\n");
    exit(1);
  }
  fclose(f);
  int* seq = static_cast<int*>(malloc(static_cast<size_t>(n) * sizeof(int)));
  for (size_t i = 0; i < n; i++) seq[i] = buf[i];
  size_t len = n;
  int* cnt =
      static_cast<int*>(malloc(static_cast<size_t>(VOCAB_MAX) * VOCAB_MAX *
                               sizeof(int))); /* adjacent-pair counts */
  n_merges = 0;
  while (n_merges < BPE_MERGES) {
    int V = 256 + n_merges;
    memset(cnt, 0, static_cast<size_t>(V) * VOCAB_MAX * sizeof(int));
    for (size_t i = 0; i + 1 < len; i++) cnt[seq[i] * VOCAB_MAX + seq[i + 1]]++;
    int ba = 0, bb = 0;
    int best = 1;
    for (int a = 0; a < V; a++)
      for (int b = 0; b < V; b++) {
        int cc = cnt[a * VOCAB_MAX + b];
        if (cc > best) {
          best = cc;
          ba = a;
          bb = b;
        }
      }
    if (best <= 1) break;
    int id = 256 + n_merges;
    bpe_a[n_merges] = ba;
    bpe_b[n_merges] = bb;
    n_merges++;
    size_t j = 0;
    for (size_t i = 0; i < len;) {
      if (i + 1 < len && seq[i] == ba && seq[i + 1] == bb) {
        seq[j++] = id;
        i += 2;
      } else {
        seq[j++] = seq[i++];
      }
    }
    len = j;
  }
  free(cnt);
  VOCAB = 256 + n_merges;
  bpe_build_decode();
  unsigned char* rec =
      static_cast<unsigned char*>(malloc(static_cast<size_t>(n) + 1));
  size_t p = 0;
  for (size_t i = 0; i < len; i++) {
    memcpy(rec + p, tok_bytes[seq[i]], tok_len[seq[i]]);
    p += tok_len[seq[i]];
  }
  if (p != n || memcmp(rec, buf, n) != 0)
    fprintf(stderr, "WARNING: BPE roundtrip mismatch\n");
  else
    printf("[bpe] roundtrip OK\n");
  free(rec);
  data_ids = seq;
  data_n = len;
  free(buf);
  printf("[data] %zu bytes -> %zu tokens | vocab=%d (%d merges)\n", n, len,
         VOCAB, n_merges);
}
static void get_batch(int* inp, int* tgt, int B, int T, int K) {
  for (int b = 0; b < B; b++) {
    size_t st = rng_u32() % (data_n - T - K - 1);
    for (int t = 0; t < T; t++) {
      inp[b * T + t] = data_ids[st + t];
      for (int j = 0; j < K; j++)
        tgt[(static_cast<size_t>(b) * T + t) * K + j] =
            data_ids[st + t + 1 + j];
    }
  }
}
