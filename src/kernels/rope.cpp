/* Rotary position embedding. Rotates dimension pairs (2i,2i+1) of each head by
   an angle that depends on position t. The rotation is orthogonal, so the
   backward pass (inverse=1) applies the transposed rotation. */
static void rope_apply(real* buf, int base_off, int stride, int nheads, int hs,
                       int B, int T, int inverse) {
#pragma omp parallel for collapse(2)
  for (int b = 0; b < B; b++)
    for (int t = 0; t < T; t++)
      for (int h = 0; h < nheads; h++) {
        real* v =
            buf + static_cast<size_t>(b * T + t) * stride + base_off + h * hs;
        for (int i = 0; i < hs / 2; i++) {
          real freq = powf(ROPE_BASE, -2.0f * i / hs);
          real ang = t * freq;
          real cs = cosf(ang), sn = sinf(ang);
          real x0 = v[2 * i], x1 = v[2 * i + 1];
          if (!inverse) {
            v[2 * i] = x0 * cs - x1 * sn;
            v[2 * i + 1] = x0 * sn + x1 * cs;
          } else {
            v[2 * i] = x0 * cs + x1 * sn;
            v[2 * i + 1] = -x0 * sn + x1 * cs;
          }
        }
      }
}
