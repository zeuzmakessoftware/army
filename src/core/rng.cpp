static uint64_t rng_state = 1337ULL;
static uint32_t rng_u32() {
  rng_state ^= rng_state >> 12;
  rng_state ^= rng_state << 25;
  rng_state ^= rng_state >> 27;
  return static_cast<uint32_t>((rng_state * 0x2545F4914F6CDD1DULL) >> 32);
}
static real rng_uniform() { return (rng_u32() >> 8) / 16777216.0f; }
static real rng_normal() {
  real u1 = rng_uniform(), u2 = rng_uniform();
  if (u1 < 1e-12f) u1 = 1e-12f;
  return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
} /* Box-Muller */
