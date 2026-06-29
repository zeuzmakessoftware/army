#ifndef SRC_CORE_COMMON_HPP_
#define SRC_CORE_COMMON_HPP_

/*
 ============================================================================
  army — a character-level transformer written from scratch in C++.

  Forward and backward passes are implemented by hand (no autograd framework).
  Architecture: RMSNorm, rotary position embeddings (RoPE), SwiGLU feed-forward,
  grouped-query attention (GQA), multi-token prediction (MTP), no biases.
  Dependencies: libm and OpenMP only. Runs on CPU.

  The name: a pre-norm residual block computes  x = x + f(x), which is one step
  of the forward-Euler method for the ODE  dx/dt = f(x). Depth plays the role of
  integration time.

  Usage:
    ./army_check gradcheck   verify the backward pass (double precision)
    ./army train [small|big] [steps] [corpus]
                                  train on shakespeare.txt or corpus and sample
    ./army chat              REPL: continue a user-supplied prompt
  Build:  make   (training binary)   /   make check   (gradient check)
 ============================================================================
*/
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

/* Numeric type. Default is float (fast, SIMD-friendly) for training.
   Compile with -DUSE_DOUBLE for a strict, cancellation-free gradient check. */
#ifdef USE_DOUBLE
using real = double;
#define sqrtf sqrt
#define expf exp
#define logf log
#define tanhf tanh
#define cosf cos
#define sinf sin
#define powf pow
#define fabsf fabs
#define fmaxf fmax
#else
using real = float;
#endif

#define ROPE_BASE 10000.0f

#endif  // SRC_CORE_COMMON_HPP_
