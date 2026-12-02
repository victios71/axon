/* Axon CPU accelerator — same ABI as GL/CL/VK backends */
#include "axon_accel.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

int axon_accel_init(void) { return 1; }
void axon_accel_shutdown(void) {}
const char *axon_accel_vendor(void) { return "cpu"; }

int64_t axon_buf_alloc(size_t bytes) {
  void *p = calloc(1, bytes ? bytes : 1);
  return (int64_t)(uintptr_t)p;
}
void axon_buf_free(int64_t h) {
  if (h) free((void *)(uintptr_t)h);
}
void axon_buf_write(int64_t h, const void *src, size_t n) {
  if (h && src && n) memcpy((void *)(uintptr_t)h, src, n);
}
void axon_buf_read(int64_t h, void *dst, size_t n) {
  if (h && dst && n) memcpy(dst, (void *)(uintptr_t)h, n);
}

int axon_matmul(int64_t A, int64_t B, int64_t C, int m, int k, int n) {
  float *a = (float *)(uintptr_t)A;
  float *b = (float *)(uintptr_t)B;
  float *c = (float *)(uintptr_t)C;
  if (!a || !b || !c) return -1;
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      float s = 0.f;
      for (int t = 0; t < k; t++) s += a[i * k + t] * b[t * n + j];
      c[i * n + j] = s;
    }
  }
  return 0;
}

int axon_vecadd(int64_t X, int64_t Y, int64_t O, int n) {
  float *x = (float *)(uintptr_t)X, *y = (float *)(uintptr_t)Y, *o = (float *)(uintptr_t)O;
  if (!x || !y || !o) return -1;
  for (int i = 0; i < n; i++) o[i] = x[i] + y[i];
  return 0;
}

int axon_relu(int64_t X, int64_t O, int n) {
  float *x = (float *)(uintptr_t)X, *o = (float *)(uintptr_t)O;
  if (!x || !o) return -1;
  for (int i = 0; i < n; i++) o[i] = x[i] > 0.f ? x[i] : 0.f;
  return 0;
}

int axon_sigmoid(int64_t X, int64_t O, int n) {
  float *x = (float *)(uintptr_t)X, *o = (float *)(uintptr_t)O;
  if (!x || !o) return -1;
  for (int i = 0; i < n; i++) {
    float v = x[i];
    if (v > 15.f) o[i] = 1.f;
    else if (v < -15.f) o[i] = 0.f;
    else {
      /* fast approx */
      float e = 1.f / (1.f + (v > 0 ? 1.f / (1.f + v * 0.25f) : 1.f + (-v) * 0.25f));
      o[i] = v > 0 ? 1.f - e * 0.5f : e * 0.5f;
    }
  }
  return 0;
}

int axon_softmax(int64_t X, int64_t O, int n) {
  float *x = (float *)(uintptr_t)X, *o = (float *)(uintptr_t)O;
  if (!x || !o || n < 1) return -1;
  float maxv = x[0];
  for (int i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
  float sum = 0.f;
  for (int i = 0; i < n; i++) {
    float e = x[i] - maxv;
    /* exp approx */
    float v = 1.f + e * (1.f + e * 0.5f);
    if (v < 0.01f) v = 0.01f;
    o[i] = v;
    sum += v;
  }
  if (sum < 1e-8f) sum = 1.f;
  for (int i = 0; i < n; i++) o[i] /= sum;
  return 0;
}

int axon_reduce_sum(int64_t X, int64_t O, int n) {
  float *x = (float *)(uintptr_t)X, *o = (float *)(uintptr_t)O;
  if (!x || !o) return -1;
  float s = 0.f;
  for (int i = 0; i < n; i++) s += x[i];
  o[0] = s;
  return 0;
}

int axon_sgd_step(int64_t W, int64_t G, int n, float lr) {
  float *w = (float *)(uintptr_t)W, *g = (float *)(uintptr_t)G;
  if (!w || !g) return -1;
  for (int i = 0; i < n; i++) w[i] -= lr * g[i];
  return 0;
}
