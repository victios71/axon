/* Placeholder backends: same symbols, report vendor, kernels return -1 until linked to real GL/CL/VK */
#include "axon_accel.h"
#include <stdlib.h>
#include <string.h>
#ifndef AXON_VENDOR
#define AXON_VENDOR "gpu-stub"
#endif
int axon_accel_init(void) { return 0; }
void axon_accel_shutdown(void) {}
const char *axon_accel_vendor(void) { return AXON_VENDOR; }
int64_t axon_buf_alloc(size_t n) { return (int64_t)(uintptr_t)calloc(1, n?n:1); }
void axon_buf_free(int64_t h) { free((void*)(uintptr_t)h); }
void axon_buf_write(int64_t h, const void *s, size_t n) { if(h&&s) memcpy((void*)(uintptr_t)h,s,n); }
void axon_buf_read(int64_t h, void *d, size_t n) { if(h&&d) memcpy(d,(void*)(uintptr_t)h,n); }
int axon_matmul(int64_t A,int64_t B,int64_t C,int m,int k,int n){(void)A;(void)B;(void)C;(void)m;(void)k;(void)n;return -1;}
int axon_vecadd(int64_t X,int64_t Y,int64_t O,int n){(void)X;(void)Y;(void)O;(void)n;return -1;}
int axon_relu(int64_t X,int64_t O,int n){(void)X;(void)O;(void)n;return -1;}
int axon_sigmoid(int64_t X,int64_t O,int n){(void)X;(void)O;(void)n;return -1;}
int axon_softmax(int64_t X,int64_t O,int n){(void)X;(void)O;(void)n;return -1;}
int axon_reduce_sum(int64_t X,int64_t O,int n){(void)X;(void)O;(void)n;return -1;}
int axon_sgd_step(int64_t W,int64_t G,int n,float lr){(void)W;(void)G;(void)n;(void)lr;return -1;}
