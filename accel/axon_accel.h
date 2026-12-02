#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int         axon_accel_init(void);
void        axon_accel_shutdown(void);
const char *axon_accel_vendor(void);

int64_t axon_buf_alloc(size_t bytes);
void    axon_buf_free(int64_t h);
void    axon_buf_write(int64_t h, const void *src, size_t n);
void    axon_buf_read(int64_t h, void *dst, size_t n);

int axon_matmul(int64_t A, int64_t B, int64_t C, int m, int k, int n);
int axon_vecadd(int64_t X, int64_t Y, int64_t O, int n);
int axon_relu(int64_t X, int64_t O, int n);
int axon_sigmoid(int64_t X, int64_t O, int n);
int axon_softmax(int64_t X, int64_t O, int n);
int axon_reduce_sum(int64_t X, int64_t O, int n);
int axon_sgd_step(int64_t W, int64_t G, int n, float lr);

#ifdef __cplusplus
}
#endif
