# Axon Accelerator ABI

Todos los backends exportan los **mismos símbolos**. Whale (o un hostcall) elige el `.so`.

## Bibliotecas

| Archivo | Vendor string | Estado |
|---------|---------------|--------|
| `libaxon_cpu.so` | `cpu` | Kernels f32 optimizados (-O3) |
| `libaxon_gl.so` | `opengl` | Stub ABI (enchufar compute shaders) |
| `libaxon_cl.so` | `opencl` | Stub ABI (enchufar kernels CL) |
| `libaxon_vk.so` | `vulkan` | Stub ABI (enchufar compute pipelines) |

## API C (`axon_accel.h`)

```c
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
```

Buffers en **f32**. Códigos de retorno: `0` ok, `-1` no soportado / error.

## Compilar de nuevo

```bash
gcc -O3 -fPIC -shared -o libaxon_cpu.so axon_cpu.c
gcc -O2 -fPIC -shared -DAXON_VENDOR=\"opengl\" -o libaxon_gl.so axon_gpu_stub.c
# análogo opencl / vulkan
```
