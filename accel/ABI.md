# Axon Accelerator ABI 0.7

## Bibliotecas

| .so | Backend |
|-----|---------|
| libaxon_cl.so | **OpenCL real** (GPU o PoCL) |
| libaxon_cpu.so | CPU f32 -O3 |
| libaxon_gl.so / libaxon_vk.so | stubs ABI |

## API

Igual que 0.6: `axon_accel_init`, buffers, `axon_matmul`, `axon_relu`, `axon_vecadd`, `axon_sgd_step`, …

OpenCL compila kernels en `axon_accel_init()` y reporta `CL_DEVICE_NAME` en `axon_accel_vendor()`.
