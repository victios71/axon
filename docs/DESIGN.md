# Diseño Axon

## Capas

```
┌─────────────────────────────────────────┐
│  Whale: modelo, train, loss, I/O, .axon │
├─────────────────────────────────────────┤
│  Kernels (mismo nivel de empaquetado)   │
│   · wasm/kernels.wasm   CPU portable    │
│   · accel/libaxon_cpu.so CPU nativo     │
│   · accel/libaxon_gl.so  OpenGL         │
│   · accel/libaxon_cl.so  OpenCL         │
│   · accel/libaxon_vk.so  Vulkan         │
└─────────────────────────────────────────┘
```

## Formato plano

Un bloque: header + tabla de ops + blob de pesos.  
Índice → offset fijo → **O(1)**. Detalle en `format/AXON_FORMAT.md`.

## Fibras

Jobs de loss/batch en `fiber fn`; el update de pesos y las llamadas a kernels pesados quedan en el host o en un único `sgd_step` del backend.

## Extender un backend GPU

1. Implementar `axon_accel.h`.
2. Sustituir el stub `libaxon_*.so`.
3. Sin cambios en el loop de train Whale si el ABI se respeta.
