# Axon 0.7

IA de **ecosistema cerrado** para Sea / Whale: redes neuronales, math, formato `.axon`, control KV y **OpenCL real**.

## Novedades 0.7

- **OpenCL real** (`accel/libaxon_cl.so`): matmul, relu, vecadd, sgd — probado con PoCL (CPU AVX) y listo para GPU ICD
- **API amplia** en Whale: vectores, dense forward, relu/softmax, MSE, argmax, RNG
- **Modelo por capas** (`axon_add_dense/relu/softmax`) con meta + pesos en **KV**
- **`.axon` v7** escritura (`axon_save_axon`) + checkpoint KV (`axon_kv_save/load`)
- Math milli-units + kernels **WASM**
- Demos: `letters`, `gates`, `mlp_kv`, `save_load`

## Instalación

```bash
krill add axon@0.7.0
```

## Rendimiento orientativo

| Demo | Qué | Tiempo | Notas |
|------|-----|--------|--------|
| letters | 15→6→3, 500 ep | ~4–20 ms | array, ~4.6 MB |
| gates | AND/OR/XOR | ~15–40 ms | array |
| mlp_kv | OR vía KV API | ~100–400 ms | KV más pesado |
| OpenCL matmul | 2×3×2 | ok | libaxon_cl.so |

## Guía rápida

```whale
axon_init();
axon_model_reset();
axon_add_dense(2, 4);
axon_add_relu();
axon_add_dense(4, 1);
// train: axon_forward_kv + axon_sgd_last (ver examples/)
axon_save_axon("/tmp/m.axon", axon_model_get("nops"), axon_model_get("nw"), 2, 1);
axon_kv_save("/tmp/m.json");
```

Para **máxima velocidad**, usa buffers `array` en `main` (como `letters.whale`).  
KV es ideal para **definir el grafo, checkpoints y control** entre requests.

## GPU / OpenCL

```bash
# requiere ICD (GPU vendor o pocl)
LD_LIBRARY_PATH=accel ./test_host   # o dlopen libaxon_cl.so
```

Kernels: `k_matmul`, `k_relu`, `k_vecadd`, `k_vecmul`, `k_sgd`, …

En máquina con NVIDIA/AMD/Intel GPU, el mismo `.so` usa el dispositivo OpenCL disponible.

## Documentación

- [docs/GUIDE.md](docs/GUIDE.md) — guía completa
- [format/AXON_FORMAT.md](format/AXON_FORMAT.md)
- [accel/ABI.md](accel/ABI.md)
- [wasm/README.md](wasm/README.md)

## Licencia

MIT · victios71
