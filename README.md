# Axon 0.8

**Redes neuronales** para Sea / Whale — ecosistema cerrado.

No sustituye `std/math` ni builtins: aporta **train/infer**, formato **`.axon`**,
checkpoints KV y aceleradores **OpenCL / WASM / CPU**.

## Por qué Axon (y no otra util-lib)

Sea ya trae `std/str`, `std/array`, `log`, `uuid`, etc. Axon cubre el hueco de
**ML práctico**: capas, forward, SGD, métricas, serialización y GPU/OpenCL.

## Instalar

```bash
krill add axon@0.8.0
```

## Dos caminos

| Camino | Cuándo | Cómo |
|--------|--------|------|
| **array en main** | máximo rendimiento | `examples/letters.whale`, `gates.whale` |
| **API KV** | grafo + checkpoint entre requests | `axon_add_dense`, `axon_forward_kv`, `axon_save_axon` |

Limitación Sea/TVM: `store64` vía parámetro `ptr` no siempre persiste.
Por eso el train multi-capa “de producción” vive en `main` con `array()`.

## API (extracto)

- Vectores: `axon_vfill/vget/vset/vcopy/vrelu/argmax/mse/mae/onehot`
- Dense: `axon_dense_forward`, `axon_init_dense`, `axon_weight_count_dense`
- Grafo KV: `axon_model_reset`, `axon_add_dense/relu/softmax`, `axon_forward_kv`
- Persistencia: `axon_save_axon`, `axon_checkpoint`, `axon_restore`
- Aceleradores: `accel/libaxon_cl.so` (OpenCL real), `wasm/kernels.wasm`

## Demos medidos (0.6–0.7)

| Demo | Resultado | Tiempo orientativo |
|------|-----------|--------------------|
| letters A/B/C | 3/3 | ~4–20 ms train |
| gates AND/OR/XOR | 4/4 | ~15–40 ms |

## OpenCL

`libaxon_cl.so` compila kernels en runtime (PoCL CPU o GPU ICD).
Ver `accel/ABI.md`.

## Documentación

- `docs/GUIDE.md` — guía completa
- `format/AXON_FORMAT.md` — AXON8
- `examples/` — letters, gates, mlp_kv

MIT · victios71
