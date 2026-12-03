# Axon 0.9

Redes neuronales para **Sea / Whale**. Aceleradores **WASM primero**.

## Aceleradores

| Backend | Artefacto | Rol |
|---------|-----------|-----|
| **WASM** | `wasm/kernels.wasm` | Principal · portable · `wasm_call` |
| OpenCL | `accel/libaxon_cl.so` | Opcional GPU/PoCL |
| CPU .so | `accel/libaxon_cpu.so` | Opcional host |

Kernels WASM: relu, mad, dot_step, sgd_step, sigmoid, clamp, …

## API

- Vectores + dense forward + SGD
- Activaciones: relu, sigmoid, softmax
- Grafo KV: `add_dense/relu/sigmoid/softmax`
- `axon_save_axon` (AXON9), checkpoint KV
- Demos: `examples/letters.whale`, `gates.whale`

```bash
krill add axon@0.9.0
```

Train rápido: pesos en `array()` dentro de `main` (ver examples).

MIT · victios71
