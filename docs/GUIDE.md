# Guía Axon 0.7

## Arquitectura

```
Whale: definir red, train, loss, .axon, KV
   ├─ array[]  → máximo rendimiento (main)
   └─ KV       → grafo + pesos portables entre fn/requests
Aceleradores (mismo ABI):
   libaxon_cl.so   OpenCL real (GPU o PoCL)
   libaxon_cpu.so  CPU f32 -O3
   wasm/kernels.wasm  fallback portable
```

## Milli-units

`1000` ≈ `1.0`. Todo el train Whale usa i64.

## Definir un modelo (KV)

```whale
axon_model_reset();
axon_add_dense(in, hidden);
axon_add_relu();
axon_add_dense(hidden, out);
axon_add_softmax(); // opcional
```

Meta: `am:nops`, `am:nw`, `am:op0`… Pesos: `aw:0`…

## Forward / train

- `axon_forward_kv(x, y, scratch)`
- `axon_sgd_last(x, y_tgt, pred, lr)` — actualiza la última dense
- Para backprop multi-capa completo, el patrón array en `letters.whale` / `gates.whale`

## .axon v7

```
AXON7
nops nw in out
op in out woff
...
w0 w1 ... wn
```

`axon_save_axon(path, nops, nw, in, out)`

## KV

| API | Uso |
|-----|-----|
| `axon_kv_set/get` | genérico |
| `axon_wset/wget` | pesos |
| `axon_kv_save/load` | checkpoint JSON |
| `axon_model_set/get` | meta del grafo |

## OpenCL

`axon_accel_init()` en el host C; vendor string = nombre del device.  
Kernels compilados en runtime. Funciona con PoCL (CPU) y con ICDs de GPU.

## Limitación Sea

`store64` vía parámetro `ptr` puede no persistir. Preferir mutación en `main` o KV.
