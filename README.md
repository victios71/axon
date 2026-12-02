# Axon 0.6

Librería de **IA de ecosistema cerrado** para [Sea](https://github.com) / Whale.

Whale programa, entrena y ejecuta el modelo. Los kernels de rendimiento viven aparte (WASM y `.so`), con el mismo rol de “acelerador”.

## Qué incluye

| Pieza | Descripción |
|--------|-------------|
| `src/lib.whale` | API: info, RNG, vec, relu, mse, argmax, wasm helpers |
| `examples/letters.whale` | Clasificador A/B/C (3×5 → 6 → 3), **accuracy 3/3** |
| `examples/gates.whale` | AND/OR/XOR multipsalida, **4/4 patrones** |
| `wasm/kernels.wasm` | CPU portable: `relu_clip`, `mad`, `clamp`, `add`, `max2` |
| `accel/libaxon_cpu.so` | Kernels nativos f32 `-O3` |
| `accel/libaxon_{gl,cl,vk}.so` | Mismo ABI (stubs GPU listos para implementar) |

## Rendimiento medido (Sea 0.14 · 2 cores · ~1 GB)

| Proyecto | Epochs | Train | Infer | RSS | Resultado |
|----------|--------|-------|-------|-----|-----------|
| **letters** | 500 | **~4 ms** | **~0 ms** | **~4.6 MB** | 3/3 letras |
| **gates** | 1500 | **~40 ms** | — | **~4.7 MB** | 4/4 patrones |

Memoria: buffers `array(n)` (slots de 8 B), un bloque de pesos contiguo, sin listas enlazadas.

## Instalación

```bash
krill add axon
# o
krill add axon@0.6.0
```

## Guía rápida

### 1. Idea del modelo plano

Un solo buffer de enteros (milli-units = valor × 1000):

```
[cabecera opcional][pesos capa0 W|b][pesos capa1 W|b]…
```

Acceso a peso `i`: `load64(m + (WBASE + i) * 8)` → **O(1)**.

### 2. Patrón de entrenamiento (main)

En Sea 0.14, `store64` a través de un **parámetro `ptr`** no siempre persiste.
Por eso el train loop vive en `main` (o en el mismo ámbito que hizo el `array`).

Esqueleto:

1. `m = array(WBASE + nw)`
2. Inicializar pesos
3. Dataset en buffers `X`, `Y`
4. Loop: forward → loss → backward SGD → update
5. Inferencia con argmax / umbral

Copia `examples/letters.whale` o `examples/gates.whale` y adapta tamaños.

### 3. Kernels WASM

```whale
wasm_call("wasm/kernels.wasm", "relu_clip", x)
wasm_call("wasm/kernels.wasm", "mad", a, b)
```

Coloca `wasm/kernels.wasm` relativo al cwd del `sea exec`.

### 4. Aceleradores nativos

Mismo ABI en `accel/ABI.md`. CPU real en `libaxon_cpu.so`; GL/CL/VK son stubs sustituibles.

## Documentación

- **[docs/GUIDE.md](docs/GUIDE.md)** — guía completa
- **[format/AXON_FORMAT.md](format/AXON_FORMAT.md)** — layout O(1)
- **[accel/ABI.md](accel/ABI.md)** — kernels nativos
- **[wasm/README.md](wasm/README.md)** — exports WASM
- **[docs/DESIGN.md](docs/DESIGN.md)** — arquitectura

## Limitación conocida

Sea / TVM 0.25: mutar memoria pasada como `ptr` a otra función puede no verse fuera.
Solución: mutar en `main` o usar `array` local al mismo ámbito.

## Licencia

MIT · autor paquete: victios71
