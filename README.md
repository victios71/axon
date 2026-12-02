# Axon 0.5

Librería de IA de **ecosistema cerrado** para Sea / Whale.

- **Whale** implementa el modelo, el entrenamiento y la inferencia.
- Los **kernels de rendimiento** viven fuera: WASM (CPU portable) y `.so` nativos (CPU/GPU).
- Formato de pesos **plano y O(1)** al cargar.

```
axon/
  src/lib.whale           API Whale
  wasm/kernels.wasm       kernels CPU (wasm_call)
  accel/
    axon_accel.h          ABI único
    libaxon_cpu.so        CPU nativo -O3
    libaxon_gl.so         OpenGL  (stub listo para shaders)
    libaxon_cl.so         OpenCL  (stub listo para kernels CL)
    libaxon_vk.so         Vulkan  (stub listo para compute)
  examples/letters.whale  clasificador A/B/C entrenable
  format/AXON_FORMAT.md
  docs/DESIGN.md
```

## Kernels al mismo nivel

| Backend | Artefacto | Cómo se usa |
|---------|-----------|-------------|
| **WASM CPU** | `wasm/kernels.wasm` | `wasm_call("wasm/kernels.wasm", "relu_clip", x)` |
| **Native CPU** | `accel/libaxon_cpu.so` | `dlopen` / hostcall ABI |
| **OpenGL** | `accel/libaxon_gl.so` | mismo ABI |
| **OpenCL** | `accel/libaxon_cl.so` | mismo ABI |
| **Vulkan** | `accel/libaxon_vk.so` | mismo ABI |

Exports WASM: `relu_clip`, `mad`, `clamp`, `add`, `max2`.

Exports nativos (todos los `.so`): `axon_matmul`, `axon_relu`, `axon_softmax`, `axon_sgd_step`, buffers, etc. Ver `accel/ABI.md`.

## Uso rápido (Whale)

```whale
use "axon";   // cuando esté en whale_modules /

axon_init();
// el demo de letras reserva el modelo en main (ver limitación ptr)
// examples/letters.whale  →  pred A=0 B=1 C=2
```

```bash
sea exec examples/letters.whale main
```

## Principios

1. Lógica de red solo en Whale.
2. Kernels de rendimiento solo en WASM o `.so`.
3. Mismo ABI para CPU nativo y GPU.
4. Formato `.axon` con tablas de offsets → load O(1).

## Limitación conocida (Sea 0.14 / TVM 0.25)

`store64` a través de un parámetro `ptr` de función no siempre persiste.
Los ejemplos de entrenamiento mantienen el buffer del modelo en `main`.

## Licencia

MIT
