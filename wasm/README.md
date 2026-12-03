# Axon WASM kernels (acelerador principal)

Compilados desde `kernels.wat` con `wat2wasm` (WAT → WASM).

Equivalente portable a los `.so` de CPU/OpenCL: **misma API lógica**, sin GPU ni dlopen.

## Exports

| Nombre | Args | Rol |
|--------|------|-----|
| relu_clip | i32→i32 | max(0,x) |
| mad | a,b | a*b |
| add / sub | a,b | aritmética |
| max2 / min2 | a,b | comparación |
| clamp | x,hi | [0,hi] |
| abs | x | |x| |
| dot_step | acc,a,b | acc + a*b/1000 |
| sgd_step | w,g,lr | w - g*lr/1000 |
| sigmoid_approx | x | sigmoid milli |

## Rebuild

```bash
wat2wasm kernels.wat -o kernels.wasm
```

Rust `wasm32-unknown-unknown` es viable cuando el `rustc` del host coincide con el std; en este paquete el fuente canónico es **WAT** para máxima reproducibilidad en Sea.
