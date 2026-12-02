# Axon WASM kernels (fallback CPU)

Módulo portable para Sea: **mismo rol** que `libaxon_cpu.so`, sin `dlopen`.

## Fichero

`kernels.wasm` — empaquetado junto a la lib (`wasm/` en el paquete krill).

## Exports

| Nombre | Firma | Descripción |
|--------|-------|-------------|
| `relu_clip` | `(i32) -> i32` | `max(0, x)` |
| `mad` | `(i32,i32) -> i32` | `a * b` |
| `clamp` | `(i32,i32) -> i32` | clamp a `[0, hi]` |
| `add` | `(i32,i32) -> i32` | `a + b` |
| `max2` | `(i32,i32) -> i32` | `max(a,b)` |

## Whale

```whale
fn ax_wasm_relu(x: i64) i64 {
  return wasm_call("wasm/kernels.wasm", "relu_clip", x);
}
fn ax_wasm_mad(a: i64, b: i64) i64 {
  return wasm_call("wasm/kernels.wasm", "mad", a, b);
}
```

Ruta relativa al working directory del `sea exec` (o copia `wasm/` junto al `.whale`).

## Nivel

Equivale al backend **CPU nativo** en capacidad de *fallback*: no requiere GPU ni `.so`, corre donde Sea ejecute WASM.
