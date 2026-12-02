# Diseño Axon 0.6

```
Whale (train/infer/loss)  →  buffers array() O(1)
         ↓ opcional
kernels wasm/  == nivel ==  accel/*.so (cpu|gl|cl|vk)
```

Optimizaciones 0.6:
- `array(n)` en lugar de muchos `@alloc`
- un bloque de dataset (X/Y) en vez de punteros anidados
- train medido en ms; RSS ~4.6 MB en demos
- sin dependencias de red en el hot path
