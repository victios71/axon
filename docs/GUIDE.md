# Guía Axon 0.8

## Milli-units

`1000 ≈ 1.0`. Todo el train Whale usa i64.

## Entrenar en main (recomendado)

1. Reserva `array(WBASE + nw)` para pesos
2. `axon_init_dense` por capa
3. Dataset en buffers X/Y
4. Loop: dense_forward → relu → loss → SGD en ambas capas
5. `axon_argmax` para clasificación

Ver `examples/letters.whale`.

## Grafo KV

```whale
axon_init();
axon_model_reset();
axon_add_dense(2, 8);
axon_add_relu();
axon_add_dense(8, 3);
axon_forward_kv(x, y, scratch);
axon_save_axon("/tmp/m.axon");
axon_checkpoint("/tmp/m.json");
```

## Formato AXON8

```
AXON8
nops nw in out
op in out woff
...
w0 w1 ...
```

## Aceleradores

Mismo ABI C: CPU, OpenCL (real), stubs GL/VK.
