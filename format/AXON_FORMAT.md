# Formato `.axon` — load O(1)

```
[header fijo]
[tabla de tensores / ops — stride fijo]
[blob de pesos contiguo]
```

Acceso al peso o capa `i`: `base + i * stride` → **O(1)**.

Serialización de referencia del demo de letras: texto `AXON-LETTERS` + `nw` + lista de milli-units (debug).  
Producción: header binario little-endian (magic `AXON`, version, n_ops, n_weights, offsets) alineado a 64 bytes para mmap.
