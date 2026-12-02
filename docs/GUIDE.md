# Guía completa Axon 0.6

## 1. Conceptos

- **Milli-units**: enteros donde `1000` ≈ `1.0`. Evita depender de f64 en el IR.
- **Modelo plano**: un `array` de i64; pesos en índices fijos.
- **Capas**: dense (W + bias) + relu in-place + salida.
- **Kernels**: opcional WASM/`.so` para ops calientes; el demo de letras usa Whale puro + relu en CPU.

## 2. Layout de memoria recomendado

```
WBASE = 64                    // espacio libre de cabecera
L0:  out0 * in0  pesos  + out0 biases
L1:  out1 * in1  pesos  + out1 biases
nw = |L0| + |L1|
m = array(WBASE + nw + 2)
```

Índice del bias `j` de L0: `WBASE + out0*in0 + j`  
Índice W[j,i] de L0: `WBASE + j*in0 + i`

## 3. Forward (una capa dense + relu)

```
for j in 0..out:
  sum = bias[j]
  for i in 0..in:
    sum += x[i] * W[j,i] / 1000
  if relu: sum = max(0, sum)
  h[j] = sum
```

## 4. Backward SGD (2 capas)

1. `g_out = pred - target`
2. Actualizar W1, b1; acumular `dh`
3. Enmascarar `dh` con relu (`h[j] <= 0 → 0`)
4. Actualizar W0, b0 con `g0 = dh`

`lr` típico: 50–100 (sobre milli-units).

## 5. Proyecto letters (A/B/C)

- Entrada: bitmap 3×5 (15 features), 1000 = píxel on
- Red: 15 → 6 → relu → 3
- 500 epochs, lr=50
- Medido: ~4 ms train, 3/3 accuracy, ~4.6 MB RSS

```bash
cd examples   # con ../wasm/kernels.wasm o ./wasm/
sea exec letters.whale main
```

## 6. Proyecto gates (AND/OR/XOR)

- Entrada: 2 bits; salida: 3 cabezas (AND, OR, XOR)
- Red: 2 → 8 → relu → 3
- 1500 epochs, lr=100
- Medido: ~40 ms, 4/4 patrones correctos (umbral 500)

## 7. Cómo crear tu proyecto

1. Copia `letters.whale`
2. Cambia `in0/out0/in1/out1` y el relleno de `X`/`Y`
3. Ajusta `epochs` y `lr`
4. Ejecuta `sea exec mi_proyecto.whale main`

## 8. API lib (`use "axon"` cuando el paquete esté en whale_modules)

| Función | Uso |
|---------|-----|
| `axon_info()` | banner de versión |
| `axon_init()` / `axon_rand()` | RNG reproducible vía fichero seed |
| `axon_slots(max_w)` | tamaño de buffer |
| `axon_vget/vset/vlen` | vectores `[n, …]` |
| `axon_relu_val` / `axon_wasm_relu` | activación |
| `axon_mse` / `axon_argmax` | loss e inferencia |
| `axon_dot` | producto interno milli-units |

Las mutaciones del modelo (pesos) deben hacerse en el mismo ámbito que el `array`.

## 9. Kernels

Ver `wasm/README.md` y `accel/ABI.md`. Mismo nivel de empaquetado: portable (WASM) vs nativo (`.so`).

## 10. Publicación / versiones

```bash
krill add axon@0.6.0
krill info axon
```
