# Axon 1.1

API de redes neuronales **estilo PyTorch** para Whale/Sea.

## Fix de memoria (importante)

En TVM 0.25, `load64`/`store64` **a través de parámetros `ptr` no persisten**.
Axon 1.1 usa solo **`std/array`** (`arr_get` / `arr_set` / `arr_new` / `arr_fill`).

Si veías `-65534` o loss=0 con predicciones a 0, era ese bug.

## API (orientativa)

```whale
use "std/array";
// tras krill add axon — o include del lib

axon_sequential();              // nn.Sequential()
axon_linear_layer(2, 8);        // nn.Linear(2, 8)
axon_relu_layer();              // nn.ReLU()
axon_linear_layer(8, 1);

var x = axon_vec2(1000, 0);
var y = axon_zeros(1);
axon_tensor_set(y, 0, 1000);

axon_train_step(x, y, 80);      // optimizer step
var pred = axon_predict_value(x);
var cls = axon_predict_class(x);
axon_save("model.axon");
say(axon_summary());
```

### Tensores

| Axon | ≈ PyTorch |
|------|-----------|
| `axon_tensor` / `axon_zeros` / `axon_full` | `torch.zeros` |
| `axon_tensor_get/set` | indexing |
| `axon_vec2/3` | small helpers |
| `axon_argmax` / `axon_mse` / `axon_softmax_` | ops |

### Módulo

| Axon | ≈ PyTorch |
|------|-----------|
| `axon_sequential` | `nn.Sequential` |
| `axon_linear_layer` | `nn.Linear` |
| `axon_relu_layer` | `nn.ReLU` |
| `axon_call` / `axon_forward` | `model(x)` |
| `axon_train_step` | backward + SGD |
| `axon_num_parameters` | `numel` of params |

Milli-units: `1000 ≈ 1.0`.

## Tests

```bash
sea exec examples/test_api.whale main
```

## Assets

`wasm/` y `accel/` viajan en el tarball; el núcleo no los requiere.

MIT · victios71
