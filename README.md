# Axon 1.3

API tipo PyTorch para Whale, con **fixes críticos de memoria/std/array**.

## Fixes 1.3

| Bug | Fix |
|-----|-----|
| `arr_new(1)` corrompe get/set (8/32/1288…) | Capacidad mínima **2** en todos los allocs |
| `torch_linear` ×256 / bias basura | Bias siempre tensor real; sin `ptr != 0` |
| `torch_mean` no compilaba | `arr_sum(t, n)` |
| `torch_zeros(1)` intermitente | Mismo fix de capacidad |
| Train Killed / inestable | Consecuencia del ×256 — resuelto |

## Uso

```whale
nn_Sequential();
nn_Linear(2, 1);
var x = torch_tensor_of2(1000, 0);
var y = torch_zeros(1);
torch_set(y, 0, 1000);
optim_SGD_step(x, y, 80);
say(nn_predict_value(x));  // no más ×256
```

`torch_linear(x, w, bias, in, out)` — `bias` debe ser un tensor (`torch_zeros(out)` si no hay bias).  
`torch_linear_nobias(x, w, in, out)` si no quieres bias.

Milli-units: `1000 = 1.0`.

```bash
krill add axon@1.3.0
```

MIT · victios71
