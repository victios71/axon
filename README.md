# Axon 1.2 — API tipo PyTorch (optimizada para Whale)

Milli-units (`1000 = 1.0`) · tensores en **`std/array`** · sin el bug de `load64`/`store64` por ptr.

## Mapa PyTorch → Axon

### torch.*
| PyTorch | Axon |
|---------|------|
| `torch.zeros/ones/full/empty` | `torch_zeros/ones/full/empty` |
| `torch.rand/randn/arange` | `torch_rand/randn/arange` |
| `t[i]`, `t.item()` | `torch_get` / `torch_set` / `torch_item` |
| `t.clone()` | `torch_clone` |
| `t + - * /` | `torch_add/sub/mul/div` (+ `*_` in-place) |
| `relu/sigmoid/tanh/softmax` | `torch_relu/sigmoid/tanh/softmax` |
| `sum/mean/max/min/argmax` | `torch_sum/mean/max/min/argmax` |
| `torch.dot` / `F.linear` | `torch_dot` / `torch_linear` |
| `F.mse_loss` | `torch_mse_loss` / `F_mse_loss` |

### torch.nn
| PyTorch | Axon |
|---------|------|
| `nn.Sequential` | `nn_Sequential()` |
| `nn.Linear` | `nn_Linear(in, out)` |
| `nn.ReLU/Sigmoid/Tanh/Softmax` | `nn_ReLU` / `nn_Sigmoid` / … |
| `nn.Dropout` | `nn_Dropout(p_milli)` |
| `model(x)` | `nn_forward` / `nn_call` |
| `model.train/eval` | `nn_train` / `nn_eval` |
| `parameters` | `nn_parameters` / `nn_numel` |
| `state_dict` save | `nn_save` / `nn_state_dict_save` |

### optim
| PyTorch | Axon |
|---------|------|
| `SGD.step` + backward | **`optim_SGD_step` / `nn_train_step`** (fused: más rápido) |
| lr decay | `optim_lr_schedule` |

## Ejemplo

```whale
nn_Sequential();
nn_Linear(2, 8);
nn_ReLU();
nn_Linear(8, 1);

var x = torch_tensor_of2(1000, 0);
var y = torch_zeros(1);
torch_set(y, 0, 1000);

var e = 0;
while (e < 100) {
  optim_SGD_step(x, y, 80);
  e = e + 1;
}
say(nn_predict_value(x));
say(nn_summary());
nn_save("model.axon");
```

## Optimizaciones vs un port ingenuo

1. **Fused train step** — forward + backward + SGD en una pasada  
2. **Enteros milli** — sin float ni GC de objetos tensor  
3. **In-place** (`torch_relu_`, `torch_add_`) — menos allocs  
4. **std/array** — memoria correcta en Whale (no `load64` por ptr)  
5. Aliases `axon_*` siguen funcionando

```bash
krill add axon@1.2.0
sea exec examples/test_torch.whale main   # 10/10
```

MIT · victios71
