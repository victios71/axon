# Axon 1.0

Redes neuronales para **Sea / Whale** con API amigable.

## Instalación

```bash
krill add axon@1.0.0
# o: krill install  (tras añadir a krill.toml)
```

### Assets (WASM / aceleradores)

El tarball incluye `wasm/kernels.wasm` y `accel/*.so`.  
Krill guarda el store en `~/.krill/store/axon/<ver>/`. Copia los assets a tu proyecto:

```bash
mkdir -p wasm accel
cp -r ~/.krill/store/axon/1.0.0/wasm/* wasm/ 2>/dev/null || true
cp -r ~/.krill/store/axon/1.0.0/accel/* accel/ 2>/dev/null || true
```

El **núcleo funciona sin assets** (math en Whale). WASM/OpenCL aceleran si están presentes.

> `wasm_call` exige la ruta literal en compile-time: el archivo `wasm/kernels.wasm` debe existir **antes** de `sea check` si usas wrappers WASM.

## API rápida

```whale
axon_new();
axon_layer_dense(2, 8);
axon_layer_relu();
axon_layer_dense(8, 1);

var x = array(4); var y = array(4);
axon_vec2(x, 1000, 0);
axon_vfill(y, 1, 1000);
axon_train_step(x, y, 80);   // un paso SGD
axon_fit_one(x, y, 100, 80); // N epochs

say(axon_predict_value(x));
say(axon_predict_class(x));
axon_save("model.axon");
say(axon_summary());
say(axon_backend());         // whale | wasm-assets | opencl-available
```

### Capas

| Función | Descripción |
|---------|-------------|
| `axon_new` | init + modelo vacío |
| `axon_layer_dense(in,out)` | capa densa |
| `axon_layer_relu/sigmoid/softmax` | activaciones |
| `axon_forward` / `axon_train_step` / `axon_fit_one` | inferencia y train |
| `axon_predict_class` / `predict_value` | predicción |
| `axon_save` / `checkpoint` / `restore` | persistencia |
| `axon_v*` / `axon_dense_forward` | bajo nivel (array en main) |

### GPU sin escribir C

Desde Whale: `axon_gpu_available()` y `axon_backend()`.  
Los `.so` OpenCL van en `accel/` (precompilados). El train/infer del modelo corre en Whale; OpenCL acelera ops si montas el helper.

## Ejemplos

- `examples/or_friendly.whale` — API nueva
- `examples/letters.whale` — clasificador A/B/C (array path)
- `examples/gates.whale` — AND/OR/XOR

## Licencia

MIT · victios71
