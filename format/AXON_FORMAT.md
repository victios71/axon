# Formato AXON7

```
AXON7\n
<nops> <nw> <in_features> <out_features>\n
<op> <in> <out> <woff>\n   # × nops
<w0> <w1> ... <w{nw-1}>\n
```

Ops: 1 dense, 2 relu, 3 softmax, 4 sigmoid, 5 dropout.  
Pesos milli-units i64. Load O(n) una vez; acceso por índice O(1).
