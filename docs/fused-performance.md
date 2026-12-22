# Fused kernel performance on the host

Measured on a four-core x86-64 cloud VM (Xeon, 2.3 GHz, AVX-512) with
`cargo bench --bench nn_ops -- --quick`. The old and new builds ran alternately
three or four times. Each time is the best median. Unchanged kernels moved by up
to about 1.4× between runs, so smaller differences are not meaningful.

## Results

| Fused program | Size | 1 thread | Speedup | 4 threads | Speedup |
|---|---|---:|---:|---:|---:|
| Dense layer | 32×256×256 | 55 µs | 5.4× | 51 µs | 5.7× |
| Dense layer | 512×1024×1024 | 19.5 ms | 4.2× | 6.1 ms | 14× |
| Two layer graph | 512×1024×1024×128 | 18.9 ms | 5.5× | 6.9 ms | 15× |
| Row dots | 512×8192 | 2.8 ms | 2.0× | 0.81 ms | 3.0× |
| Softmax | 128×128 | 19 µs | 1.6× | 22 µs | 1.5× |
| Transposed operand | 64×64 | 2.2 µs | 3.5× | 2.2 µs | 3.4× |
| Transposed operand | 1024×1024 | 1.28 ms | 8.7× | 0.80 ms | 2.6× |
| `f16` stored, `f32` computed | 1M | 0.73 ms | 5.4× | 0.44 ms | 3.3× |
| `bf16` stored, `f32` computed | 1M | 0.77 ms | 4.1× | 0.43 ms | 3.2× |
| `f16` stored and computed | 1M | 0.63 ms | 12× | 0.40 ms | 6.4× |
| `bf16` stored and computed | 1M | 1.25 ms | 5.6× | 0.56 ms | 3.7× |
| MLP training step | 64→256→16 | 0.35 ms | 3.5× | 0.46 ms | 2.6× |

## Design

Every change keeps the results the same bit for bit.

- **Matrix products** on x86-64 hold a block of six rows and two vectors in
  registers. Each element still accumulates its terms in order. Large products
  split by rows across threads on every architecture.
- **Compact types** on x86-64 use F16C and AVX2 for conversions and arithmetic.
- **Stepped loads** read eight rows together, so each cache line is used in full.
  `f32` rows transpose in registers on x86-64.
- **Fused sums** compute a band of rows, sum it and reuse its buffer. The program's
  output is never stored whole.
- **Row statistics** split by rows across threads.
- **Elementary functions** use AVX-512 where the CPU has it. This gave 1.1× to 1.2×
  on sigmoid and GELU in a ten round comparison.

## Known limits

- Four threads are no faster than one near 16,000 elements. The thresholds in
  `parallel_grain` were left alone because they need tuning on more than one
  machine.
- The AArch64 and Metal builds were type checked but not run for this change. The
  Metal kernels did not change.
