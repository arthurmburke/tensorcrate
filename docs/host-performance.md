# Host kernel performance on x86-64

Measured on an Intel N150 (four efficiency cores, AVX2 and FMA, no AVX-512) with
`cargo bench --bench nn_ops -- --quick`. The old and new builds ran alternately
twice, the old one with the new benchmark file. Each time is the best median.
Differences under about 10% are not meaningful.

## Results

| Operation | Size | Before | After | Speedup |
|---|---|---:|---:|---:|
| Correlation, 3×3 window | 256×256 | 1049 µs | 58 µs | 18× |
| Correlation, 3×3 window | 1024×1024 | 17.5 ms | 0.63 ms | 28× |
| Correlation input gradient | 1024×1024 | 25.8 ms | 0.83 ms | 31× |
| Correlation window gradient | 1024×1024 | 33.3 ms | 5.1 ms | 6.5× |
| Transpose | 64×64 | 3.8 µs | 1.2 µs | 3.1× |
| Transpose | 1024×1024 | 1.34 ms | 0.89 ms | 1.5× |
| Matrix times vector | 1024×1024 | 136 µs | 110 µs | 1.2× |
| Vector times matrix | 1024×1024 | 173 µs | 118 µs | 1.5× |
| FFT, `f32` | 1024 | 17.3 µs | 6.6 µs | 2.6× |
| FFT, `f64` | 1024 | 23.7 µs | 9.3 µs | 2.6× |
| Vector add | 1M | 650 µs | 395 µs | 1.6× |
| Vector maximum | 1024 | 0.23 µs | 0.05 µs | 4.9× |
| Prefix sum | 1M | 4.1 ms | 1.5 ms | 2.7× |
| Sort | 1M | 14.0 ms | 9.2 ms | 1.5× |
| Normal CDF | 1M | 31.9 ms | 11.1 ms | 2.9× |
| `tanh` with tangent | 1M | 43.6 ms | 3.6 ms | 12× |
| `f16` dot | 1M | 6.1 ms | 0.26 ms | 24× |
| `f16` sum | 1M | 3.8 ms | 0.12 ms | 31× |
| `bf16` dot | 1M | 1.7 ms | 0.39 ms | 4.2× |
| Tensor sum, last axis | 64×32×32 | 162 µs | 50 µs | 3.2× |
| Tensor sum, every axis | 64×32×32 | 239 µs | 4.1 µs | 58× |
| Tensor argmax, last axis | 64×32×32 | 175 µs | 86 µs | 2.0× |
| CSR times vector | 65,536 rows | 385 µs | 131 µs | 2.9× |
| Element operator | 65,536 rows | 743 µs | 287 µs | 2.6× |

Matrix products gain only where a side is not a multiple of eight. On one thread a
31×31×31 product is 2.8× faster and 127×127×127 is 1.7×. A 128×128×128 product is
unchanged.

## Design

- **Correlations** hold a block of output rows in registers. Edge columns use masked
  loads, so a term outside the input is left out and never multiplied by zero.
- **Transposes** move 8×8 `f32` or 4×4 `f64` squares in tiles and prefetch the next
  lines. Permuted tensors use them too.
- **FFTs** of power of two lengths pair their stages and cache their twiddles per
  thread, up to 65,536 points.
- **Compact types** fold in `f32` over four AVX2 vectors.
- **Axis folds** use the whole slice kernels where elements are adjacent.
- **Sorts** of 512 or more plain floats use a radix sort in the same total order. It
  needs a second buffer the size of the input.
- **Derivatives** evaluate their functions a block at a time.
- **Fresh outputs** are zeroed a window at a time, just before the kernel fills them.
- **Threads** now also split distributions, `pow`, tangents, CSR and element products.

## Rounding

Results are the same bit for bit, with these exceptions:

- Axis sums and variances over adjacent elements add several partial sums, as
  `Vector::sum` already did.
- `f16` and `bf16` dots and sums on x86-64 do the same. Dots also use FMA.

`tests/host_paths.rs` checks each path against its definition. The elementary functions
matched the old build on 42.5 million inputs spread evenly over every `f32` bit
pattern. Sine, cosine and tangent were compared below 8192 in magnitude.

## Known limits

- The fused `f16` program of 1M elements reads up to 1.7× slower on one thread in
  `nn_ops`. Its kernel did not change. Over 40 buffer placements the new build was
  faster, with a median of 0.92 ms against 1.27 to 1.39 ms, so the row depends on where
  its buffers land.
- The `conjugate then dot` row of `complex dotc` is 12% slower. This is unresolved. Its
  code did not change.
- `permute(2, 0, 1)` gains little. Its output rows are 8 KB apart and compete for the same
  cache sets.
- The AVX-512 paths could not be run on this machine. The AArch64 and macOS builds were
  type checked but not run. The Metal kernels did not change.
