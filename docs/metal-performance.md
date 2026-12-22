# Metal primitive performance

Measured on an Apple M5 Max (40 GPU cores) with
`cargo bench --bench nn_ops -- primitives`. Times are medians for `f32`.
Pipelined rows queue many calls and wait once. Blocking rows wait after every
call.

## Results

| Operation | Size | Mode | Before | After | Speedup |
|---|---|---|---:|---:|---:|
| Sort | 1,000 | pipelined | 201.5 µs | 4.2 µs | 47× |
| Sort | 1M | pipelined | 2.48 ms | 0.18 ms | 14× |
| Sort | 16M | pipelined | 60.8 ms | 2.27 ms | 27× |
| Prefix sum | 1M | pipelined | 215 µs | 21 µs | 10× |
| Prefix sum | 16M | pipelined | 6.61 ms | 0.40 ms | 17× |
| Complex FFT | 65,536 | pipelined | 19.9 µs | 6.1 µs | 3.2× |
| Complex FFT | 4M | pipelined | 3.17 ms | 0.38 ms | 8.4× |
| Sum | 16M | blocking | 513 µs | 269 µs | 1.9× |
| Dot | 16M | blocking | 700 µs | 276 µs | 2.5× |
| Mean and variance | 65,536 | blocking | 263 µs | 145 µs | 1.8× |
| Mean and variance | 16M | blocking | 981 µs | 392 µs | 2.5× |
| Permute (2, 0, 1) | 16M | pipelined | 759 µs | 252 µs | 3.0× |
| Broadcast add | 16M | pipelined | 293 µs | 243 µs | 1.2× |
| Sum of last axis | 16M | pipelined | 154 µs | 96 µs | 1.6× |

The dot row multiplies a vector by itself, so it reads one buffer.

## Design

- **Folds and scans** give each SIMD group a contiguous slice and combine the
  slices in a second dispatch. A scan reads its input twice, whatever its
  length. Mean and variance wait for the GPU once instead of twice.
- **Sort** is a stable radix sort of eight-bit digits. It takes four passes for
  `f32` and two for `f16` and `bf16`. It needs no padding, so it never waits for
  the GPU. A buffer of up to 4,096 elements sorts in one dispatch.
- **FFT** is a Stockham transform with radix-16 stages in threadgroup memory. It
  takes one dispatch up to 4,096 points and three at 16M. Its RMS error at 4M
  points fell from 4.5e-7 to 2.0e-7.
- **Strided kernels** take the last two coordinates from the dispatch grid
  instead of dividing for them.
- **Views** converted to the backend they are already on are copied once instead
  of twice.

## Known regression

Status: unresolved.

A single blocking call on about 1,000 elements is slower for two operations.
The FFT of 1,024 points went from about 146 µs to 195 µs. The prefix sum of
1,000 elements went from about 143 µs to 175 µs. Three alternating runs of the
old and new builds agreed.

The same calls are two to three times faster when pipelined, so the extra time
is in the round trip and not in the kernels. Some small blocking calls whose
kernels did not change also moved between builds. The cause is not known.

## Round trips

Any blocking call costs at least 130 µs on this machine. About 80 µs passes
between the commit and the start of the kernel, and about 48 µs between its end
and the CPU waking. Polling a shared event saved 5% to 17% and occupied a CPU
core, so it was not adopted. Keep chains resident and read back once.
