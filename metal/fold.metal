// Whole-buffer folds and scans.
//
// One SIMD group owns a contiguous slice of the input, its `unit`, and streams
// it a row at a time: 32 lanes of four elements each. The lanes combine through
// SIMD-group operations, so nothing here needs threadgroup memory or a barrier.
// A second dispatch then folds the few thousand partial results.
//
// Accumulation is in `float` for every element type.

// The elements one row of a SIMD group reads. Must match `ROW` in `fold.rs`,
// which makes every unit a whole number of rows.
#define FOLD_ROW 128

// The four elements at `at`, with those past `count` replaced by `identity`.
template <typename T>
inline float4 fold_load(device const T* input, uint at, uint count, float identity) {
    if (count - at >= 4) {
        return float4(((device const vec<T, 4>*)(input + at))[0]);
    }
    float4 v = float4(identity);
    for (uint k = 0; at + k < count; k++) {
        v[k] = float(input[at + k]);
    }
    return v;
}

// Which elements a fold sums: they match `Folded` in `fold.rs`.
enum class FoldedOp : uint {
    Values = 0,      // op(x)
    Products = 1,    // Σ x·y
    Deviations = 2   // Σ (x − mean)², mean = total[0] / divisor
};

struct FoldLayout {
    uint count;
    uint unit;
    uint folded;     // `FoldedOp`
    uint op;         // `ReduceOp`; a sum unless `folded` is `Values`
    float divisor;   // a deviation's mean is `other[0] / divisor`
};

// `partials[u]` is the fold of `input[u·unit ..][..unit]`, one SIMD group per
// partial. `other` is the second factor of a product, or the unrounded total a
// deviation takes its mean from.
template <typename T, typename U>
kernel void fold_units(
    device const T* input        [[buffer(0)]],
    device const U* other        [[buffer(1)]],
    device float* partials       [[buffer(2)]],
    constant FoldLayout& layout  [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd  [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint u = group * simds + simd;
    uint count = layout.count;
    ulong begin = ulong(u) * layout.unit;
    if (begin >= count) {
        return;
    }
    uint first = uint(begin) + lane * 4;
    uint last = uint(begin) + min(layout.unit, count - uint(begin));
    ReduceOp op = static_cast<ReduceOp>(layout.op);

    float result;
    if (layout.folded == uint(FoldedOp::Products)) {
        float4 total = 0.0f;
        for (uint at = first; at < last; at += FOLD_ROW) {
            total += fold_load(input, at, count, 0.0f) * fold_load(other, at, count, 0.0f);
        }
        result = simd_sum((total.x + total.y) + (total.z + total.w));
    } else if (layout.folded == uint(FoldedOp::Deviations)) {
        float mean = float(other[0]) / layout.divisor;
        float4 total = 0.0f;
        for (uint at = first; at < last; at += FOLD_ROW) {
            float4 d = fold_load(input, at, count, mean) - mean;
            total += d * d;
        }
        result = simd_sum((total.x + total.y) + (total.z + total.w));
    } else if (op == ReduceOp::Sum) {
        float4 total = 0.0f;
        for (uint at = first; at < last; at += FOLD_ROW) {
            total += fold_load(input, at, count, 0.0f);
        }
        result = simd_sum((total.x + total.y) + (total.z + total.w));
    } else {
        // An extreme starts from the identity, and a NaN loses to any number.
        float identity = reduce_identity(op);
        float4 most = identity;
        for (uint at = first; at < last; at += FOLD_ROW) {
            float4 v = fold_load(input, at, count, identity);
            bool4 number = (as_type<uint4>(v) & 0x7fffffffu) <= 0x7f800000u;
            v = select(float4(identity), v, number);
            most = op == ReduceOp::Min ? min(most, v) : max(most, v);
        }
        result = op == ReduceOp::Min
            ? simd_min(min(min(most.x, most.y), min(most.z, most.w)))
            : simd_max(max(max(most.x, most.y), max(most.z, most.w)));
    }
    if (simd_is_first()) {
        partials[u] = result;
    }
}

#define INSTANTIATE_FOLD(T, U, NAME)                                           \
template [[host_name(NAME)]] kernel void fold_units<T, U>(                     \
    device const T*, device const U*, device float*, constant FoldLayout&,     \
    uint, uint, uint, uint);
// Deviations read the total they take their mean from as `float`, whatever
// they fold; for `float` that is the same kernel.
INSTANTIATE_FOLD(float, float, "fold_units_f32")
INSTANTIATE_FOLD(half, half, "fold_units_f16")
INSTANTIATE_FOLD(half, float, "fold_deviations_f16")
INSTANTIATE_FOLD(bfloat, bfloat, "fold_units_bf16")
INSTANTIATE_FOLD(bfloat, float, "fold_deviations_bf16")

struct ScanLayout {
    uint count;
    uint unit;
    uint carried;    // whether `carries` holds the scan of the units before
};

// An inclusive scan of each unit, one SIMD group per unit, starting from the
// total of every element before it: `carries[u − 1]`, the inclusive scan of the
// units' own totals. With one unit and nothing carried this is a whole scan,
// which is how the units' totals are themselves scanned.
//
// `A` is the accumulator: `float` for a tensor, `uint` for the digit counts of
// a sort. Each running total rounds to the element type once.
template <typename T, typename A>
kernel void scan_units(
    device const T* input        [[buffer(0)]],
    device T* output             [[buffer(1)]],
    device const A* carries      [[buffer(2)]],
    constant ScanLayout& layout  [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd  [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint u = group * simds + simd;
    uint count = layout.count;
    ulong begin = ulong(u) * layout.unit;
    if (begin >= count) {
        return;
    }
    uint start = uint(begin);
    uint last = start + min(layout.unit, count - start);
    A carry = layout.carried != 0 && u > 0 ? carries[u - 1] : A(0);
    // Every lane runs every row, whether or not it has elements in it: the
    // SIMD-group operations need them all.
    for (uint row = start; row < last; row += FOLD_ROW) {
        uint at = row + lane * 4;
        vec<A, 4> v = A(0);
        if (at < last) {
            if (last - at >= 4) {
                v = vec<A, 4>(((device const vec<T, 4>*)(input + at))[0]);
            } else {
                for (uint k = 0; at + k < last; k++) {
                    v[k] = A(input[at + k]);
                }
            }
        }
        v.y += v.x;
        v.z += v.y;
        v.w += v.z;
        A before = simd_prefix_exclusive_sum(v.w);
        A total = simd_broadcast(before + v.w, 31);
        v += carry + before;
        carry += total;
        if (at < last) {
            if (last - at >= 4) {
                ((device vec<T, 4>*)(output + at))[0] = vec<T, 4>(v);
            } else {
                for (uint k = 0; at + k < last; k++) {
                    output[at + k] = T(v[k]);
                }
            }
        }
    }
}

#define INSTANTIATE_SCAN(T, S)                                                 \
template [[host_name("scan_units_" #S)]] kernel void scan_units<T, float>(     \
    device const T*, device T*, device const float*, constant ScanLayout&,     \
    uint, uint, uint, uint);
FOR_EACH_ELEMENT(INSTANTIATE_SCAN)
