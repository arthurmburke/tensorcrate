// A Stockham FFT of a power-of-two length, a few digits of the index at a time.
//
// One pass takes a transform of length `radix` down every column of the input
// seen as `radix × (count / radix)`, and leaves the result where the next pass,
// or the caller, wants it: the output of the last is in order, so nothing is
// ever bit-reversed. A threadgroup does `columns` neighbouring columns at once,
// so its reads and writes are runs of that many elements.
//
// Within the threadgroup a column's transform is itself a few Stockham stages
// of radix 16 and at most one smaller, through threadgroup memory.
//
// An inverse is the forward transform between two conjugations.

#define FFT_POINTS 4096
#define FFT_WIDTH 16

// Every length is a power of two and given by its logarithm, so that indices
// are shifted and masked rather than divided.
struct FftLayout {
    uint count;
    uint radix;      // length of this pass's transforms
    uint columns;    // transforms per threadgroup
    uint span;       // product of the radices of the passes before
    uint inverse;
};

inline float2 complex_mul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// exp(−2πi · k / 2ⁿ), for k < 2ⁿ. The argument of the half-turn functions is
// formed without rounding while k fits 24 bits.
inline float2 fft_root(uint k, uint n) {
    float x = ldexp(float(k), 1 - int(n));
    return float2(cospi(x), -sinpi(x));
}

// Multiply `v[m]` by `w(m·k)` for `w(k) = exp(−2πi · k / 2ⁿ)`, where R·k ≤ 2ⁿ.
// The powers of two are evaluated and the rest are products of at most four of
// them, which costs a rounding or two and a quarter of the evaluations.
template <uint R>
inline void fft_twiddle(thread float2* v, uint k, uint n) {
    float2 w[R];
    for (uint m = 1; m < R; m++) {
        uint low = m & (m - 1);
        if (low == 0) {
            w[m] = fft_root(m * k, n);
        } else {
            w[m] = complex_mul(w[low], w[m - low]);
        }
        v[m] = complex_mul(v[m], w[m]);
    }
}

inline void fft4(thread float2& a, thread float2& b, thread float2& c, thread float2& d) {
    float2 s = a + c, t = a - c, u = b + d, v = b - d;
    v = float2(v.y, -v.x);
    a = s + u;
    b = t + v;
    c = s - u;
    d = t - v;
}

// The transform of `v[0..R]`, in order.
template <uint R>
inline void fft_butterfly(thread float2* v) {
    const float h = M_SQRT1_2_F;
    if (R == 2) {
        float2 a = v[0];
        v[0] = a + v[1];
        v[1] = a - v[1];
    } else if (R == 4) {
        fft4(v[0], v[1], v[2], v[3]);
    } else if (R == 8) {
        fft4(v[0], v[2], v[4], v[6]);
        fft4(v[1], v[3], v[5], v[7]);
        float2 e[4] = { v[0], v[2], v[4], v[6] };
        float2 o[4] = {
            v[1],
            h * float2(v[3].x + v[3].y, v[3].y - v[3].x),
            float2(v[5].y, -v[5].x),
            h * float2(v[7].y - v[7].x, -v[7].x - v[7].y)
        };
        for (uint k = 0; k < 4; k++) {
            v[k] = e[k] + o[k];
            v[k + 4] = e[k] - o[k];
        }
    } else {
        const float c = 0.92387953251128674f;
        const float s = 0.38268343236508977f;
        for (uint i = 0; i < 4; i++) {
            fft4(v[i], v[i + 4], v[i + 8], v[i + 12]);
        }
        // v[i + 4k] by the 16th root to the i·k.
        v[5] = complex_mul(v[5], float2(c, -s));
        v[6] = h * float2(v[6].x + v[6].y, v[6].y - v[6].x);
        v[7] = complex_mul(v[7], float2(s, -c));
        v[9] = h * float2(v[9].x + v[9].y, v[9].y - v[9].x);
        v[10] = float2(v[10].y, -v[10].x);
        v[11] = h * float2(v[11].y - v[11].x, -v[11].x - v[11].y);
        v[13] = complex_mul(v[13], float2(s, -c));
        v[14] = h * float2(v[14].y - v[14].x, -v[14].x - v[14].y);
        v[15] = complex_mul(v[15], float2(-c, s));
        float2 w[16];
        for (uint k = 0; k < 4; k++) {
            fft4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
            for (uint l = 0; l < 4; l++) {
                w[k + 4 * l] = v[4 * k + l];
            }
        }
        for (uint k = 0; k < 16; k++) {
            v[k] = w[k];
        }
    }
}

// One stage of radix `R` over the threadgroup's columns, 2^`inner` being the
// product of the radices of the stages before it. The first reads the pass's
// input and applies the pass's own twiddles; the last writes its output.
template <uint R>
inline void fft_stage(
    device const float2* input,
    device float2* output,
    threadgroup float2* points,
    constant FftLayout& layout,
    uint inner,
    uint group,
    uint tid)
{
    const uint bits = ctz(R);
    const uint radix = layout.radix;
    const uint columns = layout.columns;
    const uint span = layout.span;
    const uint total = radix + columns;
    const uint threads = max(total, 4u) - 4;
    const uint across = radix - bits;
    const uint butterflies = 1u << (total - bits);
    const bool first = inner == 0;
    const bool last = inner + bits == radix;
    const bool conjugate_in = layout.inverse && span == 0;
    const bool scale_out = layout.inverse && span + radix == layout.count;
    // Neighbouring threads take neighbouring columns, which is how the input
    // and all but the first pass's output lie; that one's columns are apart
    // and its rows together.
    const bool by_row = last && !first && span == 0;

    // A thread holds sixteen points: a butterfly of radix 16 or several
    // smaller ones. Only a transform shorter than that has fewer.
    float2 v[FFT_WIDTH];
    for (uint i = 0; i < FFT_WIDTH / R; i++) {
        uint q = tid + (i << threads);
        if (q >= butterflies) {
            break;
        }
        uint c = by_row ? q >> across : q & ((1u << columns) - 1);
        uint j = by_row ? q & ((1u << across) - 1) : q >> columns;
        uint column = (group << columns) + c;
        uint phase = column & ((1u << span) - 1);
        thread float2* x = v + i * R;
        if (first) {
            for (uint m = 0; m < R; m++) {
                x[m] = input[column + ((j + (m << across)) << (layout.count - radix))];
                if (conjugate_in) {
                    x[m].y = -x[m].y;
                }
            }
            if (span > 0) {
                fft_twiddle<R>(x, phase, span + bits);
                float2 w = fft_root(j * phase, span + radix);
                for (uint m = 0; m < R; m++) {
                    x[m] = complex_mul(x[m], w);
                }
            }
        } else {
            for (uint m = 0; m < R; m++) {
                x[m] = points[((j + (m << across)) << columns) + c];
            }
            fft_twiddle<R>(x, j & ((1u << inner) - 1), inner + bits);
        }
        fft_butterfly<R>(x);
    }
    if (!last) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < FFT_WIDTH / R; i++) {
        uint q = tid + (i << threads);
        if (q >= butterflies) {
            break;
        }
        uint c = by_row ? q >> across : q & ((1u << columns) - 1);
        uint j = by_row ? q & ((1u << across) - 1) : q >> columns;
        uint column = (group << columns) + c;
        uint phase = column & ((1u << span) - 1);
        uint within = j & ((1u << inner) - 1);
        thread float2* x = v + i * R;
        for (uint m = 0; m < R; m++) {
            uint row = ((j - within) << bits) + within + (m << inner);
            if (last) {
                float2 y = x[m];
                if (scale_out) {
                    y = float2(y.x, -y.y) * ldexp(1.0f, -int(layout.count));
                }
                output[((column - phase) << radix) + phase + (row << span)] = y;
            } else {
                points[(row << columns) + c] = x[m];
            }
        }
    }
    if (!last) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void fft_pass(
    device const float2* input  [[buffer(0)]],
    device float2* output       [[buffer(1)]],
    constant FftLayout& layout  [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    threadgroup float2 points[FFT_POINTS];
    // The smaller radix goes first, where a stage has no twiddles of its own.
    uint inner = 0;
    switch (layout.radix % 4) {
        case 1: fft_stage<2>(input, output, points, layout, 0, group, tid); inner = 1; break;
        case 2: fft_stage<4>(input, output, points, layout, 0, group, tid); inner = 2; break;
        case 3: fft_stage<8>(input, output, points, layout, 0, group, tid); inner = 3; break;
        default: break;
    }
    for (; inner < layout.radix; inner += 4) {
        fft_stage<16>(input, output, points, layout, inner, group, tid);
    }
}
