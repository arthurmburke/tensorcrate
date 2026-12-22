// A stable least-significant-digit radix sort of eight-bit digits.
//
// Elements sort by an unsigned key that orders floats in IEEE total order — the
// order `f32::total_cmp` gives, so this sort agrees with the CPU one on NaNs
// and on -0.0 and not only on ordinary values. A key determines its element, so
// the passes move keys alone: the first pass forms them and the last undoes it.
//
// Each pass counts the digits of every block of keys, scans the counts to find
// where each block's share of each digit goes, and then moves the keys. A
// buffer of one block takes all its passes in threadgroup memory instead.

#define SORT_BLOCK 4096
#define SORT_THREADS 256
#define SORT_SIMDS 8
#define SORT_ROWS (SORT_BLOCK / SORT_THREADS)
#define SORT_DIGITS 256

struct SortLayout {
    uint count;
    uint blocks;
    uint shift;        // of this pass's digit
    uint first;        // whether the input holds elements rather than keys
    uint last;         // whether the output does
    uint descending;
};

// Positive floats already compare correctly as integers once the sign bit is
// set; negative ones need every bit inverted, which both flips the sign bit and
// reverses the magnitude. Inverting the whole key reverses the order.
template <typename K>
inline K sort_key(K bits, bool descending) {
    const K sign = K(1) << (sizeof(K) * 8 - 1);
    K key = (bits & sign) ? K(~bits) : K(bits | sign);
    return descending ? K(~key) : key;
}

template <typename K>
inline K sort_element(K key, bool descending) {
    const K sign = K(1) << (sizeof(K) * 8 - 1);
    key = descending ? K(~key) : key;
    return (key & sign) ? K(key & K(~sign)) : K(~key);
}

// Counts of each block's digits: `counts[d · blocks + b]`, so that a scan of
// the whole table orders by digit first and block second.
template <typename K>
kernel void sort_count(
    device const K* input        [[buffer(0)]],
    device uint* counts          [[buffer(1)]],
    constant SortLayout& layout  [[buffer(2)]],
    uint block [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint digits[SORT_DIGITS];
    atomic_store_explicit(&digits[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < SORT_ROWS; r++) {
        uint at = block * SORT_BLOCK + r * SORT_THREADS + tid;
        if (at < layout.count) {
            K key = input[at];
            if (layout.first) {
                key = sort_key(key, layout.descending);
            }
            uint digit = (uint(key) >> layout.shift) & (SORT_DIGITS - 1);
            atomic_fetch_add_explicit(&digits[digit], 1, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    counts[tid * layout.blocks + block] =
        atomic_load_explicit(&digits[tid], memory_order_relaxed);
}

// The total of each unit of the counts, as `fold_units` for `uint`.
kernel void sort_total(
    device const uint* counts    [[buffer(0)]],
    device uint* totals          [[buffer(1)]],
    constant ScanLayout& layout  [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd  [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint u = group * simds + simd;
    uint begin = u * layout.unit;
    if (begin >= layout.count) {
        return;
    }
    uint last = min(begin + layout.unit, layout.count);
    uint total = 0;
    for (uint at = begin + lane; at < last; at += 32) {
        total += counts[at];
    }
    total = simd_sum(total);
    if (lane == 0) {
        totals[u] = total;
    }
}

template [[host_name("scan_units_u32")]] kernel void scan_units<uint, uint>(
    device const uint*, device uint*, device const uint*, constant ScanLayout&,
    uint, uint, uint, uint);

// Threadgroup memory of one block's ordering by a digit.
struct SortScratch {
    uint keys[SORT_BLOCK];
    ushort offsets[SORT_SIMDS][SORT_DIGITS];
    ushort starts[SORT_DIGITS];
    ushort totals[SORT_SIMDS];
};

// Order the threadgroup's keys by the digit at `shift`, stably, leaving them in
// `scratch.keys` and the first position of each digit in `scratch.starts`.
//
// The keys arrive `rows` to a thread: key `r` of lane `l` of SIMD group `s` is
// number `(s · rows + r) · 32 + l`. A SIMD group ranks a row of its keys at a
// time: ballots of the digit's bits find the lanes with equal digits, and a
// running count of its own gives how many came in earlier rows.
inline void sort_block(
    thread const uint (&keys)[SORT_ROWS],
    uint rows,
    uint shift,
    uint simd,
    uint lane,
    threadgroup SortScratch& scratch)
{
    uint tid = simd * 32 + lane;
    for (uint s = 0; s < SORT_SIMDS; s++) {
        scratch.offsets[s][tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ushort ranks[SORT_ROWS];
    uint below = (1u << lane) - 1;
    for (uint r = 0; r < rows; r++) {
        uint digit = (keys[r] >> shift) & (SORT_DIGITS - 1);
        uint same = 0xffffffffu;
        for (uint bit = 0; bit < 8; bit++) {
            bool set = (digit >> bit) & 1;
            uint ballot = uint(simd_vote::vote_t(simd_ballot(set)));
            same &= set ? ballot : ~ballot;
        }
        ushort before = scratch.offsets[simd][digit];
        ranks[r] = before + ushort(popcount(same & below));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if ((same & below) == 0) {
            scratch.offsets[simd][digit] = before + ushort(popcount(same));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread `tid` turns the counts of digit `tid` into positions: after every
    // smaller digit, and after the same digit of the SIMD groups before.
    ushort total = 0;
    ushort within[SORT_SIMDS];
    for (uint s = 0; s < SORT_SIMDS; s++) {
        within[s] = total;
        total += scratch.offsets[s][tid];
    }
    ushort start = simd_prefix_exclusive_sum(total);
    if (lane == 31) {
        scratch.totals[simd] = start + total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < simd; s++) {
        start += scratch.totals[s];
    }
    scratch.starts[tid] = start;
    for (uint s = 0; s < SORT_SIMDS; s++) {
        scratch.offsets[s][tid] = start + within[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0; r < rows; r++) {
        uint digit = (keys[r] >> shift) & (SORT_DIGITS - 1);
        scratch.keys[scratch.offsets[simd][digit] + ranks[r]] = keys[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The position in its block of key `r` of a thread.
inline uint sort_position(uint rows, uint r, uint simd, uint lane) {
    return (simd * rows + r) * 32 + lane;
}

// Load one block's keys. Past the end every bit is set, which no smaller digit
// can follow, so a stable pass keeps the padding behind every real key.
template <typename K>
inline void sort_load(
    device const K* input,
    constant SortLayout& layout,
    uint begin,
    uint rows,
    uint simd,
    uint lane,
    thread uint (&keys)[SORT_ROWS])
{
    for (uint r = 0; r < rows; r++) {
        uint at = begin + sort_position(rows, r, simd, lane);
        keys[r] = 0xffffffffu;
        if (at < layout.count) {
            K key = input[at];
            keys[r] = uint(layout.first ? sort_key(key, layout.descending) : key);
        }
    }
}

// Move every key to its place by one digit. `ends` is the inclusive scan of
// the counts. The block is ordered first, so that neighbouring threads write
// neighbouring keys.
template <typename K>
kernel void sort_scatter(
    device const K* input        [[buffer(0)]],
    device const uint* ends      [[buffer(1)]],
    constant SortLayout& layout  [[buffer(2)]],
    device K* output             [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]],
    uint simd  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup SortScratch scratch;
    uint begin = block * SORT_BLOCK;
    uint keys[SORT_ROWS];
    sort_load(input, layout, begin, SORT_ROWS, simd, lane, keys);
    sort_block(keys, SORT_ROWS, layout.shift, simd, lane, scratch);

    uint size = min(uint(SORT_BLOCK), layout.count - begin);
    for (uint r = 0; r < SORT_ROWS; r++) {
        uint at = r * SORT_THREADS + simd * 32 + lane;
        if (at < size) {
            uint key = scratch.keys[at];
            uint digit = (key >> layout.shift) & (SORT_DIGITS - 1);
            uint entry = digit * layout.blocks + block;
            uint start = entry > 0 ? ends[entry - 1] : 0;
            output[start + at - scratch.starts[digit]] =
                layout.last ? sort_element(K(key), layout.descending) : K(key);
        }
    }
}

// Every pass over a buffer of at most one block, in one threadgroup.
template <typename K>
kernel void sort_small(
    device const K* input        [[buffer(0)]],
    device K* output             [[buffer(1)]],
    constant SortLayout& layout  [[buffer(2)]],
    uint simd  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup SortScratch scratch;
    uint rows = (layout.count + SORT_THREADS - 1) / SORT_THREADS;
    uint keys[SORT_ROWS];
    sort_load(input, layout, 0, rows, simd, lane, keys);
    for (uint shift = 0; shift < sizeof(K) * 8; shift += 8) {
        sort_block(keys, rows, shift, simd, lane, scratch);
        for (uint r = 0; r < rows; r++) {
            keys[r] = scratch.keys[sort_position(rows, r, simd, lane)];
        }
    }
    for (uint r = 0; r < rows; r++) {
        uint at = sort_position(rows, r, simd, lane);
        if (at < layout.count) {
            output[at] = sort_element(K(keys[r]), layout.descending);
        }
    }
}

#define INSTANTIATE_SORT(K, S)                                                 \
template [[host_name("sort_count_" #S)]] kernel void sort_count<K>(            \
    device const K*, device uint*, constant SortLayout&, uint, uint);          \
template [[host_name("sort_scatter_" #S)]] kernel void sort_scatter<K>(        \
    device const K*, device const uint*, constant SortLayout&, device K*,      \
    uint, uint, uint);                                                         \
template [[host_name("sort_small_" #S)]] kernel void sort_small<K>(            \
    device const K*, device K*, constant SortLayout&, uint, uint);
INSTANTIATE_SORT(uint, x32)
INSTANTIATE_SORT(ushort, x16)
