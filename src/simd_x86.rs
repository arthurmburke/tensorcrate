//! x86_64 SIMD kernels.
//!
//! Public entry points perform runtime selection once per operation. AVX2 with
//! FMA is used when available; SSE2 is the x86_64 baseline and keeps the SIMD
//! feature useful on older processors.
//!
//! The public functions are safe: each checks its slice lengths (and matrix
//! extents) before choosing an implementation. The `unsafe fn` bodies behind
//! them are unchecked and share one contract, stated on each as `# Safety`:
//! the CPU supports the function's `target_feature`, and the slices have the
//! lengths the safe entry point verified.

#![allow(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

macro_rules! x86_kernels {
    (
        mod $modname:ident, ty = $t:ty,
        avx_vec = $avx_vec:ty, avx_lanes = $avx_lanes:expr,
        avx_load = $avx_load:ident, avx_store = $avx_store:ident,
        avx_set1 = $avx_set1:ident, avx_zero = $avx_zero:ident,
        avx_add = $avx_add:ident, avx_sub = $avx_sub:ident,
        avx_mul = $avx_mul:ident, avx_div = $avx_div:ident,
        avx_fma = $avx_fma:ident, avx_sqrt = $avx_sqrt:ident,
        avx_min = $avx_min:ident, avx_max = $avx_max:ident,
        avx_and = $avx_and:ident, avx_andnot = $avx_andnot:ident, avx_or = $avx_or:ident,
        avx_cmp = $avx_cmp:ident, avx_blend = $avx_blend:ident,
        avx_movemask = $avx_movemask:ident,
        avx_maskload = $avx_maskload:ident, avx_maskstore = $avx_maskstore:ident,
        mask = $mask:ty,
        sse_vec = $sse_vec:ty, sse_lanes = $sse_lanes:expr,
        sse_load = $sse_load:ident, sse_store = $sse_store:ident,
        sse_set1 = $sse_set1:ident, sse_zero = $sse_zero:ident,
        sse_add = $sse_add:ident, sse_sub = $sse_sub:ident,
        sse_mul = $sse_mul:ident, sse_div = $sse_div:ident, sse_sqrt = $sse_sqrt:ident,
        sse_min = $sse_min:ident, sse_max = $sse_max:ident,
        sse_and = $sse_and:ident, sse_andnot = $sse_andnot:ident, sse_or = $sse_or:ident,
        sse_cmplt = $sse_cmplt:ident, sse_cmple = $sse_cmple:ident,
        sse_cmpunord = $sse_cmpunord:ident
    ) => {
        pub mod $modname {
            use core::arch::x86_64::*;
            use std::arch::is_x86_feature_detected;

            use crate::simd::contract;
            use crate::tensors::{BinaryOp, Compare, Reduce};

            /// Lanes used by the preferred AVX2 implementation.
            pub const LANES: usize = $avx_lanes;

            #[inline]
            fn has_avx2_fma() -> bool {
                is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
            }

            #[inline]
            fn has_avx2() -> bool {
                is_x86_feature_detected!("avx2")
            }

            #[inline]
            pub fn dot(a: &[$t], b: &[$t]) -> $t {
                contract::same_len("dot", &[a.len(), b.len()]);
                if has_avx2_fma() {
                    unsafe { dot_avx(a, b) }
                } else {
                    unsafe { dot_sse(a, b) }
                }
            }

            /// # Safety
            ///
            /// The CPU must support `avx2` and `fma`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "avx2,fma")]
            unsafe fn dot_avx(a: &[$t], b: &[$t]) -> $t {
                dot_block_avx::<1>(a.as_ptr(), b)[0]
            }

            /// The dot products of `ROWS` adjacent rows with `b`, each summed as
            /// [`dot`] sums it alone. Several at once keep the multipliers busy
            /// while each row's four sums wait on themselves.
            ///
            /// # Safety
            ///
            /// The CPU must support `avx2` and `fma`, and `rows` must hold `ROWS`
            /// rows of `b.len()` elements.
            #[inline]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn dot_block_avx<const ROWS: usize>(rows: *const $t, b: &[$t]) -> [$t; ROWS] {
                let n = b.len();
                let mut i = 0;
                let mut acc = [[$avx_zero(); 4]; ROWS];
                while i + 4 * $avx_lanes <= n {
                    for lane in 0..4 {
                        let offset = i + lane * $avx_lanes;
                        let vb = $avx_load(b.as_ptr().add(offset));
                        for (r, acc) in acc.iter_mut().enumerate() {
                            let va = $avx_load(rows.add(r * n + offset));
                            acc[lane] = $avx_fma(va, vb, acc[lane]);
                        }
                    }
                    i += 4 * $avx_lanes;
                }
                let mut sums = [0 as $t; ROWS];
                for (r, (sum, acc)) in sums.iter_mut().zip(acc).enumerate() {
                    let a = rows.add(r * n);
                    let total = $avx_add($avx_add(acc[0], acc[1]), $avx_add(acc[2], acc[3]));
                    let mut lanes = [0 as $t; $avx_lanes];
                    $avx_store(lanes.as_mut_ptr(), total);
                    *sum = lanes.into_iter().sum();
                    let mut i = i;
                    while i + $avx_lanes <= n {
                        let product = $avx_mul($avx_load(a.add(i)), $avx_load(b.as_ptr().add(i)));
                        $avx_store(lanes.as_mut_ptr(), product);
                        *sum += lanes.into_iter().sum::<$t>();
                        i += $avx_lanes;
                    }
                    while i < n {
                        *sum += *a.add(i) * *b.get_unchecked(i);
                        i += 1;
                    }
                }
                sums
            }

            /// `put(row, a[row]·b)` for every row of `a`, each product bit for bit
            /// what [`dot`] gives.
            #[inline]
            pub fn dot_rows(a: &[$t], b: &[$t], rows: usize, mut put: impl FnMut(usize, $t)) {
                assert_eq!(
                    rows.checked_mul(b.len()),
                    Some(a.len()),
                    "simd::dot_rows: matrix length"
                );
                let n = b.len();
                let mut row = 0;
                if has_avx2_fma() {
                    while row + 3 <= rows {
                        // SAFETY: the features were just detected, and three rows
                        // from `row` on lie within `a`.
                        let sums = unsafe { dot_block_avx::<3>(a.as_ptr().add(row * n), b) };
                        for (r, sum) in sums.into_iter().enumerate() {
                            put(row + r, sum);
                        }
                        row += 3;
                    }
                }
                for row in row..rows {
                    put(row, dot(&a[row * n..(row + 1) * n], b));
                }
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "sse2")]
            unsafe fn dot_sse(a: &[$t], b: &[$t]) -> $t {
                let mut i = 0;
                let mut acc: [$sse_vec; 4] = [$sse_zero(); 4];
                while i + 4 * $sse_lanes <= a.len() {
                    for lane in 0..4 {
                        let offset = i + lane * $sse_lanes;
                        let product = $sse_mul(
                            $sse_load(a.as_ptr().add(offset)),
                            $sse_load(b.as_ptr().add(offset)),
                        );
                        acc[lane] = $sse_add(acc[lane], product);
                    }
                    i += 4 * $sse_lanes;
                }
                let total = $sse_add($sse_add(acc[0], acc[1]), $sse_add(acc[2], acc[3]));
                let mut lanes = [0 as $t; $sse_lanes];
                $sse_store(lanes.as_mut_ptr(), total);
                let mut sum: $t = lanes.into_iter().sum();
                while i + $sse_lanes <= a.len() {
                    let product =
                        $sse_mul($sse_load(a.as_ptr().add(i)), $sse_load(b.as_ptr().add(i)));
                    $sse_store(lanes.as_mut_ptr(), product);
                    sum += lanes.into_iter().sum::<$t>();
                    i += $sse_lanes;
                }
                while i < a.len() {
                    sum += *a.get_unchecked(i) * *b.get_unchecked(i);
                    i += 1;
                }
                sum
            }

            #[inline]
            pub fn elementwise(a: &[$t], b: &[$t], op: BinaryOp, out: &mut [$t]) {
                let n = a.len();
                contract::same_len("elementwise", &[n, b.len(), out.len()]);
                // SAFETY: the lengths agree, and `out` is a distinct borrow.
                unsafe { elementwise_raw(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), n, op) };
            }

            /// [`elementwise`] into the left operand: `a = a op b`.
            #[inline]
            pub fn elementwise_assign(a: &mut [$t], b: &[$t], op: BinaryOp) {
                let n = a.len();
                contract::same_len("elementwise_assign", &[n, b.len()]);
                let a = a.as_mut_ptr();
                // SAFETY: the lengths agree and `b` is a distinct borrow. Every
                // vector is loaded before the result that replaces it is
                // stored, so `out` may equal `a`.
                unsafe { elementwise_raw(a, b.as_ptr(), a, n, op) };
            }

            /// # Safety
            ///
            /// `a` and `b` must be valid for reads and `out` for writes of `n`
            /// elements. `out` may equal `a` but must not otherwise
            /// overlap an operand.
            #[inline]
            unsafe fn elementwise_raw(
                a: *const $t,
                b: *const $t,
                out: *mut $t,
                n: usize,
                op: BinaryOp,
            ) {
                unsafe {
                    if op == BinaryOp::Rem {
                        scalar_elementwise(a, b, op, out, n, 0);
                    } else if has_avx2() {
                        elementwise_avx(a, b, op, out, n);
                    } else {
                        elementwise_sse(a, b, op, out, n);
                    }
                }
            }

            /// # Safety
            ///
            /// The CPU must support `avx2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "avx2")]
            unsafe fn elementwise_avx(
                a: *const $t,
                b: *const $t,
                op: BinaryOp,
                out: *mut $t,
                n: usize,
            ) {
                let mut i = 0;
                specialize_binary!(op, OP => {
                while i + $avx_lanes <= n {
                    let va = $avx_load(a.add(i));
                    let vb = $avx_load(b.add(i));
                    let result = match OP {
                        BinaryOp::Add => $avx_add(va, vb),
                        BinaryOp::Sub => $avx_sub(va, vb),
                        BinaryOp::Mul => $avx_mul(va, vb),
                        BinaryOp::Div => $avx_div(va, vb),
                        BinaryOp::Rem => unreachable!(),
                    };
                    $avx_store(out.add(i), result);
                    i += $avx_lanes;
                }
                });
                scalar_elementwise(a, b, op, out, n, i);
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "sse2")]
            unsafe fn elementwise_sse(
                a: *const $t,
                b: *const $t,
                op: BinaryOp,
                out: *mut $t,
                n: usize,
            ) {
                let mut i = 0;
                specialize_binary!(op, OP => {
                while i + $sse_lanes <= n {
                    let va = $sse_load(a.add(i));
                    let vb = $sse_load(b.add(i));
                    let result = match OP {
                        BinaryOp::Add => $sse_add(va, vb),
                        BinaryOp::Sub => $sse_sub(va, vb),
                        BinaryOp::Mul => $sse_mul(va, vb),
                        BinaryOp::Div => $sse_div(va, vb),
                        BinaryOp::Rem => unreachable!(),
                    };
                    $sse_store(out.add(i), result);
                    i += $sse_lanes;
                }
                });
                scalar_elementwise(a, b, op, out, n, i);
            }

            unsafe fn scalar_elementwise(
                a: *const $t,
                b: *const $t,
                op: BinaryOp,
                out: *mut $t,
                n: usize,
                start: usize,
            ) {
                for i in start..n {
                    *out.add(i) = match op {
                        BinaryOp::Add => *a.add(i) + *b.add(i),
                        BinaryOp::Sub => *a.add(i) - *b.add(i),
                        BinaryOp::Mul => *a.add(i) * *b.add(i),
                        BinaryOp::Div => *a.add(i) / *b.add(i),
                        BinaryOp::Rem => *a.add(i) % *b.add(i),
                    };
                }
            }

            #[inline]
            pub fn broadcast(
                values: &[$t],
                scalar: $t,
                op: BinaryOp,
                scalar_left: bool,
                out: &mut [$t],
            ) {
                let n = values.len();
                contract::same_len("broadcast", &[n, out.len()]);
                // SAFETY: the lengths agree, and `out` is a distinct borrow.
                unsafe {
                    broadcast_raw(
                        values.as_ptr(),
                        scalar,
                        op,
                        scalar_left,
                        out.as_mut_ptr(),
                        n,
                    )
                };
            }

            /// [`broadcast`] in place.
            #[inline]
            pub fn broadcast_assign(
                values: &mut [$t],
                scalar: $t,
                op: BinaryOp,
                scalar_left: bool,
            ) {
                let (values, n) = (values.as_mut_ptr(), values.len());
                // SAFETY: every vector is loaded before the result that
                // replaces it is stored, so `out` may equal `values`.
                unsafe { broadcast_raw(values, scalar, op, scalar_left, values, n) };
            }

            /// # Safety
            ///
            /// `values` must be valid for reads and `out` for writes of `n`
            /// elements. `out` may equal `values` but must not otherwise
            /// overlap an operand.
            #[inline]
            unsafe fn broadcast_raw(
                values: *const $t,
                scalar: $t,
                op: BinaryOp,
                scalar_left: bool,
                out: *mut $t,
                n: usize,
            ) {
                unsafe {
                    if op == BinaryOp::Rem {
                        scalar_broadcast(values, scalar, op, scalar_left, out, n, 0);
                    } else if has_avx2() {
                        broadcast_avx(values, scalar, op, scalar_left, out, n);
                    } else {
                        broadcast_sse(values, scalar, op, scalar_left, out, n);
                    }
                }
            }

            /// # Safety
            ///
            /// The CPU must support `avx2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "avx2")]
            unsafe fn broadcast_avx(
                values: *const $t,
                scalar: $t,
                op: BinaryOp,
                scalar_left: bool,
                out: *mut $t,
                n: usize,
            ) {
                let scalar = $avx_set1(scalar);
                let mut i = 0;
                specialize_binary!(op, OP => {
                while i + $avx_lanes <= n {
                    let value = $avx_load(values.add(i));
                    let (lhs, rhs) = if scalar_left {
                        (scalar, value)
                    } else {
                        (value, scalar)
                    };
                    let result = match OP {
                        BinaryOp::Add => $avx_add(lhs, rhs),
                        BinaryOp::Sub => $avx_sub(lhs, rhs),
                        BinaryOp::Mul => $avx_mul(lhs, rhs),
                        BinaryOp::Div => $avx_div(lhs, rhs),
                        BinaryOp::Rem => unreachable!(),
                    };
                    $avx_store(out.add(i), result);
                    i += $avx_lanes;
                }
                });
                scalar_broadcast(values, scalar_value(scalar), op, scalar_left, out, n, i);
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "sse2")]
            unsafe fn broadcast_sse(
                values: *const $t,
                scalar_value_: $t,
                op: BinaryOp,
                scalar_left: bool,
                out: *mut $t,
                n: usize,
            ) {
                let scalar = $sse_set1(scalar_value_);
                let mut i = 0;
                specialize_binary!(op, OP => {
                while i + $sse_lanes <= n {
                    let value = $sse_load(values.add(i));
                    let (lhs, rhs) = if scalar_left {
                        (scalar, value)
                    } else {
                        (value, scalar)
                    };
                    let result = match OP {
                        BinaryOp::Add => $sse_add(lhs, rhs),
                        BinaryOp::Sub => $sse_sub(lhs, rhs),
                        BinaryOp::Mul => $sse_mul(lhs, rhs),
                        BinaryOp::Div => $sse_div(lhs, rhs),
                        BinaryOp::Rem => unreachable!(),
                    };
                    $sse_store(out.add(i), result);
                    i += $sse_lanes;
                }
                });
                scalar_broadcast(values, scalar_value_, op, scalar_left, out, n, i);
            }

            /// # Safety
            ///
            /// The CPU must support `avx2`.
            #[target_feature(enable = "avx2")]
            unsafe fn scalar_value(value: $avx_vec) -> $t {
                let mut lanes = [0 as $t; $avx_lanes];
                $avx_store(lanes.as_mut_ptr(), value);
                lanes[0]
            }

            unsafe fn scalar_broadcast(
                values: *const $t,
                scalar: $t,
                op: BinaryOp,
                scalar_left: bool,
                out: *mut $t,
                n: usize,
                start: usize,
            ) {
                for i in start..n {
                    let (lhs, rhs) = if scalar_left {
                        (scalar, *values.add(i))
                    } else {
                        (*values.add(i), scalar)
                    };
                    *out.add(i) = match op {
                        BinaryOp::Add => lhs + rhs,
                        BinaryOp::Sub => lhs - rhs,
                        BinaryOp::Mul => lhs * rhs,
                        BinaryOp::Div => lhs / rhs,
                        BinaryOp::Rem => lhs % rhs,
                    };
                }
            }

            /// The scalar definition of every comparison, for the ragged tail.
            #[inline]
            fn compare_values(op: Compare, a: $t, b: $t) -> $t {
                match op {
                    Compare::Min => a.min(b),
                    Compare::Max => a.max(b),
                    Compare::MaxShare => match a.partial_cmp(&b) {
                        Some(core::cmp::Ordering::Greater) => 1.0,
                        Some(core::cmp::Ordering::Less) => 0.0,
                        _ => 0.5,
                    },
                    Compare::Less => {
                        if a < b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    Compare::LessEqual => {
                        if a <= b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    Compare::Greater => {
                        if a > b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    Compare::GreaterEqual => {
                        if a >= b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                }
            }

            // `minps`/`maxps` return their *second* operand whenever the pair is
            // unordered, so they already agree with `f32::min` when the left
            // operand is the NaN and disagree when the right one is. Selecting
            // the left operand wherever the right is NaN patches exactly that
            // case, and leaves these matching the scalar loop on every input
            // but one: a `-0.0`/`+0.0` tie, where these answer with the second
            // operand's sign. IEEE 754 leaves that sign to the implementation
            // and the two zeros compare equal, so the fixup it would take is not
            // worth putting in the inner loop.
            //
            // aarch64 needs none of the NaN handling: `fminnm`/`fmaxnm` are the
            // IEEE `minNum`/`maxNum` that `f32::min` is defined as.
            /// # Safety
            ///
            /// The CPU must support `avx2`.
            #[inline]
            #[target_feature(enable = "avx2")]
            unsafe fn min_avx(a: $avx_vec, b: $avx_vec) -> $avx_vec {
                let unordered = $avx_cmp::<_CMP_UNORD_Q>(b, b);
                $avx_or(
                    $avx_and(unordered, a),
                    $avx_andnot(unordered, $avx_min(a, b)),
                )
            }

            /// # Safety
            ///
            /// The CPU must support `avx2`.
            #[inline]
            #[target_feature(enable = "avx2")]
            unsafe fn max_avx(a: $avx_vec, b: $avx_vec) -> $avx_vec {
                let unordered = $avx_cmp::<_CMP_UNORD_Q>(b, b);
                $avx_or(
                    $avx_and(unordered, a),
                    $avx_andnot(unordered, $avx_max(a, b)),
                )
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`.
            #[inline]
            #[target_feature(enable = "sse2")]
            unsafe fn min_sse(a: $sse_vec, b: $sse_vec) -> $sse_vec {
                let unordered = $sse_cmpunord(b, b);
                $sse_or(
                    $sse_and(unordered, a),
                    $sse_andnot(unordered, $sse_min(a, b)),
                )
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`.
            #[inline]
            #[target_feature(enable = "sse2")]
            unsafe fn max_sse(a: $sse_vec, b: $sse_vec) -> $sse_vec {
                let unordered = $sse_cmpunord(b, b);
                $sse_or(
                    $sse_and(unordered, a),
                    $sse_andnot(unordered, $sse_max(a, b)),
                )
            }

            /// One vector-wide comparison.
            ///
            /// The predicates use the *ordered* comparisons, so a NaN operand
            /// answers `0.0` — as `a < b` does in Rust. `Greater` and
            /// `GreaterEqual` are the same instructions with the operands
            /// swapped, which is why only the two `lt`/`le` intrinsics are
            /// threaded through.
            #[inline]
            #[target_feature(enable = "avx2")]
            unsafe fn compare_avx(op: Compare, a: $avx_vec, b: $avx_vec) -> $avx_vec {
                let one = $avx_set1(1.0);
                match op {
                    Compare::Min => min_avx(a, b),
                    Compare::Max => max_avx(a, b),
                    Compare::MaxShare => {
                        let greater = $avx_cmp::<_CMP_LT_OQ>(b, a);
                        let less = $avx_cmp::<_CMP_LT_OQ>(a, b);
                        let tie = $avx_andnot($avx_or(greater, less), $avx_set1(0.5));
                        $avx_or($avx_and(greater, one), tie)
                    }
                    Compare::Less => $avx_and($avx_cmp::<_CMP_LT_OQ>(a, b), one),
                    Compare::LessEqual => $avx_and($avx_cmp::<_CMP_LE_OQ>(a, b), one),
                    Compare::Greater => $avx_and($avx_cmp::<_CMP_LT_OQ>(b, a), one),
                    Compare::GreaterEqual => $avx_and($avx_cmp::<_CMP_LE_OQ>(b, a), one),
                }
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`.
            #[inline]
            #[target_feature(enable = "sse2")]
            unsafe fn compare_sse(op: Compare, a: $sse_vec, b: $sse_vec) -> $sse_vec {
                let one = $sse_set1(1.0);
                match op {
                    Compare::Min => min_sse(a, b),
                    Compare::Max => max_sse(a, b),
                    Compare::MaxShare => {
                        let greater = $sse_cmplt(b, a);
                        let less = $sse_cmplt(a, b);
                        let tie = $sse_andnot($sse_or(greater, less), $sse_set1(0.5));
                        $sse_or($sse_and(greater, one), tie)
                    }
                    Compare::Less => $sse_and($sse_cmplt(a, b), one),
                    Compare::LessEqual => $sse_and($sse_cmple(a, b), one),
                    Compare::Greater => $sse_and($sse_cmplt(b, a), one),
                    Compare::GreaterEqual => $sse_and($sse_cmple(b, a), one),
                }
            }

            /// Elementwise comparison of two slices.
            #[inline]
            pub fn compare(a: &[$t], b: &[$t], op: Compare, out: &mut [$t]) {
                let n = a.len();
                contract::same_len("compare", &[n, b.len(), out.len()]);
                // SAFETY: the lengths agree, and `out` is a distinct borrow.
                unsafe { compare_raw(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), n, op) };
            }

            /// [`compare`] into the left operand.
            #[inline]
            pub fn compare_assign(a: &mut [$t], b: &[$t], op: Compare) {
                let n = a.len();
                contract::same_len("compare_assign", &[n, b.len()]);
                let a = a.as_mut_ptr();
                // SAFETY: as in `elementwise_assign`.
                unsafe { compare_raw(a, b.as_ptr(), a, n, op) };
            }

            /// # Safety
            ///
            /// `a` and `b` must be valid for reads and `out` for writes of `n`
            /// elements. `out` may equal `a` but must not otherwise
            /// overlap an operand.
            #[inline]
            unsafe fn compare_raw(a: *const $t, b: *const $t, out: *mut $t, n: usize, op: Compare) {
                unsafe {
                    if has_avx2() {
                        compare_slices_avx(a, b, op, out, n);
                    } else {
                        compare_slices_sse(a, b, op, out, n);
                    }
                }
            }

            /// # Safety
            ///
            /// The CPU must support `avx2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "avx2")]
            unsafe fn compare_slices_avx(
                a: *const $t,
                b: *const $t,
                op: Compare,
                out: *mut $t,
                n: usize,
            ) {
                let mut i = 0;
                specialize_compare!(op, OP => {
                while i + $avx_lanes <= n {
                    let va = $avx_load(a.add(i));
                    let vb = $avx_load(b.add(i));
                    $avx_store(out.add(i), compare_avx(OP, va, vb));
                    i += $avx_lanes;
                }
                });
                scalar_compare(a, b, op, out, n, i);
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "sse2")]
            unsafe fn compare_slices_sse(
                a: *const $t,
                b: *const $t,
                op: Compare,
                out: *mut $t,
                n: usize,
            ) {
                let mut i = 0;
                specialize_compare!(op, OP => {
                while i + $sse_lanes <= n {
                    let va = $sse_load(a.add(i));
                    let vb = $sse_load(b.add(i));
                    $sse_store(out.add(i), compare_sse(OP, va, vb));
                    i += $sse_lanes;
                }
                });
                scalar_compare(a, b, op, out, n, i);
            }

            unsafe fn scalar_compare(
                a: *const $t,
                b: *const $t,
                op: Compare,
                out: *mut $t,
                n: usize,
                start: usize,
            ) {
                for i in start..n {
                    *out.add(i) = compare_values(op, *a.add(i), *b.add(i));
                }
            }

            /// Comparison against a splatted scalar. `scalar_left` selects the
            /// operand order, which matters for every op but `Min` and `Max`.
            #[inline]
            pub fn compare_scalar(
                values: &[$t],
                scalar: $t,
                op: Compare,
                scalar_left: bool,
                out: &mut [$t],
            ) {
                let n = values.len();
                contract::same_len("compare_scalar", &[n, out.len()]);
                // SAFETY: the lengths agree, and `out` is a distinct borrow.
                unsafe {
                    compare_scalar_raw(
                        values.as_ptr(),
                        scalar,
                        op,
                        scalar_left,
                        out.as_mut_ptr(),
                        n,
                    )
                };
            }

            /// [`compare_scalar`] in place.
            #[inline]
            pub fn compare_scalar_assign(
                values: &mut [$t],
                scalar: $t,
                op: Compare,
                scalar_left: bool,
            ) {
                let (values, n) = (values.as_mut_ptr(), values.len());
                // SAFETY: as in `broadcast_assign`.
                unsafe { compare_scalar_raw(values, scalar, op, scalar_left, values, n) };
            }

            /// # Safety
            ///
            /// `values` must be valid for reads and `out` for writes of `n`
            /// elements. `out` may equal `values` but must not otherwise
            /// overlap an operand.
            #[inline]
            unsafe fn compare_scalar_raw(
                values: *const $t,
                scalar: $t,
                op: Compare,
                scalar_left: bool,
                out: *mut $t,
                n: usize,
            ) {
                unsafe {
                    if has_avx2() {
                        compare_scalar_avx(values, scalar, op, scalar_left, out, n);
                    } else {
                        compare_scalar_sse(values, scalar, op, scalar_left, out, n);
                    }
                }
            }

            /// # Safety
            ///
            /// The CPU must support `avx2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "avx2")]
            unsafe fn compare_scalar_avx(
                values: *const $t,
                scalar: $t,
                op: Compare,
                scalar_left: bool,
                out: *mut $t,
                n: usize,
            ) {
                let splat = $avx_set1(scalar);
                let mut i = 0;
                // `min_avx` and `max_avx` patch only a NaN on the right, which a
                // number there rules out.
                if !scalar_left && !scalar.is_nan() && matches!(op, Compare::Min | Compare::Max) {
                    while i + $avx_lanes <= n {
                        let value = $avx_load(values.add(i));
                        let result = if op == Compare::Min {
                            $avx_min(value, splat)
                        } else {
                            $avx_max(value, splat)
                        };
                        $avx_store(out.add(i), result);
                        i += $avx_lanes;
                    }
                }
                specialize_compare!(op, OP => {
                while i + $avx_lanes <= n {
                    let value = $avx_load(values.add(i));
                    let (lhs, rhs) = if scalar_left {
                        (splat, value)
                    } else {
                        (value, splat)
                    };
                    $avx_store(out.add(i), compare_avx(OP, lhs, rhs));
                    i += $avx_lanes;
                }
                });
                scalar_compare_scalar(values, scalar, op, scalar_left, out, n, i);
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "sse2")]
            unsafe fn compare_scalar_sse(
                values: *const $t,
                scalar: $t,
                op: Compare,
                scalar_left: bool,
                out: *mut $t,
                n: usize,
            ) {
                let splat = $sse_set1(scalar);
                let mut i = 0;
                specialize_compare!(op, OP => {
                while i + $sse_lanes <= n {
                    let value = $sse_load(values.add(i));
                    let (lhs, rhs) = if scalar_left {
                        (splat, value)
                    } else {
                        (value, splat)
                    };
                    $sse_store(out.add(i), compare_sse(OP, lhs, rhs));
                    i += $sse_lanes;
                }
                });
                scalar_compare_scalar(values, scalar, op, scalar_left, out, n, i);
            }

            unsafe fn scalar_compare_scalar(
                values: *const $t,
                scalar: $t,
                op: Compare,
                scalar_left: bool,
                out: *mut $t,
                n: usize,
                start: usize,
            ) {
                for i in start..n {
                    let (lhs, rhs) = if scalar_left {
                        (scalar, *values.add(i))
                    } else {
                        (*values.add(i), scalar)
                    };
                    *out.add(i) = compare_values(op, lhs, rhs);
                }
            }

            /// Elementwise square root. `sqrtps`/`sqrtpd` are correctly
            /// rounded, so every lane agrees with the scalar `sqrt` bit for bit.
            #[inline]
            pub fn sqrt(values: &[$t], out: &mut [$t]) {
                contract::same_len("sqrt", &[values.len(), out.len()]);
                if has_avx2() {
                    unsafe { sqrt_avx(values, out) };
                } else {
                    unsafe { sqrt_sse(values, out) };
                }
            }

            /// # Safety
            ///
            /// The CPU must support `avx2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "avx2")]
            unsafe fn sqrt_avx(values: &[$t], out: &mut [$t]) {
                let mut i = 0;
                while i + $avx_lanes <= values.len() {
                    let value = $avx_load(values.as_ptr().add(i));
                    $avx_store(out.as_mut_ptr().add(i), $avx_sqrt(value));
                    i += $avx_lanes;
                }
                for i in i..values.len() {
                    out[i] = values[i].sqrt();
                }
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "sse2")]
            unsafe fn sqrt_sse(values: &[$t], out: &mut [$t]) {
                let mut i = 0;
                while i + $sse_lanes <= values.len() {
                    let value = $sse_load(values.as_ptr().add(i));
                    $sse_store(out.as_mut_ptr().add(i), $sse_sqrt(value));
                    i += $sse_lanes;
                }
                for i in i..values.len() {
                    out[i] = values[i].sqrt();
                }
            }

            /// Confine every element to `[low, high]`, in one pass.
            #[inline]
            pub fn clamp(values: &[$t], low: $t, high: $t, out: &mut [$t]) {
                let n = values.len();
                contract::same_len("clamp", &[n, out.len()]);
                // SAFETY: the lengths agree, and `out` is a distinct borrow.
                unsafe { clamp_raw(values.as_ptr(), low, high, out.as_mut_ptr(), n) };
            }

            /// [`clamp`] in place.
            #[inline]
            pub fn clamp_assign(values: &mut [$t], low: $t, high: $t) {
                let (values, n) = (values.as_mut_ptr(), values.len());
                // SAFETY: as in `broadcast_assign`.
                unsafe { clamp_raw(values, low, high, values, n) };
            }

            /// # Safety
            ///
            /// `values` must be valid for reads and `out` for writes of `n`
            /// elements. `out` may equal `values` but must not otherwise
            /// overlap an operand.
            #[inline]
            unsafe fn clamp_raw(values: *const $t, low: $t, high: $t, out: *mut $t, n: usize) {
                unsafe {
                    if has_avx2() {
                        clamp_avx(values, low, high, out, n);
                    } else {
                        clamp_sse(values, low, high, out, n);
                    }
                }
            }

            /// # Safety
            ///
            /// The CPU must support `avx2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "avx2")]
            unsafe fn clamp_avx(values: *const $t, low: $t, high: $t, out: *mut $t, n: usize) {
                let (vlow, vhigh) = ($avx_set1(low), $avx_set1(high));
                let mut i = 0;
                // As in `compare_scalar_avx`: numbers on the right need no patch.
                if !low.is_nan() && !high.is_nan() {
                    while i + $avx_lanes <= n {
                        let value = $avx_load(values.add(i));
                        $avx_store(out.add(i), $avx_min($avx_max(value, vlow), vhigh));
                        i += $avx_lanes;
                    }
                }
                while i + $avx_lanes <= n {
                    let value = $avx_load(values.add(i));
                    $avx_store(out.add(i), min_avx(max_avx(value, vlow), vhigh));
                    i += $avx_lanes;
                }
                scalar_clamp(values, low, high, out, n, i);
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "sse2")]
            unsafe fn clamp_sse(values: *const $t, low: $t, high: $t, out: *mut $t, n: usize) {
                let (vlow, vhigh) = ($sse_set1(low), $sse_set1(high));
                let mut i = 0;
                while i + $sse_lanes <= n {
                    let value = $sse_load(values.add(i));
                    $sse_store(out.add(i), min_sse(max_sse(value, vlow), vhigh));
                    i += $sse_lanes;
                }
                scalar_clamp(values, low, high, out, n, i);
            }

            unsafe fn scalar_clamp(
                values: *const $t,
                low: $t,
                high: $t,
                out: *mut $t,
                n: usize,
                start: usize,
            ) {
                for i in start..n {
                    *out.add(i) = (*values.add(i)).max(low).min(high);
                }
            }

            #[inline]
            fn reduce_values(op: Reduce, a: $t, b: $t) -> $t {
                match op {
                    Reduce::Sum => a + b,
                    Reduce::Min => a.min(b),
                    Reduce::Max => a.max(b),
                }
            }

            /// The first position of a value equal to `wanted`.
            pub fn position(values: &[$t], wanted: $t) -> Option<usize> {
                /// # Safety
                ///
                /// The CPU must support `avx2`.
                #[target_feature(enable = "avx2")]
                unsafe fn whole_vectors(values: &[$t], wanted: $t) -> Result<usize, usize> {
                    let wanted = $avx_set1(wanted);
                    let mut i = 0;
                    while i + $avx_lanes <= values.len() {
                        let equal =
                            $avx_cmp::<_CMP_EQ_OQ>($avx_load(values.as_ptr().add(i)), wanted);
                        let lanes = $avx_movemask(equal);
                        if lanes != 0 {
                            return Ok(i + lanes.trailing_zeros() as usize);
                        }
                        i += $avx_lanes;
                    }
                    Err(i)
                }
                let mut from = 0;
                if has_avx2() {
                    // SAFETY: AVX2 was just detected.
                    match unsafe { whole_vectors(values, wanted) } {
                        Ok(at) => return Some(at),
                        Err(searched) => from = searched,
                    }
                }
                let at = values[from..].iter().position(|&x| x == wanted)?;
                Some(from + at)
            }

            fn identity(op: Reduce) -> $t {
                match op {
                    Reduce::Sum => 0.0,
                    Reduce::Min => <$t>::INFINITY,
                    Reduce::Max => <$t>::NEG_INFINITY,
                }
            }

            /// Fold a whole slice to one value.
            ///
            /// Four accumulators, as in [`dot`], so the fold is not serialized
            /// on one instruction's latency. `Sum` therefore associates
            /// differently from the scalar loop and can land a rounding step
            /// away from it; `Min` and `Max` are exact.
            #[inline]
            pub fn reduce(values: &[$t], op: Reduce) -> $t {
                if has_avx2() {
                    unsafe { reduce_avx(values, op) }
                } else {
                    unsafe { reduce_sse(values, op) }
                }
            }

            /// The smallest element, or the largest unless `MIN`, passing over NaNs.
            ///
            /// # Safety
            ///
            /// The CPU must support `avx2`.
            #[target_feature(enable = "avx2")]
            unsafe fn extreme_avx<const MIN: bool>(values: &[$t]) -> $t {
                let op = if MIN { Reduce::Min } else { Reduce::Max };
                macro_rules! pick {
                    ($x:expr, $kept:expr) => {
                        if MIN {
                            $avx_min($x, $kept)
                        } else {
                            $avx_max($x, $kept)
                        }
                    };
                }
                let mut acc: [$avx_vec; 4] = [$avx_set1(identity(op)); 4];
                let mut i = 0;
                while i + 4 * $avx_lanes <= values.len() {
                    for lane in 0..4 {
                        let v = $avx_load(values.as_ptr().add(i + lane * $avx_lanes));
                        acc[lane] = pick!(v, acc[lane]);
                    }
                    i += 4 * $avx_lanes;
                }
                while i + $avx_lanes <= values.len() {
                    acc[0] = pick!($avx_load(values.as_ptr().add(i)), acc[0]);
                    i += $avx_lanes;
                }
                let kept = pick!(pick!(acc[3], acc[2]), pick!(acc[1], acc[0]));
                let mut lanes = [0 as $t; $avx_lanes];
                $avx_store(lanes.as_mut_ptr(), kept);
                let total = lanes
                    .into_iter()
                    .fold(identity(op), |total, lane| reduce_values(op, total, lane));
                scalar_reduce(values, op, total, i)
            }

            /// # Safety
            ///
            /// The CPU must support `avx2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "avx2")]
            unsafe fn reduce_avx(values: &[$t], op: Reduce) -> $t {
                match op {
                    Reduce::Sum => {}
                    // The accumulator starts as a number and, on the right, wins
                    // over a NaN, so it never becomes one: `min` and `max` need
                    // no patch.
                    Reduce::Min => return extreme_avx::<true>(values),
                    Reduce::Max => return extreme_avx::<false>(values),
                }
                let mut acc: [$avx_vec; 4] = [$avx_set1(identity(op)); 4];
                let mut i = 0;
                while i + 4 * $avx_lanes <= values.len() {
                    for lane in 0..4 {
                        let v = $avx_load(values.as_ptr().add(i + lane * $avx_lanes));
                        acc[lane] = $avx_add(acc[lane], v);
                    }
                    i += 4 * $avx_lanes;
                }
                while i + $avx_lanes <= values.len() {
                    acc[0] = $avx_add(acc[0], $avx_load(values.as_ptr().add(i)));
                    i += $avx_lanes;
                }
                let mut lanes = [0 as $t; $avx_lanes];
                let mut total = identity(op);
                for a in acc {
                    $avx_store(lanes.as_mut_ptr(), a);
                    for lane in lanes {
                        total = reduce_values(op, total, lane);
                    }
                }
                scalar_reduce(values, op, total, i)
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "sse2")]
            unsafe fn reduce_sse(values: &[$t], op: Reduce) -> $t {
                let mut acc: [$sse_vec; 4] = [$sse_set1(identity(op)); 4];
                let mut i = 0;
                while i + 4 * $sse_lanes <= values.len() {
                    for lane in 0..4 {
                        let v = $sse_load(values.as_ptr().add(i + lane * $sse_lanes));
                        acc[lane] = match op {
                            Reduce::Sum => $sse_add(acc[lane], v),
                            Reduce::Min => min_sse(acc[lane], v),
                            Reduce::Max => max_sse(acc[lane], v),
                        };
                    }
                    i += 4 * $sse_lanes;
                }
                while i + $sse_lanes <= values.len() {
                    let v = $sse_load(values.as_ptr().add(i));
                    acc[0] = match op {
                        Reduce::Sum => $sse_add(acc[0], v),
                        Reduce::Min => min_sse(acc[0], v),
                        Reduce::Max => max_sse(acc[0], v),
                    };
                    i += $sse_lanes;
                }
                let mut lanes = [0 as $t; $sse_lanes];
                let mut total = identity(op);
                for a in acc {
                    $sse_store(lanes.as_mut_ptr(), a);
                    for lane in lanes {
                        total = reduce_values(op, total, lane);
                    }
                }
                scalar_reduce(values, op, total, i)
            }

            fn scalar_reduce(values: &[$t], op: Reduce, mut total: $t, start: usize) -> $t {
                for i in start..values.len() {
                    total = reduce_values(op, total, values[i]);
                }
                total
            }

            /// `Σ(xᵢ − mean)²` — the second pass of a two-pass variance.
            ///
            /// Four accumulators, as in [`reduce`]; the AVX2 path fuses the
            /// square and the accumulation into one FMA, and the SSE2 baseline
            /// spells the same arithmetic as a multiply and an add.
            #[inline]
            pub fn sum_squared_deviations(values: &[$t], mean: $t) -> $t {
                if has_avx2_fma() {
                    unsafe { sum_squared_deviations_avx(values, mean) }
                } else {
                    unsafe { sum_squared_deviations_sse(values, mean) }
                }
            }

            /// # Safety
            ///
            /// The CPU must support `avx2` and `fma`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "avx2,fma")]
            unsafe fn sum_squared_deviations_avx(values: &[$t], mean: $t) -> $t {
                let center = $avx_set1(mean);
                let mut acc: [$avx_vec; 4] = [$avx_zero(); 4];
                let mut i = 0;
                while i + 4 * $avx_lanes <= values.len() {
                    for lane in 0..4 {
                        let offset = i + lane * $avx_lanes;
                        let d = $avx_sub($avx_load(values.as_ptr().add(offset)), center);
                        acc[lane] = $avx_fma(d, d, acc[lane]);
                    }
                    i += 4 * $avx_lanes;
                }
                while i + $avx_lanes <= values.len() {
                    let d = $avx_sub($avx_load(values.as_ptr().add(i)), center);
                    acc[0] = $avx_fma(d, d, acc[0]);
                    i += $avx_lanes;
                }
                let total = $avx_add($avx_add(acc[0], acc[1]), $avx_add(acc[2], acc[3]));
                let mut lanes = [0 as $t; $avx_lanes];
                $avx_store(lanes.as_mut_ptr(), total);
                scalar_squared_deviations(values, mean, lanes.into_iter().sum(), i)
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "sse2")]
            unsafe fn sum_squared_deviations_sse(values: &[$t], mean: $t) -> $t {
                let center = $sse_set1(mean);
                let mut acc: [$sse_vec; 4] = [$sse_zero(); 4];
                let mut i = 0;
                while i + 4 * $sse_lanes <= values.len() {
                    for lane in 0..4 {
                        let offset = i + lane * $sse_lanes;
                        let d = $sse_sub($sse_load(values.as_ptr().add(offset)), center);
                        acc[lane] = $sse_add(acc[lane], $sse_mul(d, d));
                    }
                    i += 4 * $sse_lanes;
                }
                while i + $sse_lanes <= values.len() {
                    let d = $sse_sub($sse_load(values.as_ptr().add(i)), center);
                    acc[0] = $sse_add(acc[0], $sse_mul(d, d));
                    i += $sse_lanes;
                }
                let total = $sse_add($sse_add(acc[0], acc[1]), $sse_add(acc[2], acc[3]));
                let mut lanes = [0 as $t; $sse_lanes];
                $sse_store(lanes.as_mut_ptr(), total);
                scalar_squared_deviations(values, mean, lanes.into_iter().sum(), i)
            }

            fn scalar_squared_deviations(
                values: &[$t],
                mean: $t,
                mut total: $t,
                start: usize,
            ) -> $t {
                for i in start..values.len() {
                    let d = values[i] - mean;
                    total += d * d;
                }
                total
            }

            /// `totals += values`, elementwise and in place.
            ///
            /// This is what makes a column-wise reduction read the matrix in
            /// storage order: one row of partial sums at a time, with unit
            /// stride on both sides, instead of striding down each column in
            /// turn.
            #[inline]
            pub fn accumulate(totals: &mut [$t], values: &[$t]) {
                contract::same_len("accumulate", &[totals.len(), values.len()]);
                if has_avx2() {
                    unsafe { accumulate_avx(totals, values) };
                } else {
                    unsafe { accumulate_sse(totals, values) };
                }
            }

            /// # Safety
            ///
            /// The CPU must support `avx2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "avx2")]
            unsafe fn accumulate_avx(totals: &mut [$t], values: &[$t]) {
                let mut i = 0;
                while i + $avx_lanes <= totals.len() {
                    let sum = $avx_add(
                        $avx_load(totals.as_ptr().add(i)),
                        $avx_load(values.as_ptr().add(i)),
                    );
                    $avx_store(totals.as_mut_ptr().add(i), sum);
                    i += $avx_lanes;
                }
                scalar_accumulate(totals, values, i);
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "sse2")]
            unsafe fn accumulate_sse(totals: &mut [$t], values: &[$t]) {
                let mut i = 0;
                while i + $sse_lanes <= totals.len() {
                    let sum = $sse_add(
                        $sse_load(totals.as_ptr().add(i)),
                        $sse_load(values.as_ptr().add(i)),
                    );
                    $sse_store(totals.as_mut_ptr().add(i), sum);
                    i += $sse_lanes;
                }
                scalar_accumulate(totals, values, i);
            }

            fn scalar_accumulate(totals: &mut [$t], values: &[$t], start: usize) {
                for i in start..totals.len() {
                    totals[i] += values[i];
                }
            }

            /// `totals += (values − means)²`, elementwise and in place — the
            /// column-wise counterpart of [`sum_squared_deviations`].
            #[inline]
            pub fn accumulate_squared_deviations(totals: &mut [$t], values: &[$t], means: &[$t]) {
                contract::same_len(
                    "accumulate_squared_deviations",
                    &[totals.len(), values.len(), means.len()],
                );
                if has_avx2_fma() {
                    unsafe { accumulate_squared_deviations_avx(totals, values, means) };
                } else {
                    unsafe { accumulate_squared_deviations_sse(totals, values, means) };
                }
            }

            /// # Safety
            ///
            /// The CPU must support `avx2` and `fma`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "avx2,fma")]
            unsafe fn accumulate_squared_deviations_avx(
                totals: &mut [$t],
                values: &[$t],
                means: &[$t],
            ) {
                let mut i = 0;
                while i + $avx_lanes <= totals.len() {
                    let d = $avx_sub(
                        $avx_load(values.as_ptr().add(i)),
                        $avx_load(means.as_ptr().add(i)),
                    );
                    let total = $avx_fma(d, d, $avx_load(totals.as_ptr().add(i)));
                    $avx_store(totals.as_mut_ptr().add(i), total);
                    i += $avx_lanes;
                }
                scalar_accumulate_squared_deviations(totals, values, means, i);
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "sse2")]
            unsafe fn accumulate_squared_deviations_sse(
                totals: &mut [$t],
                values: &[$t],
                means: &[$t],
            ) {
                let mut i = 0;
                while i + $sse_lanes <= totals.len() {
                    let d = $sse_sub(
                        $sse_load(values.as_ptr().add(i)),
                        $sse_load(means.as_ptr().add(i)),
                    );
                    let total = $sse_add($sse_load(totals.as_ptr().add(i)), $sse_mul(d, d));
                    $sse_store(totals.as_mut_ptr().add(i), total);
                    i += $sse_lanes;
                }
                scalar_accumulate_squared_deviations(totals, values, means, i);
            }

            fn scalar_accumulate_squared_deviations(
                totals: &mut [$t],
                values: &[$t],
                means: &[$t],
                start: usize,
            ) {
                for i in start..totals.len() {
                    let d = values[i] - means[i];
                    totals[i] += d * d;
                }
            }

            #[inline]
            pub fn matmul(a: &[$t], b: &[$t], m: usize, k: usize, n: usize, out: &mut [$t]) {
                out.fill(0 as $t);
                matmul_accumulate(a, b, m, k, n, out);
            }

            #[inline]
            pub fn matmul_add(
                a: &[$t],
                b: &[$t],
                addend: &[$t],
                m: usize,
                k: usize,
                n: usize,
                out: &mut [$t],
            ) {
                contract::same_len("matmul_add", &[out.len(), addend.len()]);
                out.copy_from_slice(addend);
                matmul_accumulate(a, b, m, k, n, out);
            }

            #[inline]
            pub fn matmul_accumulate(
                a: &[$t],
                b: &[$t],
                m: usize,
                k: usize,
                n: usize,
                out: &mut [$t],
            ) {
                contract::matmul("matmul", a.len(), b.len(), out.len(), (m, k, n));
                if has_avx2_fma() {
                    unsafe { matmul_avx(a, b, m, k, n, out) };
                } else {
                    unsafe { matmul_sse(a, b, m, k, n, out) };
                }
            }

            /// The product a few rows and two vectors of columns at a time, held
            /// in registers while the inner dimension runs.
            ///
            /// Every element accumulates the same terms in the same order, with
            /// the same rounding, as in [`matmul_rows_avx`], so the two agree bit
            /// for bit.
            ///
            /// # Safety
            ///
            /// The CPU must support `avx2` and `fma`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "avx2,fma")]
            unsafe fn matmul_avx(a: &[$t], b: &[$t], m: usize, k: usize, n: usize, out: &mut [$t]) {
                /// Terms accumulated before moving to the next columns: a packed
                /// panel of them fills half of a 32 KB L1 cache.
                const DEPTH: usize = 256;
                const ROWS: usize = 6;
                const WIDTH: usize = 2 * $avx_lanes;
                // For a few rows, streaming through `b` once beats walking down
                // its columns.
                if m < 4 {
                    return matmul_rows_avx(a, b, m, k, n, 0, out);
                }
                let mut panel = [const { std::mem::MaybeUninit::<$t>::uninit() }; DEPTH * WIDTH];
                let panel = panel.as_mut_ptr().cast::<$t>();
                // A small `b` stays in L1 as it lies; a larger one is copied a
                // panel at a time, so its rows do not evict each other.
                let pack = k * n * size_of::<$t>() > 16 * 1024;
                let vectors = n / $avx_lanes * $avx_lanes;
                for depth in (0..k).step_by(DEPTH) {
                    let terms = DEPTH.min(k - depth);
                    let mut j = 0;
                    while j < vectors {
                        let width = WIDTH.min(vectors - j);
                        let mut from = b.as_ptr().add(depth * n + j);
                        let mut stride = n;
                        if pack {
                            for p in 0..terms {
                                let (row, to) = (from.add(p * n), panel.add(p * width));
                                $avx_store(to, $avx_load(row));
                                if width == WIDTH {
                                    $avx_store(to.add($avx_lanes), $avx_load(row.add($avx_lanes)));
                                }
                            }
                            (from, stride) = (panel.cast_const(), width);
                        }
                        let mut i = 0;
                        while i < m {
                            let rows = ROWS.min(m - i);
                            let left = a.as_ptr().add(i * k + depth);
                            let to = out.as_mut_ptr().add(i * n + j);
                            macro_rules! block {
                                ($rows:literal) => {
                                    if width == WIDTH {
                                        block_avx::<$rows, 2>(left, k, from, stride, terms, to, n)
                                    } else {
                                        block_avx::<$rows, 1>(left, k, from, stride, terms, to, n)
                                    }
                                };
                            }
                            match rows {
                                6 => block!(6),
                                5 => block!(5),
                                4 => block!(4),
                                3 => block!(3),
                                2 => block!(2),
                                _ => block!(1),
                            }
                            i += rows;
                        }
                        j += width;
                    }
                }
                if vectors == n {
                    return;
                }
                // The ragged columns, padded to a vector.
                let mask = mask_avx(0, n - vectors);
                for depth in (0..k).step_by(DEPTH) {
                    let terms = DEPTH.min(k - depth);
                    for p in 0..terms {
                        let row = b.as_ptr().add((depth + p) * n + vectors);
                        $avx_store(panel.add(p * $avx_lanes), $avx_maskload(row, mask));
                    }
                    let mut i = 0;
                    while i < m {
                        let rows = ROWS.min(m - i);
                        let left = a.as_ptr().add(i * k + depth);
                        let to = out.as_mut_ptr().add(i * n + vectors);
                        match rows {
                            6 => tail_avx::<6>(left, k, panel, terms, to, n, mask),
                            5 => tail_avx::<5>(left, k, panel, terms, to, n, mask),
                            4 => tail_avx::<4>(left, k, panel, terms, to, n, mask),
                            3 => tail_avx::<3>(left, k, panel, terms, to, n, mask),
                            2 => tail_avx::<2>(left, k, panel, terms, to, n, mask),
                            _ => tail_avx::<1>(left, k, panel, terms, to, n, mask),
                        }
                        i += rows;
                    }
                }
            }

            /// The mask selecting lanes `from..to`.
            #[inline]
            #[target_feature(enable = "avx2")]
            fn mask_avx(from: usize, to: usize) -> __m256i {
                /// Clear, then set, then clear lanes, a vector of each.
                static LANES: [$mask; 3 * $avx_lanes] = {
                    let mut lanes = [0; 3 * $avx_lanes];
                    let mut lane = $avx_lanes;
                    while lane < 2 * $avx_lanes {
                        lanes[lane] = -1;
                        lane += 1;
                    }
                    lanes
                };
                assert!(from <= $avx_lanes && to <= $avx_lanes);
                // SAFETY: both start at most two vectors in.
                unsafe {
                    let lanes = LANES.as_ptr();
                    let past_from = _mm256_loadu_si256(lanes.add($avx_lanes - from).cast());
                    let before_to = _mm256_loadu_si256(lanes.add(2 * $avx_lanes - to).cast());
                    _mm256_and_si256(past_from, before_to)
                }
            }

            /// [`block_avx`] for the columns past the last whole vector, which
            /// round each product and sum separately, as [`matmul_rows_avx`] does.
            /// `b` is packed a vector to a row.
            ///
            /// # Safety
            ///
            /// The CPU must support `avx2`. As for [`block_avx`], but only the
            /// lanes of `out` in `mask` need be there.
            #[inline]
            #[target_feature(enable = "avx2")]
            unsafe fn tail_avx<const ROWS: usize>(
                a: *const $t,
                a_stride: usize,
                b: *const $t,
                terms: usize,
                out: *mut $t,
                out_stride: usize,
                mask: __m256i,
            ) {
                let mut sums = [$avx_zero(); ROWS];
                for (r, sum) in sums.iter_mut().enumerate() {
                    *sum = $avx_maskload(out.add(r * out_stride), mask);
                }
                for p in 0..terms {
                    let right = $avx_load(b.add(p * $avx_lanes));
                    for (r, sum) in sums.iter_mut().enumerate() {
                        let left = $avx_set1(*a.add(r * a_stride + p));
                        *sum = $avx_add(*sum, $avx_mul(left, right));
                    }
                }
                for (r, &sum) in sums.iter().enumerate() {
                    $avx_maskstore(out.add(r * out_stride), mask, sum);
                }
            }

            /// Add `terms` products into the `ROWS × COLS`-vector block at `out`.
            ///
            /// # Safety
            ///
            /// The CPU must support `avx2` and `fma`. With rows `a_stride`,
            /// `b_stride` and `out_stride` apart, `a` must hold `ROWS × terms`
            /// elements, and `b` `terms` and `out` `ROWS` rows of `COLS` vectors.
            #[inline]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn block_avx<const ROWS: usize, const COLS: usize>(
                a: *const $t,
                a_stride: usize,
                b: *const $t,
                b_stride: usize,
                terms: usize,
                out: *mut $t,
                out_stride: usize,
            ) {
                let mut sums = [[$avx_zero(); COLS]; ROWS];
                for (r, sums) in sums.iter_mut().enumerate() {
                    for (c, sum) in sums.iter_mut().enumerate() {
                        *sum = $avx_load(out.add(r * out_stride + c * $avx_lanes));
                    }
                }
                for p in 0..terms {
                    let mut right = [$avx_zero(); COLS];
                    for (c, right) in right.iter_mut().enumerate() {
                        *right = $avx_load(b.add(p * b_stride + c * $avx_lanes));
                    }
                    for (r, sums) in sums.iter_mut().enumerate() {
                        let left = $avx_set1(*a.add(r * a_stride + p));
                        for (sum, &right) in sums.iter_mut().zip(&right) {
                            *sum = $avx_fma(left, right, *sum);
                        }
                    }
                }
                for (r, sums) in sums.iter().enumerate() {
                    for (c, &sum) in sums.iter().enumerate() {
                        $avx_store(out.add(r * out_stride + c * $avx_lanes), sum);
                    }
                }
            }

            /// The product a row at a time, over the columns from `first` on.
            /// The columns past the last whole vector round each product and sum
            /// separately.
            ///
            /// # Safety
            ///
            /// The CPU must support `avx2` and `fma`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "avx2,fma")]
            unsafe fn matmul_rows_avx(
                a: &[$t],
                b: &[$t],
                m: usize,
                k: usize,
                n: usize,
                first: usize,
                out: &mut [$t],
            ) {
                for i in 0..m {
                    let arow = i * k;
                    let orow = i * n;
                    // Four terms to a pass, added in order, load and store each
                    // sum a quarter as often.
                    let fours = k / 4 * 4;
                    for p in (0..fours).step_by(4) {
                        let values: [$t; 4] =
                            std::array::from_fn(|t| unsafe { *a.get_unchecked(arow + p + t) });
                        let left = [
                            $avx_set1(values[0]),
                            $avx_set1(values[1]),
                            $avx_set1(values[2]),
                            $avx_set1(values[3]),
                        ];
                        let right = b.as_ptr().add(p * n);
                        let to = out.as_mut_ptr().add(orow);
                        let mut j = first;
                        while j + $avx_lanes <= n {
                            let mut sum = $avx_load(to.add(j));
                            for (t, &left) in left.iter().enumerate() {
                                sum = $avx_fma(left, $avx_load(right.add(t * n + j)), sum);
                            }
                            $avx_store(to.add(j), sum);
                            j += $avx_lanes;
                        }
                        while j < n {
                            for (t, &value) in values.iter().enumerate() {
                                *to.add(j) += value * *right.add(t * n + j);
                            }
                            j += 1;
                        }
                    }
                    for p in fours..k {
                        let value = *a.get_unchecked(arow + p);
                        let broadcast = $avx_set1(value);
                        let brow = p * n;
                        let mut j = first;
                        while j + $avx_lanes <= n {
                            let rhs = $avx_load(b.as_ptr().add(brow + j));
                            let current = $avx_load(out.as_ptr().add(orow + j));
                            $avx_store(
                                out.as_mut_ptr().add(orow + j),
                                $avx_fma(broadcast, rhs, current),
                            );
                            j += $avx_lanes;
                        }
                        while j < n {
                            *out.get_unchecked_mut(orow + j) += value * *b.get_unchecked(brow + j);
                            j += 1;
                        }
                    }
                }
            }

            /// # Safety
            ///
            /// The CPU must support `sse2`, and the slices must have the
            /// lengths the safe entry point checks before calling this.
            #[target_feature(enable = "sse2")]
            unsafe fn matmul_sse(a: &[$t], b: &[$t], m: usize, k: usize, n: usize, out: &mut [$t]) {
                for i in 0..m {
                    let arow = i * k;
                    let orow = i * n;
                    for p in 0..k {
                        let value = *a.get_unchecked(arow + p);
                        let broadcast = $sse_set1(value);
                        let brow = p * n;
                        let mut j = 0;
                        while j + $sse_lanes <= n {
                            let rhs = $sse_load(b.as_ptr().add(brow + j));
                            let current = $sse_load(out.as_ptr().add(orow + j));
                            $sse_store(
                                out.as_mut_ptr().add(orow + j),
                                $sse_add(current, $sse_mul(broadcast, rhs)),
                            );
                            j += $sse_lanes;
                        }
                        while j < n {
                            *out.get_unchecked_mut(orow + j) += value * *b.get_unchecked(brow + j);
                            j += 1;
                        }
                    }
                }
            }

            /// Rows `rows` of a two-dimensional correlation, into `out`, which
            /// holds just them; `false`, having written nothing, without AVX2.
            ///
            /// Element `(i, j)` is the sum over the window, row by row, of
            /// `taps[u][v]·input[i + u][j + v]`, or `input[i − u][j − v]` when
            /// `reverse`, passing over the terms outside the input. Each product
            /// and sum rounds separately, in that order, as a scalar loop's would.
            ///
            /// # Panics
            ///
            /// If a length does not match its shape.
            #[allow(clippy::too_many_arguments)]
            pub fn correlate(
                input: &[$t],
                (in_rows, in_cols): (usize, usize),
                taps: &[$t],
                window: (usize, usize),
                reverse: bool,
                rows: std::ops::Range<usize>,
                cols: usize,
                out: &mut [$t],
            ) -> bool {
                assert_eq!(
                    in_rows.checked_mul(in_cols),
                    Some(input.len()),
                    "correlate: input"
                );
                assert_eq!(
                    window.0.checked_mul(window.1),
                    Some(taps.len()),
                    "correlate: window"
                );
                assert_eq!(
                    rows.len().checked_mul(cols),
                    Some(out.len()),
                    "correlate: output"
                );
                // Element indices, and one past them, must fit an `isize`.
                let extents = [in_rows, in_cols, window.0, window.1, rows.end, cols];
                assert!(extents.iter().all(|&n| n < 1 << 31), "correlate: extents");
                if !has_avx2() {
                    return false;
                }
                // SAFETY: AVX2 was just detected, and the lengths just checked.
                unsafe {
                    correlate_avx(
                        input,
                        (in_rows, in_cols),
                        taps,
                        window,
                        reverse,
                        rows,
                        cols,
                        out,
                    )
                };
                true
            }

            /// # Safety
            ///
            /// The CPU must support `avx2`, and the slices must have the lengths
            /// [`correlate`] checks.
            #[target_feature(enable = "avx2")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn correlate_avx(
                input: &[$t],
                (in_rows, in_cols): (usize, usize),
                taps: &[$t],
                (win_rows, win_cols): (usize, usize),
                reverse: bool,
                rows: std::ops::Range<usize>,
                cols: usize,
                out: &mut [$t],
            ) {
                const ROWS: usize = 6;
                // The window rows that meet the input from output row `i`.
                let reach = |i: usize| {
                    if reverse {
                        (i + 1).saturating_sub(in_rows)..win_rows.min(i + 1)
                    } else {
                        0..win_rows.min(in_rows.saturating_sub(i))
                    }
                };
                // The output columns from which every window column does.
                let inner = if reverse {
                    win_cols.max(1) - 1..in_cols
                } else {
                    0..(in_cols + 1).saturating_sub(win_cols)
                };
                let sign = if reverse { -1isize } else { 1 };
                let mut i = rows.start;
                while i < rows.end {
                    let taps_rows = reach(i);
                    let mut count = 1;
                    while count < ROWS && i + count < rows.end && reach(i + count) == taps_rows {
                        count += 1;
                    }
                    let to = out.as_mut_ptr().add((i - rows.start) * cols);
                    let window = Window {
                        taps: taps.as_ptr().wrapping_add(taps_rows.start * win_cols),
                        rows: taps_rows.len(),
                        cols: win_cols,
                        sign,
                        // Where the first of those rows meets the input; not a
                        // place in it when there are none.
                        input: input.as_ptr().wrapping_offset(
                            (i as isize + sign * taps_rows.start as isize) * in_cols as isize,
                        ),
                        in_cols,
                    };
                    macro_rules! rows {
                        ($rows:literal) => {{
                            let mut j = 0;
                            while j < cols {
                                let left = inner.end.min(cols).saturating_sub(j);
                                if inner.start <= j && left >= 2 * $avx_lanes {
                                    window.inner::<$rows, 2>(j, to, cols);
                                    j += 2 * $avx_lanes;
                                } else if inner.start <= j && left >= $avx_lanes {
                                    window.inner::<$rows, 1>(j, to, cols);
                                    j += $avx_lanes;
                                } else {
                                    window.edge::<$rows>(j, to, cols);
                                    j += $avx_lanes;
                                }
                            }
                        }};
                    }
                    match count {
                        6 => rows!(6),
                        5 => rows!(5),
                        4 => rows!(4),
                        3 => rows!(3),
                        2 => rows!(2),
                        _ => rows!(1),
                    }
                    i += count;
                }
            }

            /// The window rows that a block of output rows all meet the input
            /// with, and where.
            struct Window {
                taps: *const $t,
                rows: usize,
                cols: usize,
                /// `1`, or `-1` to walk the input backwards.
                sign: isize,
                input: *const $t,
                in_cols: usize,
            }

            impl Window {
                /// `ROWS × COLS` vectors of output from column `j` on.
                ///
                /// # Safety
                ///
                /// The CPU must support `avx2`; every term must lie in the input;
                /// and `out` must hold `ROWS` rows of `stride`, `j + COLS`
                /// vectors within them.
                #[inline]
                #[target_feature(enable = "avx2")]
                unsafe fn inner<const ROWS: usize, const COLS: usize>(
                    &self,
                    j: usize,
                    out: *mut $t,
                    stride: usize,
                ) {
                    let mut sums = [[$avx_zero(); COLS]; ROWS];
                    let mut tap = self.taps;
                    for u in 0..self.rows as isize {
                        let row = self
                            .input
                            .offset(self.sign * u * self.in_cols as isize + j as isize);
                        for v in 0..self.cols as isize {
                            let weight = $avx_set1(*tap);
                            tap = tap.add(1);
                            let from = row.offset(self.sign * v);
                            for (r, sums) in sums.iter_mut().enumerate() {
                                for (c, sum) in sums.iter_mut().enumerate() {
                                    let x = $avx_load(from.add(r * self.in_cols + c * $avx_lanes));
                                    *sum = $avx_add(*sum, $avx_mul(x, weight));
                                }
                            }
                        }
                    }
                    for (r, sums) in sums.iter().enumerate() {
                        for (c, &sum) in sums.iter().enumerate() {
                            $avx_store(out.add(r * stride + j + c * $avx_lanes), sum);
                        }
                    }
                }

                /// [`inner`](Self::inner) for one vector of columns, some of whose
                /// terms, or which itself, may lie past an edge.
                ///
                /// # Safety
                ///
                /// As for [`inner`](Self::inner), but for the columns.
                #[inline]
                #[target_feature(enable = "avx2")]
                unsafe fn edge<const ROWS: usize>(&self, j: usize, out: *mut $t, stride: usize) {
                    let lanes = $avx_lanes as isize;
                    let mut sums = [$avx_zero(); ROWS];
                    let width = mask_avx(0, $avx_lanes.min(stride - j));
                    // Reading forwards, the lanes within the output meet the input
                    // in every window column.
                    if self.sign > 0
                        && j + self.cols + (stride - j).min($avx_lanes) <= self.in_cols + 1
                    {
                        let mut tap = self.taps;
                        for u in 0..self.rows {
                            let row = self.input.add(u * self.in_cols + j);
                            for v in 0..self.cols {
                                let weight = $avx_set1(*tap);
                                tap = tap.add(1);
                                for (r, sum) in sums.iter_mut().enumerate() {
                                    let x = $avx_maskload(row.add(r * self.in_cols + v), width);
                                    *sum = $avx_add(*sum, $avx_mul(x, weight));
                                }
                            }
                        }
                        for (r, &sum) in sums.iter().enumerate() {
                            $avx_maskstore(out.add(r * stride + j), width, sum);
                        }
                        return;
                    }
                    // The lanes of each window column that meet the input.
                    let meets = |v: isize| {
                        let first = j as isize + self.sign * v;
                        let from = (-first).clamp(0, lanes);
                        let to = (self.in_cols as isize - first).clamp(0, lanes);
                        (first, mask_avx(from as usize, to as usize))
                    };
                    let mut tap = self.taps;
                    for u in 0..self.rows as isize {
                        let row = self
                            .input
                            .wrapping_offset(self.sign * u * self.in_cols as isize);
                        for v in 0..self.cols as isize {
                            let weight = $avx_set1(*tap);
                            tap = tap.add(1);
                            let (first, mask) = meets(v);
                            let from = row.wrapping_offset(first);
                            let select = std::mem::transmute::<__m256i, $avx_vec>(mask);
                            for (r, sum) in sums.iter_mut().enumerate() {
                                let x = $avx_maskload(from.wrapping_add(r * self.in_cols), mask);
                                let next = $avx_add(*sum, $avx_mul(x, weight));
                                *sum = $avx_blend(*sum, next, select);
                            }
                        }
                    }
                    for (r, &sum) in sums.iter().enumerate() {
                        $avx_maskstore(out.add(r * stride + j), width, sum);
                    }
                }
            }

            #[cfg(test)]
            mod architecture_tests {
                use super::*;

                #[test]
                fn forced_instruction_paths_match_scalar() {
                    let a = (0..37)
                        .map(|i| i as $t * 0.125 as $t - 2.0 as $t)
                        .collect::<Vec<_>>();
                    let b = (0..37)
                        .map(|i| (i % 9) as $t * 0.2 as $t + 0.5 as $t)
                        .collect::<Vec<_>>();
                    let expected: $t = a.iter().zip(&b).map(|(x, y)| *x * *y).sum();
                    let tolerance = 1e-4 as $t * (1.0 as $t + expected.abs());

                    let sse = unsafe { dot_sse(&a, &b) };
                    assert!((sse - expected).abs() <= tolerance);

                    if has_avx2_fma() {
                        let avx = unsafe { dot_avx(&a, &b) };
                        assert!((avx - expected).abs() <= tolerance);
                    }
                }

                /// The blocked product, packed or not, accumulates every element as
                /// the plain row loop does.
                #[test]
                fn the_blocked_product_matches_the_row_loop_bit_for_bit() {
                    if !has_avx2_fma() {
                        return;
                    }
                    let fill = |len: usize, seed: usize| -> Vec<$t> {
                        (0..len)
                            .map(|i| ((i * 7919 + seed) % 1009) as $t / 311.0 - 1.6)
                            .collect()
                    };
                    for m in [1, 3, 4, 6, 7, 11, 17] {
                        for k in [0, 1, 5, 256, 300, 513] {
                            for n in [1, 3, 4, 7, 8, 12, 16, 23, 24, 41, 70] {
                                let (a, b) = (fill(m * k, 1), fill(k * n, 2));
                                let mut blocked = fill(m * n, 3);
                                let mut rows = blocked.clone();
                                unsafe {
                                    matmul_avx(&a, &b, m, k, n, &mut blocked);
                                    matmul_rows_avx(&a, &b, m, k, n, 0, &mut rows);
                                }
                                let bits = |values: &[$t]| -> Vec<_> {
                                    values.iter().map(|x| x.to_bits()).collect()
                                };
                                assert_eq!(bits(&blocked), bits(&rows), "{m}×{k}×{n}");
                            }
                        }
                    }
                }
            }
        }
    };
}

x86_kernels! {
    mod f32k, ty = f32,
    avx_vec = __m256, avx_lanes = 8,
    avx_load = _mm256_loadu_ps, avx_store = _mm256_storeu_ps,
    avx_set1 = _mm256_set1_ps, avx_zero = _mm256_setzero_ps,
    avx_add = _mm256_add_ps, avx_sub = _mm256_sub_ps,
    avx_mul = _mm256_mul_ps, avx_div = _mm256_div_ps,
    avx_fma = _mm256_fmadd_ps, avx_sqrt = _mm256_sqrt_ps,
    avx_min = _mm256_min_ps, avx_max = _mm256_max_ps,
    avx_and = _mm256_and_ps, avx_andnot = _mm256_andnot_ps, avx_or = _mm256_or_ps,
    avx_cmp = _mm256_cmp_ps, avx_blend = _mm256_blendv_ps,
    avx_movemask = _mm256_movemask_ps,
    avx_maskload = _mm256_maskload_ps, avx_maskstore = _mm256_maskstore_ps,
    mask = i32,
    sse_vec = __m128, sse_lanes = 4,
    sse_load = _mm_loadu_ps, sse_store = _mm_storeu_ps,
    sse_set1 = _mm_set1_ps, sse_zero = _mm_setzero_ps,
    sse_add = _mm_add_ps, sse_sub = _mm_sub_ps,
    sse_mul = _mm_mul_ps, sse_div = _mm_div_ps, sse_sqrt = _mm_sqrt_ps,
    sse_min = _mm_min_ps, sse_max = _mm_max_ps,
    sse_and = _mm_and_ps, sse_andnot = _mm_andnot_ps, sse_or = _mm_or_ps,
    sse_cmplt = _mm_cmplt_ps, sse_cmple = _mm_cmple_ps,
    sse_cmpunord = _mm_cmpunord_ps
}

x86_kernels! {
    mod f64k, ty = f64,
    avx_vec = __m256d, avx_lanes = 4,
    avx_load = _mm256_loadu_pd, avx_store = _mm256_storeu_pd,
    avx_set1 = _mm256_set1_pd, avx_zero = _mm256_setzero_pd,
    avx_add = _mm256_add_pd, avx_sub = _mm256_sub_pd,
    avx_mul = _mm256_mul_pd, avx_div = _mm256_div_pd,
    avx_fma = _mm256_fmadd_pd, avx_sqrt = _mm256_sqrt_pd,
    avx_min = _mm256_min_pd, avx_max = _mm256_max_pd,
    avx_and = _mm256_and_pd, avx_andnot = _mm256_andnot_pd, avx_or = _mm256_or_pd,
    avx_cmp = _mm256_cmp_pd, avx_blend = _mm256_blendv_pd,
    avx_movemask = _mm256_movemask_pd,
    avx_maskload = _mm256_maskload_pd, avx_maskstore = _mm256_maskstore_pd,
    mask = i64,
    sse_vec = __m128d, sse_lanes = 2,
    sse_load = _mm_loadu_pd, sse_store = _mm_storeu_pd,
    sse_set1 = _mm_set1_pd, sse_zero = _mm_setzero_pd,
    sse_add = _mm_add_pd, sse_sub = _mm_sub_pd,
    sse_mul = _mm_mul_pd, sse_div = _mm_div_pd, sse_sqrt = _mm_sqrt_pd,
    sse_min = _mm_min_pd, sse_max = _mm_max_pd,
    sse_and = _mm_and_pd, sse_andnot = _mm_andnot_pd, sse_or = _mm_or_pd,
    sse_cmplt = _mm_cmplt_pd, sse_cmple = _mm_cmple_pd,
    sse_cmpunord = _mm_cmpunord_pd
}

/// Transposing blocks of `f32`s.
pub mod transpose_f32 {
    use core::arch::x86_64::*;
    use std::arch::is_x86_feature_detected;

    /// The rows and columns of a block.
    pub const BLOCK: usize = 8;

    /// Write the transpose of the 8×8 blocks side by side in `values` — eight
    /// adjacent elements every `step`, for `cols` columns — as eight rows of
    /// `cols` in `out`, returning how many columns it wrote: every whole block,
    /// or none without AVX.
    pub fn eight_rows(values: &[f32], step: usize, cols: usize, out: &mut [f32]) -> usize {
        let whole = cols / BLOCK * BLOCK;
        if whole == 0 || !is_x86_feature_detected!("avx") {
            return 0;
        }
        assert!(
            (whole - 1) * step + BLOCK <= values.len(),
            "transpose: past the input"
        );
        assert!(out.len() >= BLOCK * cols, "transpose: past the output");
        // SAFETY: AVX was just detected and the extents just checked.
        unsafe { eight_rows_avx(values.as_ptr(), step, cols, whole, out.as_mut_ptr()) };
        whole
    }

    /// # Safety
    ///
    /// The CPU must support `avx`, `values` must hold eight elements every
    /// `step` for `whole` columns, and `out` eight rows of `cols`.
    #[target_feature(enable = "avx")]
    unsafe fn eight_rows_avx(
        values: *const f32,
        step: usize,
        cols: usize,
        whole: usize,
        out: *mut f32,
    ) {
        for block in (0..whole).step_by(BLOCK) {
            // SAFETY: the caller's promise.
            unsafe { square(values.add(block * step), step, out.add(block), cols) };
        }
    }

    /// Transpose the 8×8 block at `from`, its rows `step` apart, to `to`, its
    /// rows `stride` apart.
    ///
    /// # Safety
    ///
    /// The CPU must support `avx`, and both blocks must be there.
    #[inline]
    #[target_feature(enable = "avx")]
    pub(super) unsafe fn square(from: *const f32, step: usize, to: *mut f32, stride: usize) {
        // Rows `k` and `k + 4` from column `half` on, a half vector of each: the
        // loads do what would otherwise take shuffles across the halves.
        let rows = |k: usize, half: usize| unsafe {
            let low = _mm_loadu_ps(from.add(k * step + half));
            let high = _mm_loadu_ps(from.add((k + 4) * step + half));
            _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(low), high)
        };
        for half in [0, 4] {
            let (r0, r1, r2, r3) = (rows(0, half), rows(1, half), rows(2, half), rows(3, half));
            let (a, b) = (_mm256_unpacklo_ps(r0, r1), _mm256_unpackhi_ps(r0, r1));
            let (c, d) = (_mm256_unpacklo_ps(r2, r3), _mm256_unpackhi_ps(r2, r3));
            let columns = [
                _mm256_shuffle_ps::<0x44>(a, c),
                _mm256_shuffle_ps::<0xEE>(a, c),
                _mm256_shuffle_ps::<0x44>(b, d),
                _mm256_shuffle_ps::<0xEE>(b, d),
            ];
            for (k, column) in columns.into_iter().enumerate() {
                unsafe { _mm256_storeu_ps(to.add((half + k) * stride), column) };
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn blocks_transpose_and_leave_the_ragged_columns() {
            let (step, cols) = (11, 19);
            let values: Vec<f32> = (0..step * cols).map(|i| i as f32).collect();
            let mut out = vec![-1.0; BLOCK * cols];
            let wrote = eight_rows(&values, step, cols, &mut out);
            assert!(wrote == 16 || !is_x86_feature_detected!("avx"));
            for (i, &x) in out.iter().enumerate() {
                let (row, col) = (i / cols, i % cols);
                let want = if col < wrote {
                    values[col * step + row]
                } else {
                    -1.0
                };
                assert_eq!(x, want, "({row}, {col})");
            }
        }
    }
}

/// Transposing whole matrices of 32- and 64-bit elements.
pub mod transpose {
    use core::arch::x86_64::*;
    use std::arch::is_x86_feature_detected;

    /// Where a matrix to transpose lies, and where its transpose goes: element
    /// `(i, j)` moves from `i·step + j` to `j·stride + i`.
    #[derive(Copy, Clone, Debug)]
    pub struct Places {
        pub rows: usize,
        pub cols: usize,
        pub step: usize,
        pub stride: usize,
    }

    impl Places {
        /// Panics unless every element moves from within `data` elements to
        /// within `out`.
        #[track_caller]
        fn check(self, data: usize, out: usize) {
            let fits = |rows: usize, step: usize, cols: usize, len: usize| {
                let last = (rows - 1)
                    .checked_mul(step)
                    .and_then(|at| at.checked_add(cols));
                last.is_some_and(|end| end <= len)
            };
            assert!(
                self.rows == 0
                    || self.cols == 0
                    || fits(self.rows, self.step, self.cols, data)
                        && fits(self.cols, self.stride, self.rows, out),
                "simd::transpose: {self:?} does not fit {data} and {out} elements"
            );
        }
    }

    /// Transpose `f32`s; `false`, having written nothing, without AVX.
    ///
    /// # Panics
    ///
    /// If an element would lie outside either slice.
    pub fn f32s(data: &[f32], out: &mut [f32], places: Places) -> bool {
        #[target_feature(enable = "avx")]
        unsafe fn run(data: *const f32, out: *mut f32, places: Places) {
            unsafe {
                tiles::<f32, 8>(data, out, places, |from, step, to, stride| {
                    super::transpose_f32::square(from, step, to, stride)
                })
            }
        }
        places.check(data.len(), out.len());
        let supported = is_x86_feature_detected!("avx");
        if supported {
            // SAFETY: AVX was just detected, and the extents just checked.
            unsafe { run(data.as_ptr(), out.as_mut_ptr(), places) };
        }
        supported
    }

    /// [`f32s`] for `f64`.
    pub fn f64s(data: &[f64], out: &mut [f64], places: Places) -> bool {
        #[target_feature(enable = "avx")]
        unsafe fn run(data: *const f64, out: *mut f64, places: Places) {
            unsafe {
                tiles::<f64, 4>(data, out, places, |from, step, to, stride| {
                    square_f64(from, step, to, stride)
                })
            }
        }
        places.check(data.len(), out.len());
        let supported = is_x86_feature_detected!("avx");
        if supported {
            // SAFETY: AVX was just detected, and the extents just checked.
            unsafe { run(data.as_ptr(), out.as_mut_ptr(), places) };
        }
        supported
    }

    /// Transpose by `N × N` squares, grouped so that each cache line read or
    /// written is finished with at once, and in tiles that touch few pages.
    ///
    /// # Safety
    ///
    /// Every element must lie where [`Places::check`] requires, and `square` must
    /// transpose an `N × N` block between two places, given its rows' steps.
    #[inline(always)]
    unsafe fn tiles<T: Copy, const N: usize>(
        from: *const T,
        to: *mut T,
        Places {
            rows,
            cols,
            step,
            stride,
        }: Places,
        square: impl Fn(*const T, usize, *mut T, usize),
    ) {
        const TILE: usize = 256;
        let line = 64 / size_of::<T>();
        let (whole_rows, whole_cols) = (rows / N * N, cols / N * N);
        for i0 in (0..whole_rows).step_by(TILE) {
            let i1 = (i0 + TILE).min(whole_rows);
            for j0 in (0..whole_cols).step_by(line) {
                let j1 = (j0 + line).min(whole_cols);
                for i2 in (i0..i1).step_by(line) {
                    // The next lines down: the hardware does not see them coming
                    // through this many streams.
                    for k in 0..line {
                        let source = from.wrapping_add((i2 + line + k) * step + j0);
                        let target = to.wrapping_add((j0 + k) * stride + i2 + line);
                        // A prefetch may name any address.
                        _mm_prefetch::<_MM_HINT_T0>(source.cast());
                        _mm_prefetch::<_MM_HINT_T0>(target.cast_const().cast());
                    }
                    for j in (j0..j1).step_by(N) {
                        for i in (i2..(i2 + line).min(i1)).step_by(N) {
                            // SAFETY: the block lies within the whole squares.
                            unsafe {
                                square(from.add(i * step + j), step, to.add(j * stride + i), stride)
                            };
                        }
                    }
                }
            }
        }
        for j in 0..cols {
            let first = if j < whole_cols { whole_rows } else { 0 };
            for i in first..rows {
                // SAFETY: the element is within both, as the caller promised.
                unsafe { *to.add(j * stride + i) = *from.add(i * step + j) };
            }
        }
    }

    /// # Safety
    ///
    /// As for [`square`](super::transpose_f32::square), for 4×4 blocks.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn square_f64(from: *const f64, step: usize, to: *mut f64, stride: usize) {
        let row = |k: usize| unsafe { _mm256_loadu_pd(from.add(k * step)) };
        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
        let (a, b) = (_mm256_unpacklo_pd(r0, r1), _mm256_unpackhi_pd(r0, r1));
        let (c, d) = (_mm256_unpacklo_pd(r2, r3), _mm256_unpackhi_pd(r2, r3));
        let columns = [
            _mm256_permute2f128_pd::<0x20>(a, c),
            _mm256_permute2f128_pd::<0x20>(b, d),
            _mm256_permute2f128_pd::<0x31>(a, c),
            _mm256_permute2f128_pd::<0x31>(b, d),
        ];
        for (k, column) in columns.into_iter().enumerate() {
            unsafe { _mm256_storeu_pd(to.add(k * stride), column) };
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn every_shape_transposes_and_leaves_the_gaps() {
            for rows in [0, 1, 3, 4, 8, 15, 16, 17, 65, 300] {
                for cols in [0, 1, 4, 7, 8, 16, 23, 64, 71] {
                    for gap in [0, 3] {
                        let places = Places {
                            rows,
                            cols,
                            step: cols + gap,
                            stride: rows + gap,
                        };
                        let data: Vec<f64> = (0..rows * places.step).map(|i| i as f64).collect();
                        let narrow: Vec<f32> = data.iter().map(|&x| x as f32).collect();
                        let mut wide_out = vec![-1.0; cols * places.stride];
                        let mut out = vec![-1.0; cols * places.stride];
                        if !f64s(&data, &mut wide_out, places) || !f32s(&narrow, &mut out, places) {
                            return;
                        }
                        for (at, (&x, &wide)) in out.iter().zip(&wide_out).enumerate() {
                            let (j, i) = (at / places.stride, at % places.stride);
                            let want = if i < rows {
                                data[i * places.step + j]
                            } else {
                                -1.0
                            };
                            assert_eq!((f64::from(x), wide), (want, want), "{places:?}");
                        }
                    }
                }
            }
        }

        #[test]
        #[should_panic(expected = "does not fit")]
        fn a_short_output_panics() {
            let places = Places {
                rows: 8,
                cols: 8,
                step: 8,
                stride: 9,
            };
            f32s(&[0.0; 64], &mut [0.0; 64], places);
        }
    }
}

macro_rules! fft_kernels {
    (
        $(#[$doc:meta])* mod $modname:ident, ty = $t:ty, vec = $vec:ty, points = $points:literal,
        load = $load:ident, store = $store:ident,
        add = $add:ident, sub = $sub:ident, mul = $mul:ident, addsub = $addsub:ident,
        real = $real:expr, im = $im:expr, swap = $swap:expr,
        turn = $turn:expr, back = $back:expr $(,)?
    ) => {
        $(#[$doc])*
        pub mod $modname {
            use core::arch::x86_64::*;
            use std::arch::is_x86_feature_detected;
            use std::cell::RefCell;

            #[allow(unused_imports)]
            use super::{back_f64, turn_f32, turn_f64};

            /// Points whose twiddles a thread keeps for its next transform.
            const KEPT: usize = 1 << 16;
            /// Points transformed together, few enough for the L1 cache.
            const BLOCK: usize = 16 * 1024 / (2 * size_of::<$t>());

            /// The twiddles of every stage up to some length: those of the stage
            /// that joins halves of `h` points are `h` pairs from `2(h − 1)` on.
            struct Twiddles {
                direction: $t,
                points: usize,
                values: Vec<$t>,
            }

            impl Twiddles {
                fn new(points: usize, direction: $t) -> Self {
                    let mut values = Vec::with_capacity(2 * points);
                    let mut len = 2;
                    while len <= points {
                        crate::tensors::fft::stage_twiddles(
                            len,
                            f64::from(direction),
                            |_, real, im| values.extend([real as $t, im as $t]),
                        );
                        len *= 2;
                    }
                    Twiddles { direction, points, values }
                }
            }

            /// Radix-2 FFT over an interleaved complex buffer.
            pub fn radix2(buf: &mut [$t], n: usize, direction: $t) {
                crate::simd::contract::fft("radix2", buf.len(), n);
                if n <= 1 {
                    return;
                }
                thread_local! {
                    static LAST: RefCell<[Option<Twiddles>; 2]> = const { RefCell::new([None, None]) };
                }
                if n > KEPT {
                    return transform(buf, n, &Twiddles::new(n, direction).values);
                }
                LAST.with_borrow_mut(|last| {
                    let kept = &mut last[usize::from(direction > 0.0)];
                    let reusable = kept
                        .as_ref()
                        .is_some_and(|t| t.points >= n && t.direction == direction);
                    if !reusable {
                        *kept = Some(Twiddles::new(n, direction));
                    }
                    transform(buf, n, &kept.as_ref().expect("just made").values);
                });
            }

            fn transform(buf: &mut [$t], n: usize, twiddles: &[$t]) {
                let shift = usize::BITS - n.trailing_zeros();
                for i in 1..n {
                    let reversed = i.reverse_bits() >> shift;
                    if i < reversed {
                        buf.swap(2 * i, 2 * reversed);
                        buf.swap(2 * i + 1, 2 * reversed + 1);
                    }
                }
                if n >= 4 * $points && is_x86_feature_detected!("avx") {
                    // SAFETY: AVX was just detected; `radix2` checked that `n` is
                    // a power of two and `buf` holds as many points, and
                    // `twiddles` covers at least that many.
                    return unsafe { stages_avx(buf.as_mut_ptr(), n, twiddles.as_ptr()) };
                }
                let mut half = 1;
                while half < n {
                    let stage = &twiddles[2 * (half - 1)..][..2 * half];
                    for block in buf.chunks_exact_mut(4 * half) {
                        let (even, odd) = block.split_at_mut(2 * half);
                        for ((even, odd), twiddle) in even
                            .chunks_exact_mut(2)
                            .zip(odd.chunks_exact_mut(2))
                            .zip(stage.chunks_exact(2))
                        {
                            let real = odd[0] * twiddle[0] - odd[1] * twiddle[1];
                            let im = odd[0] * twiddle[1] + odd[1] * twiddle[0];
                            (odd[0], odd[1]) = (even[0] - real, even[1] - im);
                            (even[0], even[1]) = (even[0] + real, even[1] + im);
                        }
                    }
                    half *= 2;
                }
            }

            /// Every stage of the transform. Stages run two at a time, so each
            /// point is loaded half as often, but do the arithmetic the scalar
            /// loop does one after the other.
            ///
            /// # Safety
            ///
            /// The CPU must support `avx`, `n` must be a power of two of at least
            /// four vectors, `buf` must hold `n` points, and `twiddles` the stages
            /// up to `n`.
            #[target_feature(enable = "avx")]
            unsafe fn stages_avx(buf: *mut $t, n: usize, twiddles: *const $t) {
                let block = BLOCK.min(n);
                let mut reached = 0;
                for start in (0..n).step_by(block) {
                    let buf = buf.add(2 * start);
                    first_stages_avx(buf, block, twiddles);
                    reached = later_stages_avx(buf, block, 4, twiddles);
                }
                later_stages_avx(buf, n, reached, twiddles);
            }

            /// The stages from the one joining halves of `half` points up to `n`.
            ///
            /// # Safety
            ///
            /// As for [`stages_avx`], with a vector or more in each half.
            #[target_feature(enable = "avx")]
            unsafe fn later_stages_avx(
                buf: *mut $t,
                n: usize,
                mut half: usize,
                twiddles: *const $t,
            ) -> usize {
                if (n / half).trailing_zeros() % 2 == 1 {
                    let stage = twiddles.add(2 * (half - 1));
                    for start in (0..n).step_by(2 * half) {
                        let (even, odd) = (buf.add(2 * start), buf.add(2 * (start + half)));
                        for at in (0..2 * half).step_by(2 * $points) {
                            let (x, y) = butterfly(
                                $load(even.add(at)),
                                $load(odd.add(at)),
                                $load(stage.add(at)),
                            );
                            $store(even.add(at), x);
                            $store(odd.add(at), y);
                        }
                    }
                    half *= 2;
                }
                while half < n {
                    let stage = twiddles.add(2 * (half - 1));
                    let next = twiddles.add(2 * (2 * half - 1));
                    for start in (0..n).step_by(4 * half) {
                        let quarter = |k: usize| buf.add(2 * (start + k * half));
                        for at in (0..2 * half).step_by(2 * $points) {
                            let points = std::array::from_fn(|k| $load(quarter(k).add(at)));
                            let joined = two_stages(
                                points,
                                $load(stage.add(at)),
                                $load(next.add(at)),
                                $load(next.add(2 * half + at)),
                            );
                            for (k, points) in joined.into_iter().enumerate() {
                                $store(quarter(k).add(at), points);
                            }
                        }
                    }
                    half *= 4;
                }
                half
            }

            /// The first two stages, whose halves are shorter than a vector: as
            /// many groups of four points as a vector has lanes, turned so that
            /// each vector holds one point of every group.
            ///
            /// # Safety
            ///
            /// As for [`stages_avx`].
            #[target_feature(enable = "avx")]
            unsafe fn first_stages_avx(buf: *mut $t, n: usize, twiddles: *const $t) {
                let pair = |at: usize| -> $vec {
                    let pair: [$t; 2 * $points] =
                        std::array::from_fn(|k| unsafe { *twiddles.add(2 * at + k % 2) });
                    unsafe { $load(pair.as_ptr()) }
                };
                let (first, second, third) = (pair(0), pair(1), pair(2));
                for start in (0..n).step_by(4 * $points) {
                    let buf = buf.add(2 * start);
                    let groups: [$vec; 4] =
                        std::array::from_fn(|k| unsafe { $load(buf.add(2 * $points * k)) });
                    let joined = two_stages($turn(groups), first, second, third);
                    for (k, points) in $back(joined).into_iter().enumerate() {
                        $store(buf.add(2 * $points * k), points);
                    }
                }
            }

            /// `(even + odd·twiddle, even − odd·twiddle)`.
            #[inline]
            #[target_feature(enable = "avx")]
            fn butterfly(even: $vec, odd: $vec, twiddle: $vec) -> ($vec, $vec) {
                let (real, im) = ($real(odd), $im(odd));
                let product = $addsub($mul(real, twiddle), $mul(im, $swap(twiddle)));
                ($add(even, product), $sub(even, product))
            }

            /// A stage and the next one over four quarters of a block: `stage`
            /// joins neighbouring quarters, and `low` and `high` the halves.
            #[inline]
            #[target_feature(enable = "avx")]
            fn two_stages([a, b, c, d]: [$vec; 4], stage: $vec, low: $vec, high: $vec) -> [$vec; 4] {
                let (a, b) = butterfly(a, b, stage);
                let (c, d) = butterfly(c, d, stage);
                let (a, c) = butterfly(a, c, low);
                let (b, d) = butterfly(b, d, high);
                [a, b, c, d]
            }

            #[cfg(test)]
            mod tests {
                use super::*;

                /// The paired vector stages against one scalar stage at a time.
                #[test]
                fn the_vector_stages_match_the_scalar_ones_bit_for_bit() {
                    for log in 0..15 {
                        let n = 1usize << log;
                        for direction in [-1.0, 1.0] {
                            let mut buf: Vec<$t> = (0..2 * n)
                                .map(|i| ((i * 7919 + 13) % 1009) as $t / 311.0 - 1.6)
                                .collect();
                            let mut want = buf.clone();
                            radix2(&mut buf, n, direction);

                            let shift = (usize::BITS - log) % usize::BITS;
                            for i in 1..n {
                                let j = i.reverse_bits() >> shift;
                                if i < j {
                                    want.swap(2 * i, 2 * j);
                                    want.swap(2 * i + 1, 2 * j + 1);
                                }
                            }
                            let mut half = 1;
                            while half < n {
                                crate::tensors::fft::stage_twiddles(
                                    2 * half,
                                    f64::from(direction),
                                    |at, c, s| {
                                        let (c, s) = (c as $t, s as $t);
                                        for start in (0..n).step_by(2 * half) {
                                            let (e, o) = (2 * (start + at), 2 * (start + at + half));
                                            let real = want[o] * c - want[o + 1] * s;
                                            let im = want[o] * s + want[o + 1] * c;
                                            (want[o], want[o + 1]) = (want[e] - real, want[e + 1] - im);
                                            (want[e], want[e + 1]) = (want[e] + real, want[e + 1] + im);
                                        }
                                    },
                                );
                                half *= 2;
                            }
                            let bits = |v: &[$t]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                            assert!(bits(&buf) == bits(&want), "{n} points");
                        }
                    }
                }
            }
        }
    };
}

fft_kernels! {
    /// The `f32` transform.
    mod fft_f32, ty = f32, vec = __m256, points = 4,
    load = _mm256_loadu_ps, store = _mm256_storeu_ps,
    add = _mm256_add_ps, sub = _mm256_sub_ps, mul = _mm256_mul_ps, addsub = _mm256_addsub_ps,
    real = _mm256_moveldup_ps, im = _mm256_movehdup_ps,
    swap = _mm256_permute_ps::<0b1011_0001>,
    turn = turn_f32, back = turn_f32,
}

fft_kernels! {
    /// The `f64` transform.
    mod fft_f64, ty = f64, vec = __m256d, points = 2,
    load = _mm256_loadu_pd, store = _mm256_storeu_pd,
    add = _mm256_add_pd, sub = _mm256_sub_pd, mul = _mm256_mul_pd, addsub = _mm256_addsub_pd,
    real = _mm256_movedup_pd, im = _mm256_permute_pd::<0b1111>,
    swap = _mm256_permute_pd::<0b0101>,
    turn = turn_f64, back = back_f64,
}

/// Four groups of four complex `f32`s, a group to a vector, as a vector of
/// every group's first point, second point and so on; its own inverse.
#[inline]
#[target_feature(enable = "avx")]
fn turn_f32(groups: [__m256; 4]) -> [__m256; 4] {
    let [a, b, c, d] = groups.map(|group| _mm256_castps_pd(group));
    let (ab, ab_high) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
    let (cd, cd_high) = (_mm256_unpacklo_pd(c, d), _mm256_unpackhi_pd(c, d));
    [
        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(ab, cd)),
        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(ab_high, cd_high)),
        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(ab, cd)),
        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(ab_high, cd_high)),
    ]
}

/// [`turn_f32`] for two groups of four complex `f64`s, two vectors to a group.
#[inline]
#[target_feature(enable = "avx")]
fn turn_f64([a, b, c, d]: [__m256d; 4]) -> [__m256d; 4] {
    [
        _mm256_permute2f128_pd::<0x20>(a, c),
        _mm256_permute2f128_pd::<0x31>(a, c),
        _mm256_permute2f128_pd::<0x20>(b, d),
        _mm256_permute2f128_pd::<0x31>(b, d),
    ]
}

/// The inverse of [`turn_f64`].
#[inline]
#[target_feature(enable = "avx")]
fn back_f64([a, b, c, d]: [__m256d; 4]) -> [__m256d; 4] {
    [
        _mm256_permute2f128_pd::<0x20>(a, b),
        _mm256_permute2f128_pd::<0x20>(c, d),
        _mm256_permute2f128_pd::<0x31>(a, b),
        _mm256_permute2f128_pd::<0x31>(c, d),
    ]
}
