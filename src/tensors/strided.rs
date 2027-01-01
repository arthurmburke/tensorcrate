//! The host kernels that read their operands through strided layouts: a
//! broadcast binary operation, an axis reduction and an axis arg-reduction.
//!
//! They are the [`Host`](super::Host) implementations of the matching
//! [`Kernels`](super::Kernels) methods, and the CPU path the `Metal` ones fall
//! back to over shared memory. Each walks its layout with
//! [`for_each_run`](super::layout::for_each_run), so an operand is read in
//! place whatever its strides — a zero stride, which is how a broadcast
//! repeats an element, included — and nothing is copied into order first.

use std::any::TypeId;

use super::kernels::{AxisReduction, Pairwise};
use super::layout::{contiguous_strides, for_each_run};
use super::{BinaryOp, Compare, Reduce};
use crate::numbers::Real;

/// A strided layout over a slice: element `[i₀, …]` is
/// `values[offset + Σ iₖ·strides[k]]`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Layout<'a, T> {
    pub(crate) values: &'a [T],
    pub(crate) shape: &'a [usize],
    pub(crate) strides: &'a [usize],
    pub(crate) offset: usize,
}

/// `op(a, b)` over the two layouts' common shape, in row-major order.
pub(crate) fn binary<T: Real>(a: Layout<'_, T>, b: Layout<'_, T>, op: Pairwise) -> Vec<T> {
    assert_eq!(
        a.shape, b.shape,
        "strided binary: the operands' shapes differ"
    );
    // One instantiation per operation, so each inner loop is a plain one.
    match op {
        Pairwise::Arithmetic(BinaryOp::Add) => zip(a, b, |x, y| x + y),
        Pairwise::Arithmetic(BinaryOp::Sub) => zip(a, b, |x, y| x - y),
        Pairwise::Arithmetic(BinaryOp::Mul) => zip(a, b, |x, y| x * y),
        Pairwise::Arithmetic(BinaryOp::Div) => zip(a, b, |x, y| x / y),
        Pairwise::Arithmetic(BinaryOp::Rem) => zip(a, b, |x, y| x % y),
        Pairwise::Compare(Compare::Min) => zip(a, b, |x, y| Compare::Min.value(x, y)),
        Pairwise::Compare(Compare::Max) => zip(a, b, |x, y| Compare::Max.value(x, y)),
        Pairwise::Compare(compare) => zip(a, b, |x, y| compare.value(x, y)),
        Pairwise::Power => zip(a, b, |x, y| Pairwise::Power.value(x, y)),
    }
}

fn zip<T: Copy + 'static>(a: Layout<'_, T>, b: Layout<'_, T>, f: impl Fn(T, T) -> T) -> Vec<T> {
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        // An operand whose rows step through storage is put in order first, by
        // the vectorized transpose.
        let count = a.shape.iter().product();
        let turned = |x: Layout<'_, T>| {
            let from = super::backend::Strided {
                offset: x.offset,
                strides: x.strides,
            };
            super::backend::turned_copy(x.values, x.shape, from, count)
        };
        let (left, right) = (turned(a), turned(b));
        if left.is_some() || right.is_some() {
            let strides = contiguous_strides(a.shape);
            let in_order = |values| Layout {
                values,
                shape: a.shape,
                strides: &strides,
                offset: 0,
            };
            return zip_runs(
                left.as_deref().map_or(a, in_order),
                right.as_deref().map_or(b, in_order),
                f,
            );
        }
    }
    zip_runs(a, b, f)
}

fn zip_runs<T: Copy>(a: Layout<'_, T>, b: Layout<'_, T>, f: impl Fn(T, T) -> T) -> Vec<T> {
    let mut out = Vec::with_capacity(a.shape.iter().product());
    crate::parallel::wide(|| {
        for_each_run(
            a.shape,
            [a.offset, b.offset],
            [a.strides, b.strides],
            |[x, y], len, steps| {
                let (left, right) = (a.values, b.values);
                match steps {
                    [1, 1] => out.extend(
                        left[x..x + len]
                            .iter()
                            .zip(&right[y..y + len])
                            .map(|(&l, &r)| f(l, r)),
                    ),
                    [1, 0] => {
                        let r = right[y];
                        out.extend(left[x..x + len].iter().map(|&l| f(l, r)));
                    }
                    [0, 1] => {
                        let l = left[x];
                        out.extend(right[y..y + len].iter().map(|&r| f(l, r)));
                    }
                    [step_x, step_y] => {
                        out.extend((0..len).map(|k| f(left[x + k * step_x], right[y + k * step_y])))
                    }
                }
            },
        )
    });
    out
}

/// The strides that place each element of `shape` at its result when `axes`
/// are folded away: the row-major strides of the kept axes, and zero along a
/// folded one.
fn result_strides(shape: &[usize], axes: &[usize]) -> Vec<usize> {
    let kept = (0..shape.len())
        .filter(|axis| !axes.contains(axis))
        .map(|axis| shape[axis])
        .collect::<Vec<_>>();
    let kept_strides = contiguous_strides(&kept);
    let mut next = 0;
    (0..shape.len())
        .map(|axis| {
            if axes.contains(&axis) {
                0
            } else {
                next += 1;
                kept_strides[next - 1]
            }
        })
        .collect()
}

/// `input` folded over `axes` by `op`, one result per index of the other
/// axes. `f64` accumulates in `f64`, every other type in `f32`, and each
/// result rounds to `T` once.
pub(crate) fn reduce<T: Real>(input: Layout<'_, T>, axes: &[usize], op: AxisReduction) -> Vec<T> {
    if TypeId::of::<T>() == TypeId::of::<f64>() {
        reduce_in::<T, f64>(input, axes, op)
    } else {
        reduce_in::<T, f32>(input, axes, op)
    }
}

/// [`reduce`] with accumulator type `A`.
///
/// The input is walked once in its own row-major order, each element folded
/// into the accumulator of the result it belongs to, so the input is read in
/// the order it lies whichever axes fold. A slice whose elements are adjacent
/// folds as [`Vector::reduce`](super::Vector::reduce) does, over several partial
/// results, so its sum may round differently from one left to right.
fn reduce_in<T: Real, A: Real>(input: Layout<'_, T>, axes: &[usize], op: AxisReduction) -> Vec<T> {
    let to = result_strides(input.shape, axes);
    let results = (0..input.shape.len())
        .filter(|axis| !axes.contains(axis))
        .map(|axis| input.shape[axis])
        .product::<usize>();
    let depth = axes
        .iter()
        .map(|&axis| input.shape[axis])
        .product::<usize>();
    let count = A::from_f64(depth as f64);
    let means = || {
        let mut totals = vec![A::zero(); results];
        fold(input, &to, &mut totals, Folding::Element(Reduce::Sum));
        totals
            .into_iter()
            .map(|total| total / count)
            .collect::<Vec<_>>()
    };
    let totals = match op {
        AxisReduction::Fold(reduce) => {
            let mut totals = vec![reduce.identity(); results];
            fold(input, &to, &mut totals, Folding::Element(reduce));
            totals
        }
        AxisReduction::Mean => means(),
        AxisReduction::Variance { divisor } => {
            let means = means();
            let mut totals = vec![A::zero(); results];
            fold(input, &to, &mut totals, Folding::Deviation(&means));
            let divisor = A::from_f64(divisor as f64);
            totals.into_iter().map(|total| total / divisor).collect()
        }
    };
    totals
        .into_iter()
        .map(|total| T::from_f64(total.into_f64()))
        .collect()
}

/// What [`fold`] adds each element to its accumulator as.
#[derive(Copy, Clone)]
enum Folding<'a, A> {
    /// The element itself, by a [`Reduce`].
    Element(Reduce),
    /// The square of its difference from the mean of its slice.
    Deviation(&'a [A]),
}

impl<A: Real> Folding<'_, A> {
    #[inline(always)]
    fn combine(self, total: A, x: A, slot: usize) -> A {
        match self {
            Folding::Element(op) => op.combine(total, x),
            Folding::Deviation(means) => {
                let deviation = x - means[slot];
                total + deviation * deviation
            }
        }
    }

    /// Fold adjacent elements into the accumulators from `at` on, `result_step`
    /// apart: zero for one slice's elements, one for one element of each slice.
    fn adjacent(self, totals: &mut [A], values: &[A], at: usize, result_step: usize) {
        if result_step == 0 {
            totals[at] = self.run(totals[at], values, at);
        } else {
            self.across(&mut totals[at..at + values.len()], values, at);
        }
    }

    /// Fold adjacent elements of one slice into its accumulator, with the
    /// vectorized whole-slice folds where the build has them.
    fn run(self, total: A, values: &[A], slot: usize) -> A {
        #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            use super::simd_dispatch::{reduce, sum_squared_deviations};
            match self {
                Folding::Element(op) => {
                    if let Some(part) = reduce(values, op) {
                        return op.combine(total, part);
                    }
                }
                Folding::Deviation(means) => {
                    if let Some(part) = sum_squared_deviations(values, means[slot]) {
                        return total + part;
                    }
                }
            }
        }
        values
            .iter()
            .fold(total, |total, &x| self.combine(total, x, slot))
    }

    /// Fold each of `values` into the accumulator beside it, the first of them
    /// `slot`'s.
    fn across(self, totals: &mut [A], values: &[A], slot: usize) {
        #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            use super::simd_dispatch::{accumulate, accumulate_squared_deviations, compare_assign};
            let ran = match self {
                Folding::Element(Reduce::Sum) => accumulate(totals, values),
                Folding::Element(Reduce::Min) => compare_assign(totals, values, Compare::Min),
                Folding::Element(Reduce::Max) => compare_assign(totals, values, Compare::Max),
                Folding::Deviation(means) => {
                    let means = &means[slot..slot + values.len()];
                    accumulate_squared_deviations(totals, values, means)
                }
            };
            if ran {
                return;
            }
        }
        for (k, (total, &x)) in totals.iter_mut().zip(values).enumerate() {
            *total = self.combine(*total, x, slot + k);
        }
    }
}

/// Fold every element of `input`, widened to `A`, into the accumulator `to`
/// places it at.
fn fold<T: Real, A: Real>(
    input: Layout<'_, T>,
    to: &[usize],
    accumulators: &mut [A],
    folding: Folding<'_, A>,
) {
    /// Elements widened at a time.
    const BLOCK: usize = 512;
    let mut wide = [A::zero(); BLOCK];
    for_each_run(
        input.shape,
        [input.offset, 0],
        [input.strides, to],
        |[from, at], len, [step, result_step]| {
            if step == 1 && result_step <= 1 {
                let values = &input.values[from..from + len];
                if let Some(values) = same::<T, A>(values) {
                    return folding.adjacent(accumulators, values, at, result_step);
                }
                for (k, values) in values.chunks(BLOCK).enumerate() {
                    let wide = &mut wide[..values.len()];
                    if !crate::compact::convert(values, wide) {
                        for (wide, x) in wide.iter_mut().zip(values) {
                            *wide = A::from_f64(x.into_f64());
                        }
                    }
                    folding.adjacent(
                        accumulators,
                        wide,
                        at + k * BLOCK * result_step,
                        result_step,
                    );
                }
                return;
            }
            for k in 0..len {
                let slot = at + k * result_step;
                let x = A::from_f64(input.values[from + k * step].into_f64());
                accumulators[slot] = folding.combine(accumulators[slot], x, slot);
            }
        },
    );
}

/// `&[T]` as `&[U]` when they are the same type.
fn same<T: 'static, U: 'static>(values: &[T]) -> Option<&[U]> {
    (TypeId::of::<T>() == TypeId::of::<U>()).then(|| {
        // SAFETY: one type, so one layout.
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<U>(), values.len()) }
    })
}

/// Whether `x`, at a later position, replaces `best` as the extreme `op`
/// looks for: it is a number, and `best` is a NaN or `x` is strictly past it.
fn replaces<T: Real>(op: Reduce, x: T, best: T) -> bool {
    if x.is_nan() {
        return false;
    }
    best.is_nan()
        || match op {
            Reduce::Min => x < best,
            _ => x > best,
        }
}

/// The extreme element of `values` and its first position, passing over NaNs;
/// `None` if there is nothing else.
fn first_extreme<T: Real>(values: &[T], op: Reduce) -> Option<(usize, T)> {
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        use super::simd_dispatch::{position, reduce};
        if let Some(extreme) = reduce(values, op)
            && let Some(first) = position(values, extreme)
        {
            return first.map(|k| (k, values[k]));
        }
    }
    let mut best: Option<(usize, T)> = None;
    for (k, &x) in values.iter().enumerate() {
        if replaces(op, x, best.map_or(T::nan(), |(_, best)| best)) {
            best = Some((k, x));
        }
    }
    best
}

/// Put `coordinate` in each position whose slice's element here is `past` its
/// best so far, or is the first number there.
fn arg_across<T: Real>(
    values: &[T],
    best: &mut [T],
    positions: &mut [u32],
    coordinate: usize,
    past: impl Fn(T, T) -> bool,
) {
    /// Elements decided on before any is replaced. Loops this simple vectorize,
    /// where one doing both does not.
    const BLOCK: usize = 64;
    let coordinate = coordinate as u32;
    crate::parallel::wide(|| {
        let mut masks = [0u32; BLOCK];
        for ((values, best), positions) in values
            .chunks(BLOCK)
            .zip(best.chunks_mut(BLOCK))
            .zip(positions.chunks_mut(BLOCK))
        {
            for ((mask, &x), &kept) in masks.iter_mut().zip(values).zip(&*best) {
                let take = past(x, kept) | (kept.is_nan() & !x.is_nan());
                *mask = u32::from(take).wrapping_neg();
            }
            for ((&mask, &x), kept) in masks.iter().zip(values).zip(best) {
                *kept = if mask != 0 { x } else { *kept };
            }
            for (&mask, position) in masks.iter().zip(positions) {
                *position = (coordinate & mask) | (*position & !mask);
            }
        }
    });
}

/// The position along `axis` of each slice's extreme element — see
/// [`Kernels::arg_reduce`](super::Kernels::arg_reduce).
pub(crate) fn arg_reduce<T: Real>(input: Layout<'_, T>, axis: usize, op: Reduce) -> Vec<u32> {
    let to = result_strides(input.shape, &[axis]);
    // A third operand whose only stride is along `axis` walks the coordinate.
    let mut along = vec![0; input.shape.len()];
    along[axis] = 1;
    let results = input.shape.iter().product::<usize>() / input.shape[axis];
    let mut best = vec![T::nan(); results];
    let mut positions = vec![0u32; results];
    for_each_run(
        input.shape,
        [input.offset, 0, 0],
        [input.strides, &to, &along],
        |[from, at, coordinate], len, [step, result_step, coordinate_step]| {
            if [step, result_step, coordinate_step] == [1, 0, 1] {
                // One slice, adjacent: its extreme, then where that first is.
                let values = &input.values[from..from + len];
                if let Some((k, x)) = first_extreme(values, op)
                    && replaces(op, x, best[at])
                {
                    best[at] = x;
                    positions[at] = (coordinate + k) as u32;
                }
                return;
            }
            if [step, result_step, coordinate_step] == [1, 1, 0] {
                // One element of each of `len` slices.
                let values = &input.values[from..from + len];
                let (best, positions) = (&mut best[at..at + len], &mut positions[at..at + len]);
                match op {
                    Reduce::Min => arg_across(values, best, positions, coordinate, |x, y| x < y),
                    _ => arg_across(values, best, positions, coordinate, |x, y| x > y),
                }
                return;
            }
            for k in 0..len {
                let slot = at + k * result_step;
                let x = input.values[from + k * step];
                if replaces(op, x, best[slot]) {
                    best[slot] = x;
                    positions[slot] = (coordinate + k * coordinate_step) as u32;
                }
            }
        },
    );
    positions
}
