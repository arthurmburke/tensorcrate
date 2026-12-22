//! The per-tile kernels: the SIMD tier where the build has one for the element
//! type, and otherwise the scalar definitions the SIMD kernels are tested
//! against.

#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
use super::convert::{same, same_mut};
use super::unfused::scalar_binary;
use crate::numbers::Real;
use crate::tensors::{Analytic, BinaryOp, Compare};

pub fn elementwise<T: Real>(a: &[T], b: &[T], op: BinaryOp, out: &mut [T]) {
    if crate::compact::elementwise(a, b, op, out) {
        return;
    }
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    if op != BinaryOp::Rem {
        if let (Some(a), Some(b), Some(out)) = (
            same::<T, f32>(a),
            same::<T, f32>(b),
            same_mut::<T, f32>(out),
        ) {
            return crate::simd::f32k::elementwise(a, b, op, out);
        }
        if let (Some(a), Some(b), Some(out)) = (
            same::<T, f64>(a),
            same::<T, f64>(b),
            same_mut::<T, f64>(out),
        ) {
            return crate::simd::f64k::elementwise(a, b, op, out);
        }
    }
    for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
        *out = scalar_binary(op, a, b);
    }
}

pub fn broadcast<T: Real>(values: &[T], scalar: T, op: BinaryOp, scalar_left: bool, out: &mut [T]) {
    if crate::compact::broadcast(values, scalar, op, scalar_left, out) {
        return;
    }
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    if op != BinaryOp::Rem {
        if let (Some(values), Some(scalar), Some(out)) = (
            same::<T, f32>(values),
            same::<T, f32>(std::slice::from_ref(&scalar)),
            same_mut::<T, f32>(out),
        ) {
            return crate::simd::f32k::broadcast(values, scalar[0], op, scalar_left, out);
        }
        if let (Some(values), Some(scalar), Some(out)) = (
            same::<T, f64>(values),
            same::<T, f64>(std::slice::from_ref(&scalar)),
            same_mut::<T, f64>(out),
        ) {
            return crate::simd::f64k::broadcast(values, scalar[0], op, scalar_left, out);
        }
    }
    for (out, &x) in out.iter_mut().zip(values) {
        *out = if scalar_left {
            scalar_binary(op, scalar, x)
        } else {
            scalar_binary(op, x, scalar)
        };
    }
}

pub fn compare<T: Real>(a: &[T], b: &[T], op: Compare, out: &mut [T]) {
    if crate::compact::compare(a, b, op, out) {
        return;
    }
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        if let (Some(a), Some(b), Some(out)) = (
            same::<T, f32>(a),
            same::<T, f32>(b),
            same_mut::<T, f32>(out),
        ) {
            return crate::simd::f32k::compare(a, b, op, out);
        }
        if let (Some(a), Some(b), Some(out)) = (
            same::<T, f64>(a),
            same::<T, f64>(b),
            same_mut::<T, f64>(out),
        ) {
            return crate::simd::f64k::compare(a, b, op, out);
        }
    }
    for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
        *out = op.value(a, b);
    }
}

pub fn compare_scalar<T: Real>(
    values: &[T],
    scalar: T,
    op: Compare,
    scalar_left: bool,
    out: &mut [T],
) {
    if crate::compact::compare_scalar(values, scalar, op, scalar_left, out) {
        return;
    }
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        if let (Some(values), Some(scalar), Some(out)) = (
            same::<T, f32>(values),
            same::<T, f32>(std::slice::from_ref(&scalar)),
            same_mut::<T, f32>(out),
        ) {
            return crate::simd::f32k::compare_scalar(values, scalar[0], op, scalar_left, out);
        }
        if let (Some(values), Some(scalar), Some(out)) = (
            same::<T, f64>(values),
            same::<T, f64>(std::slice::from_ref(&scalar)),
            same_mut::<T, f64>(out),
        ) {
            return crate::simd::f64k::compare_scalar(values, scalar[0], op, scalar_left, out);
        }
    }
    for (out, &x) in out.iter_mut().zip(values) {
        *out = if scalar_left {
            op.value(scalar, x)
        } else {
            op.value(x, scalar)
        };
    }
}

/// `sqrt` is correctly rounded in hardware, so its vector form is exact; the
/// other functions are the vectorized `vmath` ones, which the unfused
/// kernels use too.
pub fn unary<T: Real>(values: &[T], op: Analytic, out: &mut [T]) {
    if op == Analytic::Sqrt && crate::compact::sqrt(values, out) {
        return;
    }
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    if op == Analytic::Sqrt {
        if let (Some(values), Some(out)) = (same::<T, f32>(values), same_mut::<T, f32>(out)) {
            return crate::simd::f32k::sqrt(values, out);
        }
        if let (Some(values), Some(out)) = (same::<T, f64>(values), same_mut::<T, f64>(out)) {
            return crate::simd::f64k::sqrt(values, out);
        }
    }
    crate::vmath::unary_slice(op, values, out);
}
