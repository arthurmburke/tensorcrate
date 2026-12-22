//! Conversion between element types.

use std::any::TypeId;

use crate::numbers::Real;

/// `values` as `U`s: a copy when the types are the same, and otherwise one
/// rounding per element, through the exact `f64` widening.
pub(super) fn convert<T: Real, U: Real>(values: &[T]) -> Vec<U> {
    match same::<T, U>(values) {
        Some(values) => values.to_vec(),
        None => {
            let mut out = vec![U::zero(); values.len()];
            convert_into(values, &mut out);
            out
        }
    }
}

/// Convert `values` into `out`, element for element.
pub(super) fn convert_into<T: Real, U: Real>(values: &[T], out: &mut [U]) {
    match same::<T, U>(values) {
        Some(values) => out.copy_from_slice(values),
        None if crate::compact::convert(values, out) => {}
        None => {
            for (out, &x) in out.iter_mut().zip(values) {
                *out = U::from_f64(x.into_f64());
            }
        }
    }
}

/// `&[T]` as `&[U]` when they are the same type. A no-op conversion is the
/// common case — `f32` data under `f32` arithmetic — and this is what keeps it
/// a `memcpy`.
pub(super) fn same<T: 'static, U: 'static>(values: &[T]) -> Option<&[U]> {
    // SAFETY: equal `TypeId`s mean one type, so the layouts are identical.
    (TypeId::of::<T>() == TypeId::of::<U>())
        .then(|| unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<U>(), values.len()) })
}

/// The mutable form of [`same`].
#[cfg_attr(
    not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))),
    allow(dead_code)
)]
pub(super) fn same_mut<T: 'static, U: 'static>(values: &mut [T]) -> Option<&mut [U]> {
    // SAFETY: as in `same`.
    (TypeId::of::<T>() == TypeId::of::<U>()).then(|| unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<U>(), values.len())
    })
}
