//! Radix sort of plain floats in IEEE 754 `totalOrder`.
//!
//! In that order two values are equal only when their bits are, so any correct
//! sort gives the same result as [`slice::sort_unstable_by`] with
//! [`SortOrder::comparator`]; this one takes a fixed number of passes instead of
//! `log n` unpredictable comparisons.

use std::any::TypeId;

use half::{bf16, f16};

use super::SortOrder;

/// Elements below which a comparison sort is at least as fast.
const MIN_ELEMENTS: usize = 512;

/// Elements from which wider digits, and so fewer passes, pay for counting into
/// more buckets.
const WIDE_ELEMENTS: usize = 8 * 1024;

/// Sort `values` when they are plain floats, and enough of them; otherwise leave
/// them alone and answer `false`.
pub(super) fn sort<T: 'static>(values: &mut [T], order: SortOrder) -> bool {
    if values.len() < MIN_ELEMENTS {
        return false;
    }
    let descending = matches!(order, SortOrder::Descending);
    macro_rules! sort_as {
        ($($float:ty => $bits:ty),+) => {$(
            if TypeId::of::<T>() == TypeId::of::<$float>() {
                // SAFETY: `T` is the float, which has the size and alignment of
                // the integer, and any bits are a value of both.
                let keys = unsafe {
                    std::slice::from_raw_parts_mut(
                        values.as_mut_ptr().cast::<$bits>(),
                        values.len(),
                    )
                };
                const SIGN: $bits = 1 << (<$bits>::BITS - 1);
                // Unsigned integers in the values' order, or the reverse of it:
                // the negatives reversed, below the positives.
                let flip: $bits = if descending { !0 } else { 0 };
                for key in keys.iter_mut() {
                    let bits = *key;
                    *key = (if bits & SIGN != 0 { !bits } else { bits | SIGN }) ^ flip;
                }
                if keys.len() < WIDE_ELEMENTS || <$bits>::BITS == 16 {
                    sort_keys::<_, 8, 256>(keys, |key, shift| (key >> shift) as usize);
                } else {
                    sort_keys::<_, 11, 2048>(keys, |key, shift| (key >> shift) as usize);
                }
                for key in keys.iter_mut() {
                    let bits = *key ^ flip;
                    *key = if bits & SIGN != 0 { bits ^ SIGN } else { !bits };
                }
                return true;
            }
        )+};
    }
    sort_as!(f32 => u32, f64 => u64, f16 => u16, bf16 => u16);
    false
}

/// Least significant digit first, `DIGIT` bits at a time, skipping the digits
/// every key shares. `shifted` is a key without its lowest bits.
fn sort_keys<K: Copy + Default, const DIGIT: usize, const BUCKETS: usize>(
    keys: &mut [K],
    shifted: impl Fn(K, u32) -> usize,
) {
    const { assert!(BUCKETS == 1 << DIGIT) };
    let passes = (8 * size_of::<K>()).div_ceil(DIGIT);
    let digit = |key: K, pass: usize| shifted(key, (pass * DIGIT) as u32) % BUCKETS;
    let mut counts = vec![[0usize; BUCKETS]; passes];
    for &key in keys.iter() {
        for (pass, counts) in counts.iter_mut().enumerate() {
            counts[digit(key, pass)] += 1;
        }
    }
    let mut spare = vec![K::default(); keys.len()];
    let (mut from, mut to) = (&mut *keys, &mut spare[..]);
    let mut swapped = false;
    for (pass, next) in counts.iter_mut().enumerate() {
        if next[digit(from[0], pass)] == from.len() {
            continue;
        }
        // Where each bucket starts.
        let mut start = 0;
        for next in next.iter_mut() {
            start += std::mem::replace(next, start);
        }
        for &key in from.iter() {
            let slot = &mut next[digit(key, pass)];
            to[*slot] = key;
            *slot += 1;
        }
        std::mem::swap(&mut from, &mut to);
        swapped = !swapped;
    }
    if swapped {
        // `from` is the spare buffer, and `to` the caller's.
        to.copy_from_slice(from);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::Real;

    fn check<T: Real>(values: &[T], bits: impl Fn(&T) -> u64) {
        check_len(values, &bits);
        check_len(&values[..values.len().min(1000)], &bits);
    }

    fn check_len<T: Real>(values: &[T], bits: &impl Fn(&T) -> u64) {
        for order in SortOrder::ALL {
            let mut sorted = values.to_vec();
            assert!(sort(&mut sorted, order));
            let mut want = values.to_vec();
            want.sort_unstable_by(order.comparator());
            assert!(sorted.iter().map(bits).eq(want.iter().map(bits)));
        }
    }

    #[test]
    fn it_matches_the_comparison_sort_bit_for_bit() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let random: Vec<u64> = (0..2 * WIDE_ELEMENTS)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            })
            .collect();
        // Every kind of value, NaNs of both signs included, then a narrow range
        // whose keys share their high digits.
        let singles: Vec<f32> = random.iter().map(|&x| f32::from_bits(x as u32)).collect();
        check(&singles, |x| u64::from(x.to_bits()));
        let narrow: Vec<f32> = random
            .iter()
            .map(|&x| 1.0 + (x % 97) as f32 / 1e4)
            .collect();
        check(&narrow, |x| u64::from(x.to_bits()));
        let mut zeros = vec![0.0f32; 600];
        zeros.iter_mut().step_by(3).for_each(|x| *x = -0.0);
        check(&zeros, |x| u64::from(x.to_bits()));
        let doubles: Vec<f64> = random.iter().map(|&x| f64::from_bits(x)).collect();
        check(&doubles, |x| x.to_bits());
        let halves: Vec<f16> = random.iter().map(|&x| f16::from_bits(x as u16)).collect();
        check(&halves, |x| u64::from(x.to_bits()));
        let brains: Vec<bf16> = random.iter().map(|&x| bf16::from_bits(x as u16)).collect();
        check(&brains, |x| u64::from(x.to_bits()));
    }

    #[test]
    fn short_and_other_slices_are_left_alone() {
        assert!(!sort(&mut [2.0f32, 1.0], SortOrder::Ascending));
        assert!(!sort(&mut vec![1i32; 1000], SortOrder::Ascending));
    }
}
