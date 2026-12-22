//! Differentiation rules that do not depend on a tensor's shape.
//!
//! [`Kernels`] names each elementwise operation once for vectors and once for
//! matrices. [`Elementwise`] gives them a single name, so that forward mode in
//! [`dual`](super::dual) and reverse mode in [`tape`](super::tape) can share one
//! statement of each rule.

use num_traits::One;

use super::{Analytic, BinaryOp, Compare, Kernels, Matrix, Reduce, Tensor, Vector};
use crate::numbers::Real;

/// The elementwise kernels of one tensor type.
///
/// Two operands have the same shape, except that [`Tensor`]s broadcast.
pub(super) trait Elementwise: Sized {
    type Elem: Real;

    fn combine(&self, rhs: &Self, op: BinaryOp) -> Self;

    /// `self op scalar`, or `scalar op self` if `scalar_left`.
    fn combine_scalar(&self, scalar: Self::Elem, op: BinaryOp, scalar_left: bool) -> Self;

    fn compared(&self, rhs: &Self, op: Compare) -> Self;

    fn compared_scalar(&self, scalar: Self::Elem, op: Compare) -> Self;

    fn unary(&self, f: Analytic) -> Self;

    /// `f(self)` and `f'(self) ⊙ tangent`.
    fn unary_dual(&self, tangent: &Self, f: Analytic) -> (Self, Self);

    /// A copy on the same backend.
    fn copied(&self) -> Self;

    fn times(&self, scalar: Self::Elem) -> Self {
        self.combine_scalar(scalar, BinaryOp::Mul, false)
    }

    fn plus(&self, scalar: Self::Elem) -> Self {
        self.combine_scalar(scalar, BinaryOp::Add, false)
    }

    fn negated(&self) -> Self {
        self.times(-Self::Elem::one())
    }

    /// `1 − self`.
    fn complement(&self) -> Self {
        self.combine_scalar(Self::Elem::one(), BinaryOp::Sub, true)
    }
}

/// Forwards [`Elementwise`] to the kernels of one shape.
macro_rules! forward_to_kernels {
    ($Shape:ident: $elementwise:ident, $broadcast:ident, $compare:ident, $compare_scalar:ident,
     $unary:ident, $unary_dual:ident) => {
        impl<T: Real, B: Kernels<T>> Elementwise for $Shape<T, B> {
            type Elem = T;

            fn combine(&self, rhs: &Self, op: BinaryOp) -> Self {
                B::$elementwise(self, rhs, op)
            }

            fn combine_scalar(&self, scalar: T, op: BinaryOp, scalar_left: bool) -> Self {
                B::$broadcast(self, scalar, op, scalar_left)
            }

            fn compared(&self, rhs: &Self, op: Compare) -> Self {
                B::$compare(self, rhs, op)
            }

            fn compared_scalar(&self, scalar: T, op: Compare) -> Self {
                B::$compare_scalar(self, scalar, op, false)
            }

            fn unary(&self, f: Analytic) -> Self {
                B::$unary(self, f)
            }

            fn unary_dual(&self, tangent: &Self, f: Analytic) -> (Self, Self) {
                B::$unary_dual(self, tangent, f)
            }

            fn copied(&self) -> Self {
                self.to_backend::<B>()
            }
        }
    };
}

forward_to_kernels!(
    Vector: vector_elementwise, vector_broadcast, vector_compare, vector_compare_scalar,
    vector_unary, vector_unary_dual
);
forward_to_kernels!(
    Matrix: matrix_elementwise, matrix_broadcast, matrix_compare, matrix_compare_scalar,
    matrix_unary, matrix_unary_dual
);

impl<T: Real, B: Kernels<T>> Elementwise for Tensor<T, B> {
    type Elem = T;

    #[track_caller]
    fn combine(&self, rhs: &Self, op: BinaryOp) -> Self {
        self.elementwise(rhs, op)
    }

    fn combine_scalar(&self, scalar: T, op: BinaryOp, scalar_left: bool) -> Self {
        self.with_scalar(scalar, op, scalar_left)
    }

    #[track_caller]
    fn compared(&self, rhs: &Self, op: Compare) -> Self {
        self.compare(rhs, op)
    }

    fn compared_scalar(&self, scalar: T, op: Compare) -> Self {
        self.compare_scalar(scalar, op, false)
    }

    fn unary(&self, f: Analytic) -> Self {
        Tensor::unary(self, f)
    }

    fn unary_dual(&self, tangent: &Self, f: Analytic) -> (Self, Self) {
        let (value, tangent) = B::vector_unary_dual(self.as_vector(), tangent.as_vector(), f);
        (
            Tensor::from_vector(self.shape(), value),
            Tensor::from_vector(self.shape(), tangent),
        )
    }

    fn copied(&self) -> Self {
        self.contiguous()
    }
}

/// The comparison that picks the larger or the smaller operand.
pub(super) fn picking(largest: bool) -> Compare {
    if largest { Compare::Max } else { Compare::Min }
}

/// How much of each element of `max(a, b)`, or of `min(a, b)`, came from `a`
/// and from `b`: one and zero, or a half each where they tie.
pub(super) fn shares<V: Elementwise>(a: &V, b: &V, largest: bool) -> (V, V) {
    let share = a.compared(b, Compare::MaxShare);
    let complement = share.complement();
    if largest {
        (share, complement)
    } else {
        (complement, share)
    }
}

/// The share of `a` where the other operand is a constant.
pub(super) fn share_against<V: Elementwise>(a: &V, scalar: V::Elem, largest: bool) -> V {
    let share = a.compared_scalar(scalar, Compare::MaxShare);
    if largest { share } else { share.complement() }
}

/// The sum of a slice, read in place. On a resident tensor that is shared memory.
pub(super) fn sum_of<T: Real>(values: &[T]) -> T {
    crate::compact::reduce(values, Reduce::Sum)
        .unwrap_or_else(|| values.iter().fold(T::zero(), |total, &value| total + value))
}
