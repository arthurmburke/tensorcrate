//! The tensor algebra, named per backend.
//!
//! [`Vector`] and [`Matrix`] implement their products and elementwise
//! operations as inherent methods, once for each backend, and nothing ties those
//! two sets together — `Matrix<f32, Host>::matmul` and
//! `Matrix<f32, Metal>::matmul` are unrelated functions that happen to share a
//! name. [`Kernels`] is that missing link: one trait naming every operation both
//! backends provide, so code written against it compiles for either.
//!
//! Automatic differentiation is the reason it exists. The forward-mode layer in
//! [`dual`](super::dual) is written once against `Kernels` and instantiates on
//! both backends, which also means the `Host` instantiation is an exact
//! correctness oracle for the `Metal` one — same code, different memory.
//!
//! The trait is sealed, since [`Backend`] is.

use std::cmp::Ordering;

use super::fused::{self, Fresh, Place, Program, Sink, Source, Space};
use super::{Backend, Host, Matrix, TensorView, Vector};
use crate::numbers::Real;
use crate::statistics::{Distribution, Moments};

/// The kernels whose bodies read the same on every backend: record the work,
/// then call the inherent method of the same name on that backend's tensors.
macro_rules! forwarded_kernels {
    () => {
        fn vector_broadcast(
            a: &Vector<T, Self>,
            scalar: T,
            op: BinaryOp,
            scalar_left: bool,
        ) -> Vector<T, Self> {
            counters::elementwise_of::<T>(a.len(), 1);
            if scalar_left {
                a.broadcast_left(scalar, op)
            } else {
                a.broadcast_right(scalar, op)
            }
        }

        fn vector_compare(
            a: &Vector<T, Self>,
            b: &Vector<T, Self>,
            op: Compare,
        ) -> Vector<T, Self> {
            counters::elementwise_of::<T>(a.len(), 2);
            a.compare(b, op)
        }

        fn vector_compare_scalar(
            a: &Vector<T, Self>,
            scalar: T,
            op: Compare,
            scalar_left: bool,
        ) -> Vector<T, Self> {
            counters::elementwise_of::<T>(a.len(), 1);
            a.compare_scalar(scalar, op, scalar_left)
        }

        fn vector_clamp(a: &Vector<T, Self>, low: T, high: T) -> Vector<T, Self> {
            counters::elementwise_of::<T>(a.len(), 1);
            a.clamp(low, high)
        }

        fn vector_reduce(a: &Vector<T, Self>, op: Reduce) -> T {
            counters::kernel(a.len() * size_of::<T>(), 0);
            a.reduce(op)
        }

        fn vector_prefix_sum(a: &Vector<T, Self>) -> Vector<T, Self> {
            counters::elementwise_of::<T>(a.len(), 1);
            a.prefix_sum()
        }

        fn vector_sort(a: &Vector<T, Self>, order: SortOrder) -> Vector<T, Self> {
            counters::elementwise_of::<T>(a.len(), 1);
            a.sorted(order)
        }

        fn vector_power(a: &Vector<T, Self>, b: &Vector<T, Self>) -> Vector<T, Self> {
            counters::elementwise_of::<T>(a.len(), 2);
            a.pow_elementwise(b)
        }

        fn dot(a: &Vector<T, Self>, b: &Vector<T, Self>) -> T {
            counters::kernel(2 * a.len() * size_of::<T>(), 0);
            a.dot(b)
        }

        fn vecmat(v: &Vector<T, Self>, m: &Matrix<T, Self>) -> Vector<T, Self> {
            counters::kernel(
                (v.len() + m.rows() * m.cols() + m.cols()) * size_of::<T>(),
                1,
            );
            v.vecmat(m)
        }

        fn matvec(m: &Matrix<T, Self>, v: &Vector<T, Self>) -> Vector<T, Self> {
            counters::kernel(
                (v.len() + m.rows() * m.cols() + m.rows()) * size_of::<T>(),
                1,
            );
            m.matvec(v)
        }

        fn matvec_add(
            m: &Matrix<T, Self>,
            v: &Vector<T, Self>,
            addend: Vector<T, Self>,
        ) -> Vector<T, Self> {
            counters::kernel(
                (v.len() + m.rows() * m.cols() + 2 * m.rows()) * size_of::<T>(),
                0,
            );
            m.matvec_add(v, addend)
        }

        fn matrix_broadcast(
            a: &Matrix<T, Self>,
            scalar: T,
            op: BinaryOp,
            scalar_left: bool,
        ) -> Matrix<T, Self> {
            counters::elementwise_of::<T>(a.rows() * a.cols(), 1);
            if scalar_left {
                a.broadcast_left(scalar, op)
            } else {
                a.broadcast_right(scalar, op)
            }
        }

        fn matrix_compare(
            a: &Matrix<T, Self>,
            b: &Matrix<T, Self>,
            op: Compare,
        ) -> Matrix<T, Self> {
            counters::elementwise_of::<T>(a.rows() * a.cols(), 2);
            a.compare(b, op)
        }

        fn matrix_compare_scalar(
            a: &Matrix<T, Self>,
            scalar: T,
            op: Compare,
            scalar_left: bool,
        ) -> Matrix<T, Self> {
            counters::elementwise_of::<T>(a.rows() * a.cols(), 1);
            a.compare_scalar(scalar, op, scalar_left)
        }

        fn matrix_clamp(a: &Matrix<T, Self>, low: T, high: T) -> Matrix<T, Self> {
            counters::elementwise_of::<T>(a.rows() * a.cols(), 1);
            a.clamp(low, high)
        }

        fn matrix_power(a: &Matrix<T, Self>, b: &Matrix<T, Self>) -> Matrix<T, Self> {
            counters::elementwise_of::<T>(a.rows() * a.cols(), 2);
            a.pow_elementwise(b)
        }

        fn matmul(a: &Matrix<T, Self>, b: &Matrix<T, Self>) -> Matrix<T, Self> {
            counters::kernel(
                (a.rows() * a.cols() + b.rows() * b.cols() + a.rows() * b.cols()) * size_of::<T>(),
                1,
            );
            a.matmul(b)
        }

        fn matmul_add(
            a: &Matrix<T, Self>,
            b: &Matrix<T, Self>,
            addend: Matrix<T, Self>,
        ) -> Matrix<T, Self> {
            counters::kernel(
                (a.rows() * a.cols() + b.rows() * b.cols() + 2 * a.rows() * b.cols())
                    * size_of::<T>(),
                0,
            );
            a.matmul_add(b, addend)
        }

        fn transpose(m: &Matrix<T, Self>) -> Matrix<T, Self> {
            counters::elementwise_of::<T>(m.rows() * m.cols(), 1);
            m.transpose()
        }
    };
}

mod host;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
mod ops;

pub use ops::{
    Analytic, Axis, AxisReduction, BinaryOp, Compare, Family, Pairwise, Reduce, SortOrder,
    Statistic, Transposed,
};

/// The order-dependent vector operations, spelled as methods, on whatever
/// backend the vector is on.
///
/// [`Vector<f32, Host>`] and [`Vector<f32, Metal>`] both have `min`, `max`,
/// `clamp` and the rest as inherent methods already. Neither of those is
/// reachable when the backend is a *type parameter*, though — an inherent impl
/// has to name a concrete type, and `Vector<T, Host>` cannot be one impl with
/// `Vector<f32, B>` because the two overlap at `Vector<f32, Host>`. So generic
/// code goes through here:
///
/// ```
/// use tensorcrate::numbers::Real;
/// use tensorcrate::tensors::{Kernels, Ordered, Vector};
///
/// // Note the `Kernels` bound: `Backend` says where elements live, `Kernels`
/// // says what can be computed on them, in which element type.
/// fn relu_then_cap<T: Real, B: Kernels<T>>(v: &Vector<T, B>, cap: T) -> Vector<T, B> {
///     v.max_scalar(T::zero()).min_scalar(cap)
/// }
///
/// let v = Vector::new([-1.0f32, 0.5, 9.0]);
/// assert_eq!(relu_then_cap(&v, 2.0).data(), [0.0, 0.5, 2.0]);
///
/// let wide = Vector::new([-1.0f64, 0.5, 9.0]);
/// assert_eq!(relu_then_cap(&wide, 2.0).data(), [0.0, 0.5, 2.0]);
/// ```
///
/// On a concrete backend the inherent method wins method resolution and this
/// trait is never consulted; both run the same kernel and give the same answer,
/// so which one resolved is not observable. The element type is any [`Real`]
/// that the backend implements [`Kernels`] for: all of them on `Host`, and
/// `f32`, `f16` and `bf16` on `Metal`.
///
/// [`Vector<f32, Host>`]: Vector
/// [`Vector<f32, Metal>`]: Vector
pub trait Ordered: Sized {
    /// The element type the comparisons are made in.
    type Elem: Real;

    /// Elementwise minimum.
    ///
    /// # Panics
    ///
    /// If the two lengths differ.
    fn min(&self, other: &Self) -> Self;

    /// Elementwise maximum.
    ///
    /// # Panics
    ///
    /// If the two lengths differ.
    fn max(&self, other: &Self) -> Self;

    /// The lesser of each element and `scalar`.
    fn min_scalar(&self, scalar: Self::Elem) -> Self;

    /// The greater of each element and `scalar` — `max_scalar(0.0)` is a relu.
    fn max_scalar(&self, scalar: Self::Elem) -> Self;

    /// Confine every element to `[low, high]`, in one pass.
    ///
    /// # Panics
    ///
    /// If `low > high`.
    fn clamp(&self, low: Self::Elem, high: Self::Elem) -> Self;

    /// Elementwise comparison, including the [`Compare`] predicates.
    ///
    /// # Panics
    ///
    /// If the two lengths differ.
    fn compare(&self, other: &Self, op: Compare) -> Self;

    /// Elementwise comparison against a scalar; `scalar_left` puts the scalar on
    /// the left, which matters for every op but `Min` and `Max`.
    fn compare_scalar(&self, scalar: Self::Elem, op: Compare, scalar_left: bool) -> Self;

    /// Fold the whole vector to one value; an empty vector gives
    /// [`op.identity()`](Reduce::identity).
    fn reduce(&self, op: Reduce) -> Self::Elem;

    /// The sum of every element.
    fn sum(&self) -> Self::Elem {
        self.reduce(Reduce::Sum)
    }

    /// The smallest element, or `None` when there are none.
    fn minimum(&self) -> Option<Self::Elem>;

    /// The largest element, or `None` when there are none.
    fn maximum(&self) -> Option<Self::Elem>;

    /// Inclusive prefix sum: `out[i] = Σ_{j ≤ i} self[j]`.
    fn prefix_sum(&self) -> Self;

    /// The elements in [`SortOrder`]'s total order.
    fn sorted(&self, order: SortOrder) -> Self;

    /// The elements under an arbitrary comparator.
    ///
    /// A closure cannot cross to the GPU, so on a device-resident vector this
    /// one sorts on the CPU and stores the result back; [`sorted`](Self::sorted)
    /// is the version that stays put.
    fn sorted_by(&self, compare: impl FnMut(&Self::Elem, &Self::Elem) -> Ordering) -> Self;
}

impl<T: Real, B: Kernels<T>> Ordered for Vector<T, B> {
    type Elem = T;

    #[track_caller]
    fn min(&self, other: &Self) -> Self {
        B::vector_compare(self, other, Compare::Min)
    }

    #[track_caller]
    fn max(&self, other: &Self) -> Self {
        B::vector_compare(self, other, Compare::Max)
    }

    fn min_scalar(&self, scalar: T) -> Self {
        B::vector_compare_scalar(self, scalar, Compare::Min, false)
    }

    fn max_scalar(&self, scalar: T) -> Self {
        B::vector_compare_scalar(self, scalar, Compare::Max, false)
    }

    #[track_caller]
    fn clamp(&self, low: T, high: T) -> Self {
        B::vector_clamp(self, low, high)
    }

    #[track_caller]
    fn compare(&self, other: &Self, op: Compare) -> Self {
        B::vector_compare(self, other, op)
    }

    fn compare_scalar(&self, scalar: T, op: Compare, scalar_left: bool) -> Self {
        B::vector_compare_scalar(self, scalar, op, scalar_left)
    }

    fn reduce(&self, op: Reduce) -> T {
        B::vector_reduce(self, op)
    }

    fn minimum(&self) -> Option<T> {
        (!self.is_empty()).then(|| self.reduce(Reduce::Min))
    }

    fn maximum(&self) -> Option<T> {
        (!self.is_empty()).then(|| self.reduce(Reduce::Max))
    }

    fn prefix_sum(&self) -> Self {
        B::vector_prefix_sum(self)
    }

    fn sorted(&self, order: SortOrder) -> Self {
        B::vector_sort(self, order)
    }

    fn sorted_by(&self, compare: impl FnMut(&T, &T) -> Ordering) -> Self {
        let mut values = self.as_slice().to_vec();
        values.sort_by(compare);
        Vector::<T, Host>::new(values).to_backend()
    }
}

/// The tensor operations a [`Backend`] provides, over elements of type `T`.
///
/// `T` defaults to `f32`, so a bare `B: Kernels` bound means the `f32` algebra.
/// [`Host`] implements `Kernels<T>` for every [`Real`] element type, and
/// `Metal` for `f32`, `f16` and `bf16`, each with its own compiled kernels —
/// which is what lets the differentiation, optimization and statistics layers
/// run in `f64` or the compact floats by writing `B: Kernels<T>`.
///
/// Whatever `T` is, an elementwise operation rounds to `T`, and for `f16` and
/// `bf16` every accumulation — [`vector_reduce`](Self::vector_reduce),
/// [`dot`](Self::dot), the matrix products, the prefix sum, the moments and the
/// correlations — runs in `f32` and rounds once.
///
/// Every method reads the shapes it needs from its operands, so the trait names
/// the operations without naming any dimension. The shape *rules* still hold —
/// a mismatch panics, exactly as it does on the inherent methods these forward
/// to — they are simply checked when the call happens.
///
/// This is the operation-enum-shaped surface: `B::vector_compare(&a, &b,
/// Compare::Max)`. [`Ordered`] is the same operations spelled as methods —
/// `a.max(&b)` — for the cases where that reads better.
pub trait Kernels<T: Real = f32>: Backend {
    // ---- vectors ----

    fn vector_elementwise(
        a: &Vector<T, Self>,
        b: &Vector<T, Self>,
        op: BinaryOp,
    ) -> Vector<T, Self>;

    fn vector_broadcast(
        a: &Vector<T, Self>,
        scalar: T,
        op: BinaryOp,
        scalar_left: bool,
    ) -> Vector<T, Self>;

    /// Elementwise comparison of two vectors.
    fn vector_compare(a: &Vector<T, Self>, b: &Vector<T, Self>, op: Compare) -> Vector<T, Self>;

    /// Elementwise comparison against a scalar.
    fn vector_compare_scalar(
        a: &Vector<T, Self>,
        scalar: T,
        op: Compare,
        scalar_left: bool,
    ) -> Vector<T, Self>;

    /// Confine every element to `[low, high]`.
    ///
    /// The pair of comparisons fused into one pass: two `compare_scalar` calls
    /// would read and write the whole tensor twice, and on the GPU would be two
    /// dispatches.
    ///
    /// Panics unless `low ≤ high`.
    fn vector_clamp(a: &Vector<T, Self>, low: T, high: T) -> Vector<T, Self>;

    /// Fold the whole vector to one value; an empty vector gives
    /// [`op.identity()`](Reduce::identity).
    fn vector_reduce(a: &Vector<T, Self>, op: Reduce) -> T;

    /// Inclusive prefix sum: `out[i] = Σ_{j ≤ i} a[j]`.
    fn vector_prefix_sum(a: &Vector<T, Self>) -> Vector<T, Self>;

    /// The elements in [`SortOrder`]'s total order.
    fn vector_sort(a: &Vector<T, Self>, order: SortOrder) -> Vector<T, Self>;

    /// `f(a)`, elementwise.
    fn vector_unary(a: &Vector<T, Self>, f: Analytic) -> Vector<T, Self>;

    /// Elementwise `a^b`.
    ///
    /// A power is not a [`BinaryOp`]: that enum's variants are the operators
    /// defined for every [`Coefficient`](crate::numbers::Coefficient), and
    /// raising an integer to an integer leaves the integers. So it travels as
    /// its own kernel rather than a fifth arithmetic code.
    fn vector_power(a: &Vector<T, Self>, b: &Vector<T, Self>) -> Vector<T, Self>;

    /// The same with one operand fixed: `scalar_left` selects `scalar^x` over
    /// `x^scalar`.
    fn vector_power_scalar(a: &Vector<T, Self>, scalar: T, scalar_left: bool) -> Vector<T, Self>;

    /// `(f(value), f'(value) ⊙ tangent)` — one forward-mode step.
    fn vector_unary_dual(
        value: &Vector<T, Self>,
        tangent: &Vector<T, Self>,
        f: Analytic,
    ) -> (Vector<T, Self>, Vector<T, Self>);

    fn dot(a: &Vector<T, Self>, b: &Vector<T, Self>) -> T;

    fn vecmat(v: &Vector<T, Self>, m: &Matrix<T, Self>) -> Vector<T, Self>;

    fn matvec(m: &Matrix<T, Self>, v: &Vector<T, Self>) -> Vector<T, Self>;

    /// `addend + m·v`, using `addend` as the accumulator when possible.
    fn matvec_add(
        m: &Matrix<T, Self>,
        v: &Vector<T, Self>,
        addend: Vector<T, Self>,
    ) -> Vector<T, Self>;

    // ---- matrices ----

    fn matrix_elementwise(
        a: &Matrix<T, Self>,
        b: &Matrix<T, Self>,
        op: BinaryOp,
    ) -> Matrix<T, Self>;

    fn matrix_broadcast(
        a: &Matrix<T, Self>,
        scalar: T,
        op: BinaryOp,
        scalar_left: bool,
    ) -> Matrix<T, Self>;

    /// Elementwise comparison of two matrices.
    fn matrix_compare(a: &Matrix<T, Self>, b: &Matrix<T, Self>, op: Compare) -> Matrix<T, Self>;

    /// Elementwise comparison against a scalar.
    fn matrix_compare_scalar(
        a: &Matrix<T, Self>,
        scalar: T,
        op: Compare,
        scalar_left: bool,
    ) -> Matrix<T, Self>;

    /// Confine every element to `[low, high]`; see
    /// [`vector_clamp`](Kernels::vector_clamp).
    fn matrix_clamp(a: &Matrix<T, Self>, low: T, high: T) -> Matrix<T, Self>;

    /// `f(a)`, elementwise.
    fn matrix_unary(a: &Matrix<T, Self>, f: Analytic) -> Matrix<T, Self>;

    /// Elementwise `a^b` over matrices; see [`vector_power`](Self::vector_power).
    fn matrix_power(a: &Matrix<T, Self>, b: &Matrix<T, Self>) -> Matrix<T, Self>;

    /// The same with one operand fixed.
    fn matrix_power_scalar(a: &Matrix<T, Self>, scalar: T, scalar_left: bool) -> Matrix<T, Self>;

    /// `(f(value), f'(value) ⊙ tangent)` — one forward-mode step.
    fn matrix_unary_dual(
        value: &Matrix<T, Self>,
        tangent: &Matrix<T, Self>,
        f: Analytic,
    ) -> (Matrix<T, Self>, Matrix<T, Self>);

    fn matmul(a: &Matrix<T, Self>, b: &Matrix<T, Self>) -> Matrix<T, Self>;

    /// `addend + a·b`.
    ///
    /// Backends that can accumulate inside the product kernel do so, which is
    /// what makes a dual matmul two dispatches instead of three. `addend` is
    /// consumed because it may become the accumulator.
    fn matmul_add(
        a: &Matrix<T, Self>,
        b: &Matrix<T, Self>,
        addend: Matrix<T, Self>,
    ) -> Matrix<T, Self>;

    /// `addend + aᵀ·b` or `addend + a·bᵀ`, as `transposed` says — the two
    /// products a matrix product's backward pass needs.
    ///
    /// By default the operand is transposed into a tensor of its own first. A
    /// backend whose product can read an operand transposed where it lies
    /// overrides this, saving that copy.
    fn matmul_transposed_add(
        a: &Matrix<T, Self>,
        b: &Matrix<T, Self>,
        transposed: Transposed,
        addend: Matrix<T, Self>,
    ) -> Matrix<T, Self> {
        match transposed {
            Transposed::Left => Self::matmul_add(&Self::transpose(a), b, addend),
            Transposed::Right => Self::matmul_add(a, &Self::transpose(b), addend),
        }
    }

    fn transpose(m: &Matrix<T, Self>) -> Matrix<T, Self>;

    /// Valid cross-correlation: output `(i, j)` is the window-shaped patch of
    /// `input` at `(i, j)` dotted with `window`, so the result is
    /// `(R−KR+1) × (C−KC+1)`.
    ///
    /// `flip` reverses the window, which is the difference between correlation
    /// (the machine-learning convention) and convolution (the signal-processing
    /// one) — and is also what the input-side gradient of either needs.
    ///
    /// Panics unless the window fits inside the input.
    fn correlate(input: &Matrix<T, Self>, window: &Matrix<T, Self>, flip: bool) -> Matrix<T, Self>;

    /// `∂L/∂window` for a valid correlation: the input windowed by the output
    /// adjoint, which comes out exactly the window's shape —
    /// `(R − (R−KR+1) + 1) × (C − (C−KC+1) + 1)`.
    ///
    /// With the extents now ordinary numbers this is just `correlate` with the
    /// adjoint as the window. It stays a named operation because the backends
    /// reach it by different routes, and because the pairing of `input` with
    /// `adjoint` is what fixes the result shape.
    fn correlate_window_gradient(
        input: &Matrix<T, Self>,
        adjoint: &Matrix<T, Self>,
    ) -> Matrix<T, Self>;

    /// `∂L/∂input` for a valid correlation: the full correlation of the adjoint
    /// with the window, which is the padded one, giving back the input's shape
    /// `(A+KR−1) × (B+KC−1)`. `forward_flip` says which convention the forward
    /// pass used; the gradient applies the window the other way round.
    fn correlate_input_gradient(
        adjoint: &Matrix<T, Self>,
        window: &Matrix<T, Self>,
        forward_flip: bool,
    ) -> Matrix<T, Self>;

    /// Surround a matrix with `pad_rows` and `pad_cols` zeros on every side,
    /// giving `(R + 2·PR) × (C + 2·PC)`.
    fn pad(input: &Matrix<T, Self>, pad_rows: usize, pad_cols: usize) -> Matrix<T, Self>;

    /// Reverse both axes.
    fn flip(input: &Matrix<T, Self>) -> Matrix<T, Self>;

    /// The mean and `Σ(xᵢ − mean)²` of a vector, as `(mean, deviations)`.
    ///
    /// Both passes in one call, because on a GPU the mean has to come back to
    /// the CPU before the second pass can be encoded — returning it alongside
    /// the deviations means the caller never has to ask twice.
    fn vector_moments(a: &Vector<T, Self>) -> (T, T);

    /// The same over every element of a matrix, ignoring its shape.
    fn matrix_moments(a: &Matrix<T, Self>) -> (T, T);

    /// The same along one axis: one mean and one deviation sum per row or per
    /// column, as `(means, deviations)`.
    fn matrix_axis_moments(a: &Matrix<T, Self>, axis: Axis) -> (Vector<T, Self>, Vector<T, Self>);

    /// A distribution function applied elementwise, with one parameter pair for
    /// the whole vector.
    fn vector_distribution(
        a: &Vector<T, Self>,
        family: Family,
        statistic: Statistic,
        parameters: (T, T),
    ) -> Vector<T, Self>;

    /// The same over a matrix.
    fn matrix_distribution(
        a: &Matrix<T, Self>,
        family: Family,
        statistic: Statistic,
        parameters: (T, T),
    ) -> Matrix<T, Self>;

    /// The same, with one parameter pair per row or per column: `first` and
    /// `second` hold one parameter each per slice along `axis`.
    fn matrix_axis_distribution(
        a: &Matrix<T, Self>,
        axis: Axis,
        family: Family,
        statistic: Statistic,
        first: &Vector<T, Self>,
        second: &Vector<T, Self>,
    ) -> Matrix<T, Self>;

    /// Run a fused elementwise program as one kernel over `space`, the
    /// program's space as the kernels walk it. Reach this through
    /// [`Program::run`](super::fused::Program::run), which checks the operands
    /// against the program first.
    #[doc(hidden)]
    fn fused(
        program: &Program<T>,
        space: &Space,
        inputs: &[Source<'_, Self>],
        updated: &mut [Sink<'_, Self>],
    ) -> Vec<Fresh<Self>>;

    /// The mean and the sum of squared deviations of each row of the
    /// `rows × cols` matrix `place` reads of a program's input, as
    /// [`matrix_axis_moments`](Self::matrix_axis_moments) along [`Axis::Rows`]
    /// gives them for the input converted to `T`. By default the input is
    /// copied into a matrix first.
    #[doc(hidden)]
    fn row_moments(
        input: &Source<'_, Self>,
        place: Place,
        shape: (usize, usize),
    ) -> (Vector<T, Self>, Vector<T, Self>) {
        Self::matrix_axis_moments(&fused::input_matrix(input, place, shape), Axis::Rows)
    }

    /// Run a fused program that computes row statistics of its inputs (see
    /// [`Builder::row_statistic`](super::fused::Builder::row_statistic)):
    /// `inputs` are the given ones. By default the statistics are computed
    /// first and passed to [`fused`](Self::fused) as inputs.
    #[doc(hidden)]
    fn fused_with_statistics(
        program: &Program<T>,
        space: &Space,
        inputs: &[Source<'_, Self>],
        updated: &mut [Sink<'_, Self>],
    ) -> Vec<Fresh<Self>> {
        let statistics = fused::row_statistics(program, space, inputs);
        let mut all: Vec<Source<'_, Self>> = inputs.iter().map(Source::reborrow).collect();
        all.extend(statistics.iter().map(fused::source_of));
        Self::fused(program, space, &all, updated)
    }

    /// Run a fused program with one output of type `T` and sum that output
    /// along `axis`. Reach this through
    /// [`Program::run_sum`](super::fused::Program::run_sum), which checks the
    /// operands first. By default the program runs and its output is summed.
    #[doc(hidden)]
    fn fused_sum(
        program: &Program<T>,
        space: &Space,
        inputs: &[Source<'_, Self>],
        axis: Axis,
    ) -> Vector<T, Self>
    where
        T: fused::Element,
    {
        let data = Self::fused(program, space, inputs, &mut []).remove(0);
        let (rows, cols) = space.shape;
        fused::axis_sum(
            fused::Output::new(&[rows, cols], data).into_matrix::<T>(),
            axis,
        )
    }

    /// Run a fused elementwise program as the epilogue of `a·b`: the product
    /// is the program's input 0 and `inputs` fill slots 1 on. Reach this
    /// through [`Program::run_matmul`](super::fused::Program::run_matmul),
    /// which checks the operands first.
    #[doc(hidden)]
    fn matmul_epilogue(
        program: &Program<T>,
        space: &Space,
        a: &Matrix<T, Self>,
        b: &Matrix<T, Self>,
        inputs: &[Source<'_, Self>],
    ) -> Vec<Fresh<Self>>
    where
        T: fused::Element;

    /// `op(a, b)` for every element of the two views' common shape, into a
    /// new row-major vector. Each operand is read in place through its
    /// strides, so a zero stride — an axis a broadcast repeats — reads one
    /// element again rather than a copy of it. Reach this through the tensor
    /// operations, which broadcast the shapes first.
    ///
    /// # Panics
    ///
    /// If the shapes differ.
    #[doc(hidden)]
    fn strided_binary(
        a: TensorView<'_, T, Self>,
        b: TensorView<'_, T, Self>,
        op: Pairwise,
    ) -> Vector<T, Self>;

    /// `input` folded over `axes` — distinct and ascending — by `op`: one
    /// result per index of the remaining axes, in row-major order. Each slice
    /// folds in the accumulator type (`f32` for `f32`, `f16` and `bf16`) and
    /// rounds to `T` once. Every slice holds at least one element. Reach this
    /// through the tensor reductions, such as
    /// [`Tensor::sum_axes`](super::Tensor::sum_axes).
    #[doc(hidden)]
    fn reduce_axes(
        input: TensorView<'_, T, Self>,
        axes: &[usize],
        op: AxisReduction,
    ) -> Vector<T, Self>;

    /// The position along `axis` of each slice's largest element (`op` is
    /// [`Reduce::Max`]) or smallest ([`Reduce::Min`]), one per index of the
    /// other axes in row-major order. A tie goes to the first position, NaNs
    /// are passed over, and a slice of only NaNs answers `0`. The axis is not
    /// empty and its extent fits a `u32`.
    #[doc(hidden)]
    fn arg_reduce(input: TensorView<'_, T, Self>, axis: usize, op: Reduce) -> Vector<u32, Self>;
}

/// The pair the kernel interface passes moments around as, out of the named
/// summary the tensor API returns.
pub(crate) fn moments_pair<T: Real>(moments: &Moments<T>) -> (T, T) {
    (moments.mean, moments.sum_squared_deviations)
}

/// Rebuild one distribution per row or column from the two parameter vectors
/// the axis kernels carry them in.
pub(crate) fn axis_distributions<T: Real, B: Backend>(
    family: Family,
    first: &Vector<T, B>,
    second: &Vector<T, B>,
) -> Vec<Distribution<T>> {
    first
        .as_slice()
        .iter()
        .zip(second.as_slice())
        .map(|(&first, &second)| Distribution::from_parameters(family, (first, second)))
        .collect()
}

/// The output shape of a valid correlation, which is also where the "does the
/// window fit" check lives, since both shapes are runtime values.
#[track_caller]
pub(crate) fn correlation_shape(input: (usize, usize), window: (usize, usize)) -> (usize, usize) {
    assert!(
        window.0 <= input.0 && window.1 <= input.1,
        "correlate: a {}×{} window does not fit in a {}×{} input",
        window.0,
        window.1,
        input.0,
        input.1
    );
    (input.0 - window.0 + 1, input.1 - window.1 + 1)
}
