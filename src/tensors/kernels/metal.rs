//! The kernels of the `Metal` backend.

use super::{
    Analytic, Axis, AxisReduction, BinaryOp, Compare, Family, Fresh, Kernels, Matrix, Pairwise,
    Place, Program, Reduce, Sink, SortOrder, Source, Space, Statistic, TensorView, Transposed,
    Vector, correlation_shape, fused,
};
use crate::counters;
use crate::metal::MetalElement;
use crate::numbers::Real;
use crate::tensors::backend::Strided;
use crate::tensors::metal_backend::{matrix_elementwise, vector_elementwise};
use crate::tensors::{Metal, MetalStorage, require_metal};

/// Forwarding again, but to the resident operations: every one of these
/// leaves its result in GPU-shared memory, and runs the kernels compiled for
/// `T` — `T`, `f16` or `bf16`.
impl<T: MetalElement> Kernels<T> for Metal {
    forwarded_kernels!();

    fn vector_elementwise(
        a: &Vector<T, Self>,
        b: &Vector<T, Self>,
        op: BinaryOp,
    ) -> Vector<T, Self> {
        counters::elementwise_of::<T>(a.len(), 2);
        vector_elementwise(a, b, op)
    }

    fn vector_unary(a: &Vector<T, Self>, f: Analytic) -> Vector<T, Self> {
        counters::elementwise_of::<T>(a.len(), 1);
        a.analytic(f)
    }

    fn vector_power_scalar(a: &Vector<T, Self>, scalar: T, scalar_left: bool) -> Vector<T, Self> {
        counters::elementwise_of::<T>(a.len(), 1);
        a.power_scalar(scalar, scalar_left)
    }

    fn vector_unary_dual(
        value: &Vector<T, Self>,
        tangent: &Vector<T, Self>,
        f: Analytic,
    ) -> (Vector<T, Self>, Vector<T, Self>) {
        counters::kernel(4 * value.len() * size_of::<T>(), 2);
        let (v, t) = require_metal(
            "vector dual analytic operation",
            value.storage().unary_dual(tangent.storage(), f),
        );
        (
            Vector::from_storage(value.len(), v),
            Vector::from_storage(tangent.len(), t),
        )
    }

    fn matrix_elementwise(
        a: &Matrix<T, Self>,
        b: &Matrix<T, Self>,
        op: BinaryOp,
    ) -> Matrix<T, Self> {
        counters::elementwise_of::<T>(a.rows() * a.cols(), 2);
        matrix_elementwise(a, b, op)
    }

    fn matrix_unary(a: &Matrix<T, Self>, f: Analytic) -> Matrix<T, Self> {
        counters::elementwise_of::<T>(a.rows() * a.cols(), 1);
        a.analytic(f)
    }

    fn matrix_power_scalar(a: &Matrix<T, Self>, scalar: T, scalar_left: bool) -> Matrix<T, Self> {
        counters::elementwise_of::<T>(a.rows() * a.cols(), 1);
        a.power_scalar(scalar, scalar_left)
    }

    fn matrix_unary_dual(
        value: &Matrix<T, Self>,
        tangent: &Matrix<T, Self>,
        f: Analytic,
    ) -> (Matrix<T, Self>, Matrix<T, Self>) {
        counters::kernel(4 * value.rows() * value.cols() * size_of::<T>(), 2);
        let (rows, cols) = value.shape();
        let (v, t) = require_metal(
            "matrix dual analytic operation",
            value.storage().unary_dual(tangent.storage(), f),
        );
        (
            Matrix::from_storage(rows, cols, v),
            Matrix::from_storage(rows, cols, t),
        )
    }

    fn matmul_transposed_add(
        a: &Matrix<T, Self>,
        b: &Matrix<T, Self>,
        transposed: Transposed,
        mut addend: Matrix<T, Self>,
    ) -> Matrix<T, Self> {
        let ((a_rows, a_cols), (b_rows, b_cols)) = (a.shape(), b.shape());
        let (rows, inner, other_inner, cols) = match transposed {
            Transposed::Left => (a_cols, a_rows, b_rows, b_cols),
            Transposed::Right => (a_rows, a_cols, b_cols, b_rows),
        };
        assert_eq!(
            inner, other_inner,
            "matmul_transposed_add: inner dimensions {inner} and {other_inner} differ"
        );
        assert_eq!(
            addend.shape(),
            (rows, cols),
            "matmul_transposed_add: the addend is {:?}, not {rows}×{cols}",
            addend.shape()
        );
        if a.storage()
            .matmul_transposed_accumulate(
                b.storage(),
                addend.storage_mut(),
                transposed,
                (rows, inner, cols),
            )
            .is_some()
        {
            counters::kernel(
                (a.rows() * a.cols() + b.rows() * b.cols() + 2 * rows * cols) * size_of::<T>(),
                0,
            );
            return addend;
        }
        match transposed {
            Transposed::Left => Self::matmul_add(&Self::transpose(a), b, addend),
            Transposed::Right => Self::matmul_add(a, &Self::transpose(b), addend),
        }
    }

    fn correlate(input: &Matrix<T, Self>, window: &Matrix<T, Self>, flip: bool) -> Matrix<T, Self> {
        counters::kernel(
            (input.rows() * input.cols()
                + window.rows() * window.cols()
                + correlation_shape(input.shape(), window.shape()).0
                    * correlation_shape(input.shape(), window.shape()).1)
                * size_of::<T>(),
            1,
        );
        let (rows, cols) = input.shape();
        let (window_rows, window_cols) = window.shape();
        let (out_rows, out_cols) = correlation_shape(input.shape(), window.shape());
        let data = require_metal(
            "matrix correlation",
            input
                .storage()
                .correlate(window.storage(), rows, cols, window_rows, window_cols, flip),
        );
        Matrix::from_storage(out_rows, out_cols, data)
    }

    fn flip(input: &Matrix<T, Self>) -> Matrix<T, Self> {
        counters::elementwise_of::<T>(input.rows() * input.cols(), 1);
        let (rows, cols) = input.shape();
        let data = require_metal("matrix flip", input.storage().flip(rows, cols));
        Matrix::from_storage(rows, cols, data)
    }

    fn correlate_window_gradient(
        input: &Matrix<T, Self>,
        adjoint: &Matrix<T, Self>,
    ) -> Matrix<T, Self> {
        // Correlating the input with the adjoint as the window leaves
        // exactly the window's shape, and the storage layer takes the
        // extents as numbers.
        Self::correlate(input, adjoint, false)
    }

    fn correlate_input_gradient(
        adjoint: &Matrix<T, Self>,
        window: &Matrix<T, Self>,
        forward_flip: bool,
    ) -> Matrix<T, Self> {
        counters::kernel(
            (adjoint.rows() * adjoint.cols()
                + window.rows() * window.cols()
                + (adjoint.rows() + window.rows() - 1) * (adjoint.cols() + window.cols() - 1))
                * size_of::<T>(),
            1,
        );
        let (out_rows, out_cols) = adjoint.shape();
        let (window_rows, window_cols) = window.shape();
        let (rows, cols) = (out_rows + window_rows - 1, out_cols + window_cols - 1);

        let padded = adjoint
            .storage()
            .pad(out_rows, out_cols, window_rows - 1, window_cols - 1);
        let full = padded.and_then(|padded| {
            padded.correlate(
                window.storage(),
                rows + window_rows - 1,
                cols + window_cols - 1,
                window_rows,
                window_cols,
                !forward_flip,
            )
        });
        let data = require_metal("correlation input gradient", full);
        Matrix::from_storage(rows, cols, data)
    }

    fn pad(input: &Matrix<T, Self>, pad_rows: usize, pad_cols: usize) -> Matrix<T, Self> {
        counters::kernel(
            (input.rows() * input.cols()
                + (input.rows() + 2 * pad_rows) * (input.cols() + 2 * pad_cols))
                * size_of::<T>(),
            1,
        );
        let (rows, cols) = input.shape();
        let (padded_rows, padded_cols) = (rows + 2 * pad_rows, cols + 2 * pad_cols);
        let data = require_metal(
            "matrix padding",
            input.storage().pad(rows, cols, pad_rows, pad_cols),
        );
        Matrix::from_storage(padded_rows, padded_cols, data)
    }

    fn vector_moments(a: &Vector<T, Self>) -> (T, T) {
        counters::kernel(2 * a.len() * size_of::<T>(), 0);
        require_metal("vector moments", resident_moments(a.storage(), a.len()))
    }

    fn matrix_moments(a: &Matrix<T, Self>) -> (T, T) {
        counters::kernel(2 * a.rows() * a.cols() * size_of::<T>(), 0);
        require_metal(
            "matrix moments",
            resident_moments(a.storage(), a.rows() * a.cols()),
        )
    }

    fn matrix_axis_moments(a: &Matrix<T, Self>, axis: Axis) -> (Vector<T, Self>, Vector<T, Self>) {
        counters::kernel(
            (2 * a.rows() * a.cols() + 2 * axis.extent(a.shape())) * size_of::<T>(),
            2,
        );
        let (rows, cols) = a.shape();
        let extent = axis.extent((rows, cols));
        // An empty fold has no mean, and the shader has no thread to write
        // that NaN with; the host owns the convention.
        let resident = (rows != 0 && cols != 0)
            .then(|| a.storage().axis_moments(rows, cols, axis))
            .flatten();
        let (means, deviations) = require_metal("matrix axis moments", resident);
        (
            Vector::from_storage(extent, means),
            Vector::from_storage(extent, deviations),
        )
    }

    fn vector_distribution(
        a: &Vector<T, Self>,
        family: Family,
        statistic: Statistic,
        parameters: (T, T),
    ) -> Vector<T, Self> {
        counters::elementwise_of::<T>(a.len(), 1);
        let data = require_metal(
            "vector distribution",
            a.storage()
                .distribution(family, statistic, widen_pair(parameters)),
        );
        Vector::from_storage(a.len(), data)
    }

    fn matrix_distribution(
        a: &Matrix<T, Self>,
        family: Family,
        statistic: Statistic,
        parameters: (T, T),
    ) -> Matrix<T, Self> {
        counters::elementwise_of::<T>(a.rows() * a.cols(), 1);
        let (rows, cols) = a.shape();
        let data = require_metal(
            "matrix distribution",
            a.storage()
                .distribution(family, statistic, widen_pair(parameters)),
        );
        Matrix::from_storage(rows, cols, data)
    }

    fn matrix_axis_distribution(
        a: &Matrix<T, Self>,
        axis: Axis,
        family: Family,
        statistic: Statistic,
        first: &Vector<T, Self>,
        second: &Vector<T, Self>,
    ) -> Matrix<T, Self> {
        counters::kernel(
            (2 * a.rows() * a.cols() + 2 * axis.extent(a.shape())) * size_of::<T>(),
            1,
        );
        let (rows, cols) = a.shape();
        let resident = a.storage().axis_distribution(
            first.storage(),
            second.storage(),
            (rows, cols),
            axis,
            family,
            statistic,
        );
        let data = require_metal("matrix axis distribution", resident);
        Matrix::from_storage(rows, cols, data)
    }

    fn fused(
        program: &Program<T>,
        space: &Space,
        inputs: &[Source<'_, Self>],
        updated: &mut [Sink<'_, Self>],
    ) -> Vec<Fresh<Self>> {
        fused::metal(program, space, inputs, updated)
    }

    fn matmul_epilogue(
        program: &Program<T>,
        space: &Space,
        a: &Matrix<T, Self>,
        b: &Matrix<T, Self>,
        inputs: &[Source<'_, Self>],
    ) -> Vec<Fresh<Self>>
    where
        T: fused::Element,
    {
        fused::metal_matmul(program, space, a, b, inputs)
    }

    fn fused_sum(
        program: &Program<T>,
        space: &Space,
        inputs: &[Source<'_, Self>],
        axis: Axis,
    ) -> Vector<T, Self>
    where
        T: fused::Element,
    {
        fused::metal_sum(program, space, inputs, axis)
    }

    fn row_moments(
        input: &Source<'_, Self>,
        place: Place,
        shape: (usize, usize),
    ) -> (Vector<T, Self>, Vector<T, Self>) {
        fused::metal_row_moments(input, place, shape)
    }

    fn fused_with_statistics(
        program: &Program<T>,
        space: &Space,
        inputs: &[Source<'_, Self>],
        updated: &mut [Sink<'_, Self>],
    ) -> Vec<Fresh<Self>> {
        fused::metal_with_statistics(program, space, inputs, updated)
    }

    // The three strided operations run one GPU dispatch each, reading the
    // views in place. Unsupported operations fail instead of using Host.
    fn strided_binary(
        a: TensorView<'_, T, Self>,
        b: TensorView<'_, T, Self>,
        op: Pairwise,
    ) -> Vector<T, Self> {
        assert_eq!(
            a.shape(),
            b.shape(),
            "strided binary: the operands' shapes differ"
        );
        counters::elementwise_of::<T>(a.len(), 2);
        let resident = a.data().storage().strided_binary(
            Strided {
                offset: a.offset(),
                strides: a.strides(),
            },
            b.data().storage(),
            Strided {
                offset: b.offset(),
                strides: b.strides(),
            },
            a.shape(),
            op,
        );
        let data = require_metal("strided binary operation", resident);
        Vector::from_storage(a.len(), data)
    }

    fn reduce_axes(
        input: TensorView<'_, T, Self>,
        axes: &[usize],
        op: AxisReduction,
    ) -> Vector<T, Self> {
        let split = input.split_for(axes);
        counters::kernel((input.len() + split.results()) * size_of::<T>(), 1);
        let data = require_metal(
            "strided axis reduction",
            input.data().storage().reduce_axes(&split, op),
        );
        Vector::from_storage(split.results(), data)
    }

    fn arg_reduce(input: TensorView<'_, T, Self>, axis: usize, op: Reduce) -> Vector<u32, Self> {
        let split = input.split_for(&[axis]);
        counters::kernel(
            input.len() * size_of::<T>() + split.results() * size_of::<u32>(),
            1,
        );
        let data = require_metal(
            "strided argument reduction",
            input.data().storage().arg_reduce(&split, op),
        );
        Vector::from_storage(split.results(), data)
    }
}

/// Both moment passes over one resident allocation.
///
/// The deviation pass takes the mean from the first pass's total on the
/// device, so the CPU waits once for both. `None` means Metal could not
/// execute it.
///
/// Both passes accumulate in `f32`, and the deviations are measured from
/// the unrounded `f32` mean; the pair rounds to `T` once, at the end.
fn resident_moments<T: MetalElement>(storage: &MetalStorage<T>, len: usize) -> Option<(T, T)> {
    if len == 0 {
        return None;
    }
    let (mean, deviations) = storage.moments()?;
    Some((
        T::from_f64(f64::from(mean)),
        T::from_f64(f64::from(deviations)),
    ))
}

/// A distribution's parameters as the shader takes them. They are values
/// of `T`, which `f32` holds exactly.
fn widen_pair<T: Real>((first, second): (T, T)) -> (f32, f32) {
    (first.into_f64() as f32, second.into_f64() as f32)
}
