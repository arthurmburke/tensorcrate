//! The kernels of the `Host` backend.

use super::{
    Analytic, Axis, AxisReduction, BinaryOp, Compare, Family, Kernels, Pairwise, Reduce, SortOrder,
    Statistic, Transposed, axis_distributions, correlation_shape, moments_pair,
};
use crate::counters;
use crate::numbers::Real;
use crate::statistics::Distribution;
use crate::tensors::fused::{Fresh, Place, Program, Sink, Source, Space};
#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
use crate::tensors::simd_dispatch;
use crate::tensors::{Host, Matrix, TensorView, Vector, fused, strided};

/// Every operation here already exists as an inherent method or an operator on
/// the host-backed tensors; this is pure forwarding.
impl<T: Real> Kernels<T> for Host {
    forwarded_kernels!();

    fn vector_elementwise(
        a: &Vector<T, Self>,
        b: &Vector<T, Self>,
        op: BinaryOp,
    ) -> Vector<T, Self> {
        counters::elementwise_of::<T>(a.len(), 2);
        match op {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            BinaryOp::Div => a / b,
            BinaryOp::Rem => a % b,
        }
    }

    fn vector_unary(a: &Vector<T, Self>, f: Analytic) -> Vector<T, Self> {
        counters::elementwise_of::<T>(a.len(), 1);
        Vector::new(unary_values(a.data(), f))
    }

    fn vector_power_scalar(a: &Vector<T, Self>, scalar: T, scalar_left: bool) -> Vector<T, Self> {
        counters::elementwise_of::<T>(a.len(), 1);
        if scalar_left {
            a.map(|&x| scalar.powf(x))
        } else {
            a.pow(scalar)
        }
    }

    fn vector_unary_dual(
        value: &Vector<T, Self>,
        tangent: &Vector<T, Self>,
        f: Analytic,
    ) -> (Vector<T, Self>, Vector<T, Self>) {
        counters::kernel(4 * value.len() * size_of::<T>(), 2);
        assert_eq!(
            value.len(),
            tangent.len(),
            "unary_dual: value and tangent lengths differ"
        );
        let (values, derivatives) = unary_dual_values(value.data(), tangent.data(), f);
        (Vector::new(values), Vector::new(derivatives))
    }

    fn matrix_elementwise(
        a: &Matrix<T, Self>,
        b: &Matrix<T, Self>,
        op: BinaryOp,
    ) -> Matrix<T, Self> {
        counters::elementwise_of::<T>(a.rows() * a.cols(), 2);
        match op {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            BinaryOp::Div => a / b,
            BinaryOp::Rem => a % b,
        }
    }

    fn matrix_unary(a: &Matrix<T, Self>, f: Analytic) -> Matrix<T, Self> {
        counters::elementwise_of::<T>(a.rows() * a.cols(), 1);
        Matrix::from_flat(a.rows(), a.cols(), unary_values(a.data(), f))
    }

    fn matrix_power_scalar(a: &Matrix<T, Self>, scalar: T, scalar_left: bool) -> Matrix<T, Self> {
        counters::elementwise_of::<T>(a.rows() * a.cols(), 1);
        if scalar_left {
            a.map(|&x| scalar.powf(x))
        } else {
            a.pow(scalar)
        }
    }

    fn matrix_unary_dual(
        value: &Matrix<T, Self>,
        tangent: &Matrix<T, Self>,
        f: Analytic,
    ) -> (Matrix<T, Self>, Matrix<T, Self>) {
        counters::kernel(4 * value.rows() * value.cols() * size_of::<T>(), 2);
        assert_eq!(
            value.shape(),
            tangent.shape(),
            "unary_dual: value and tangent shapes differ"
        );
        let (rows, cols) = value.shape();
        let (values, derivatives) = unary_dual_values(value.data(), tangent.data(), f);
        (
            Matrix::from_flat(rows, cols, values),
            Matrix::from_flat(rows, cols, derivatives),
        )
    }

    fn matmul_transposed_add(
        a: &Matrix<T, Self>,
        b: &Matrix<T, Self>,
        transposed: Transposed,
        addend: Matrix<T, Self>,
    ) -> Matrix<T, Self> {
        // Accelerate reads either operand transposed where it lies.
        #[cfg(target_os = "macos")]
        let addend = {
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
            let mut output = addend;
            if crate::tensors::accelerate_dispatch::gemm(
                a.data(),
                transposed == Transposed::Left,
                b.data(),
                transposed == Transposed::Right,
                (rows, inner, cols),
                output.data_mut(),
                true,
            ) {
                counters::kernel(
                    (a.rows() * a.cols() + b.rows() * b.cols() + 2 * rows * cols) * size_of::<T>(),
                    0,
                );
                return output;
            }
            output
        };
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
        // `f16` and `bf16` accumulate the taps in `f32` and round each output
        // once, as the GPU kernel does.
        if let (Some(input), Some(window)) = (widened(input), widened(window)) {
            return narrowed(correlate_values(&input, &window, flip));
        }
        correlate_values(input, window, flip)
    }

    fn flip(input: &Matrix<T, Self>) -> Matrix<T, Self> {
        counters::elementwise_of::<T>(input.rows() * input.cols(), 1);
        let (rows, cols) = input.shape();
        let values = input.data();
        // Both axes reversed is the whole buffer reversed.
        let out: Vec<T> = values.iter().rev().copied().collect();
        Matrix::from_flat(rows, cols, out)
    }

    fn correlate_window_gradient(
        input: &Matrix<T, Self>,
        adjoint: &Matrix<T, Self>,
    ) -> Matrix<T, Self> {
        // K̄[a][b] = Σᵢⱼ Ȳ[i][j]·X[i+a][j+b] — the input correlated with the
        // adjoint, which lands on exactly the window's shape.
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
        if let (Some(adjoint), Some(window)) = (widened(adjoint), widened(window)) {
            return narrowed(correlate_input_gradient_values(
                &adjoint,
                &window,
                forward_flip,
            ));
        }
        correlate_input_gradient_values(adjoint, window, forward_flip)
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
        let values = input.data();

        let mut out = vec![T::zero(); padded_rows * padded_cols];
        for row in 0..rows {
            let start = (row + pad_rows) * padded_cols + pad_cols;
            out[start..start + cols].copy_from_slice(&values[row * cols..(row + 1) * cols]);
        }
        Matrix::from_flat(padded_rows, padded_cols, out)
    }

    fn vector_moments(a: &Vector<T, Self>) -> (T, T) {
        counters::kernel(2 * a.len() * size_of::<T>(), 0);
        moments_pair(&a.moments())
    }

    fn matrix_moments(a: &Matrix<T, Self>) -> (T, T) {
        counters::kernel(2 * a.rows() * a.cols() * size_of::<T>(), 0);
        moments_pair(&a.moments())
    }

    fn matrix_axis_moments(a: &Matrix<T, Self>, axis: Axis) -> (Vector<T, Self>, Vector<T, Self>) {
        counters::kernel(
            (2 * a.rows() * a.cols() + 2 * axis.extent(a.shape())) * size_of::<T>(),
            2,
        );
        let moments = a.moments_axis(axis);
        (moments.means, moments.sum_squared_deviations)
    }

    fn vector_distribution(
        a: &Vector<T, Self>,
        family: Family,
        statistic: Statistic,
        parameters: (T, T),
    ) -> Vector<T, Self> {
        counters::elementwise_of::<T>(a.len(), 1);
        a.distribution(
            statistic,
            &Distribution::from_parameters(family, parameters),
        )
    }

    fn matrix_distribution(
        a: &Matrix<T, Self>,
        family: Family,
        statistic: Statistic,
        parameters: (T, T),
    ) -> Matrix<T, Self> {
        counters::elementwise_of::<T>(a.rows() * a.cols(), 1);
        a.distribution(
            statistic,
            &Distribution::from_parameters(family, parameters),
        )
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
        a.distribution_axis(axis, statistic, &axis_distributions(family, first, second))
    }

    fn fused(
        program: &Program<T>,
        space: &Space,
        inputs: &[Source<'_, Self>],
        updated: &mut [Sink<'_, Self>],
    ) -> Vec<Fresh<Self>> {
        fused::host(program, space, inputs, updated)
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
        fused::host_sum(program, space, inputs, axis)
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
        fused::host_matmul(program, space, a, b, inputs)
    }

    fn row_moments(
        input: &Source<'_, Self>,
        place: Place,
        shape: (usize, usize),
    ) -> (Vector<T, Self>, Vector<T, Self>) {
        fused::host_row_moments(input, place, shape)
    }

    fn strided_binary(
        a: TensorView<'_, T, Self>,
        b: TensorView<'_, T, Self>,
        op: Pairwise,
    ) -> Vector<T, Self> {
        counters::elementwise_of::<T>(a.len(), 2);
        Vector::new(strided::binary(a.strided(), b.strided(), op))
    }

    fn reduce_axes(
        input: TensorView<'_, T, Self>,
        axes: &[usize],
        op: AxisReduction,
    ) -> Vector<T, Self> {
        let split = input.split_for(axes);
        counters::kernel((input.len() + split.results()) * size_of::<T>(), 1);
        Vector::new(strided::reduce(input.strided(), axes, op))
    }

    fn arg_reduce(input: TensorView<'_, T, Self>, axis: usize, op: Reduce) -> Vector<u32, Self> {
        let results = input.len() / input.shape()[axis];
        counters::kernel(input.len() * size_of::<T>() + results * size_of::<u32>(), 1);
        Vector::new(strided::arg_reduce(input.strided(), axis, op))
    }
}

/// `f` of every element.
fn unary_values<T: Real>(values: &[T], f: Analytic) -> Vec<T> {
    let mut out = vec![T::zero(); values.len()];
    if f != Analytic::Sqrt || !crate::compact::sqrt(values, &mut out) {
        crate::vmath::unary_parallel(f, values, &mut out);
    }
    out
}

/// `f` of every element, and its derivative times the matching tangent.
fn unary_dual_values<T: Real>(values: &[T], tangents: &[T], f: Analytic) -> (Vec<T>, Vec<T>) {
    let mut derivatives = vec![T::zero(); values.len()];
    crate::vmath::tangents_parallel(f, values, tangents, &mut derivatives);
    let mut out = vec![T::zero(); values.len()];
    crate::vmath::unary_parallel(f, values, &mut out);
    (out, derivatives)
}

/// The taps in the order a correlation visits them: backwards when flipped.
#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn visited<T: Real>(taps: &[T], flip: bool) -> std::borrow::Cow<'_, [T]> {
    if flip {
        taps.iter().rev().copied().collect()
    } else {
        taps.into()
    }
}

/// The values of a valid correlation; the host kernel without its bookkeeping.
fn correlate_values<T: Real>(
    input: &Matrix<T, Host>,
    window: &Matrix<T, Host>,
    flip: bool,
) -> Matrix<T, Host> {
    let cols = input.cols();
    let (window_rows, window_cols) = window.shape();
    let (out_rows, out_cols) = correlation_shape(input.shape(), window.shape());
    let (values, taps) = (input.data(), window.data());

    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let shapes = simd_dispatch::Correlation {
            input: input.shape(),
            window: window.shape(),
            reverse: false,
            output: (out_rows, out_cols),
        };
        let mut out = vec![T::zero(); out_rows * out_cols];
        if simd_dispatch::correlate(values, &visited(taps, flip), shapes, &mut out) {
            return Matrix::from_flat(out_rows, out_cols, out);
        }
    }

    let mut out = Vec::with_capacity(out_rows * out_cols);
    for row in 0..out_rows {
        for col in 0..out_cols {
            let mut sum = T::zero();
            for window_row in 0..window_rows {
                for window_col in 0..window_cols {
                    let (tap_row, tap_col) = if flip {
                        (window_rows - 1 - window_row, window_cols - 1 - window_col)
                    } else {
                        (window_row, window_col)
                    };
                    sum = sum
                        + values[(row + window_row) * cols + col + window_col]
                            * taps[tap_row * window_cols + tap_col];
                }
            }
            out.push(sum);
        }
    }
    Matrix::from_flat(out_rows, out_cols, out)
}

/// The values of a correlation's input gradient — the full correlation of the
/// adjoint with the window, applied the other way round.
fn correlate_input_gradient_values<T: Real>(
    adjoint: &Matrix<T, Host>,
    window: &Matrix<T, Host>,
    forward_flip: bool,
) -> Matrix<T, Host> {
    // X̄[p][q] = Σᵤᵥ Ȳ[p−u][q−v]·K[u][v], with the taps reversed when the
    // forward pass reversed them. Out-of-range adjoint indices are the zeros
    // a full correlation pads with.
    let (out_rows, out_cols) = adjoint.shape();
    let (window_rows, window_cols) = window.shape();
    let (rows, cols) = (out_rows + window_rows - 1, out_cols + window_cols - 1);
    let (upstream, taps) = (adjoint.data(), window.data());

    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let shapes = simd_dispatch::Correlation {
            input: adjoint.shape(),
            window: window.shape(),
            reverse: true,
            output: (rows, cols),
        };
        let mut out = vec![T::zero(); rows * cols];
        if simd_dispatch::correlate(upstream, &visited(taps, forward_flip), shapes, &mut out) {
            return Matrix::from_flat(rows, cols, out);
        }
    }

    let mut out = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            let mut sum = T::zero();
            for window_row in 0..window_rows {
                for window_col in 0..window_cols {
                    if row < window_row || col < window_col {
                        continue;
                    }
                    let (source_row, source_col) = (row - window_row, col - window_col);
                    if source_row >= out_rows || source_col >= out_cols {
                        continue;
                    }
                    let (tap_row, tap_col) = if forward_flip {
                        (window_rows - 1 - window_row, window_cols - 1 - window_col)
                    } else {
                        (window_row, window_col)
                    };
                    sum = sum
                        + upstream[source_row * out_cols + source_col]
                            * taps[tap_row * window_cols + tap_col];
                }
            }
            out.push(sum);
        }
    }
    Matrix::from_flat(rows, cols, out)
}

/// A compact (`f16` or `bf16`) matrix widened to `f32`, exactly; `None` for
/// every other element type.
fn widened<T: Real>(m: &Matrix<T, Host>) -> Option<Matrix<f32, Host>> {
    let (rows, cols) = m.shape();
    Some(Matrix::from_flat(
        rows,
        cols,
        crate::compact::widen(m.data())?,
    ))
}

/// An `f32` result rounded back to the compact type [`widened`] came from.
fn narrowed<T: Real>(m: Matrix<f32, Host>) -> Matrix<T, Host> {
    let (rows, cols) = m.shape();
    Matrix::from_flat(
        rows,
        cols,
        crate::compact::narrow(m.data()).expect("only compact types are widened"),
    )
}
