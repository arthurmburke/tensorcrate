//! The host's vectorized and threaded paths against the definitions they speed
//! up: bit for bit wherever the terms and their order are the same.

use half::{bf16, f16};
use tensorcrate::numbers::{Complex, Field, Real};
use tensorcrate::statistics::{Correction, Distribution};
use tensorcrate::tensors::{
    Analytic, BinaryOp, CsrMatrix, ElementOperator, Host, Kernels, LinearOperator, MatVec, Matrix,
    Reduce, Tensor, Vector,
};

fn noise<T: Real>(len: usize, seed: usize) -> Vec<T> {
    (0..len)
        .map(|i| T::from_f64(((i * 7919 + seed * 104_729) % 2003) as f64 / 1001.0 - 1.0))
        .collect()
}

fn bits<T: Real>(values: &[T]) -> Vec<u64> {
    values
        .iter()
        .map(|x| match x.into_f64() {
            x if x.is_nan() => u64::MAX,
            x => x.to_bits(),
        })
        .collect()
}

/// `Σᵤᵥ taps[u][v]·input[i ± u][j ± v]` over the terms inside the input.
fn naive_correlation<T: Real>(
    input: &Matrix<T>,
    taps: &Matrix<T>,
    flip: bool,
    reverse: bool,
    (rows, cols): (usize, usize),
) -> Vec<T> {
    let (in_rows, in_cols) = input.shape();
    let (win_rows, win_cols) = taps.shape();
    let mut out = Vec::new();
    for i in 0..rows as isize {
        for j in 0..cols as isize {
            let mut sum = T::zero();
            for u in 0..win_rows {
                for v in 0..win_cols {
                    let sign = if reverse { -1 } else { 1 };
                    let (row, col) = (i + sign * u as isize, j + sign * v as isize);
                    let inside = (0..in_rows as isize).contains(&row)
                        && (0..in_cols as isize).contains(&col);
                    if !inside {
                        continue;
                    }
                    let tap = if flip {
                        taps.data()[(win_rows - 1 - u) * win_cols + win_cols - 1 - v]
                    } else {
                        taps.data()[u * win_cols + v]
                    };
                    sum = sum + input.data()[row as usize * in_cols + col as usize] * tap;
                }
            }
            out.push(sum);
        }
    }
    out
}

fn check_correlations<T: Real>()
where
    Host: Kernels<T>,
{
    for (rows, cols) in [(1, 1), (3, 5), (7, 8), (13, 17), (20, 41), (150, 170)] {
        for (win_rows, win_cols) in [(1, 1), (2, 3), (3, 3), (5, 2), (7, 9), (13, 17)] {
            let input = Matrix::<T>::from_flat(rows, cols, noise::<T>(rows * cols, 1));
            let mut taps = noise::<T>(win_rows * win_cols, 2);
            if win_cols == 3 {
                // An infinite tap makes a term past the edge matter: it must be
                // passed over, not multiplied by a zero.
                taps[1] = T::infinity();
            }
            let taps = Matrix::<T>::from_flat(win_rows, win_cols, taps);
            for flip in [false, true] {
                let shape = format!("{rows}×{cols} by {win_rows}×{win_cols}, flip {flip}");
                if win_rows <= rows && win_cols <= cols {
                    let out = (rows - win_rows + 1, cols - win_cols + 1);
                    let got = Host::correlate(&input, &taps, flip);
                    let want = naive_correlation(&input, &taps, flip, false, out);
                    assert_eq!(bits(got.data()), bits(&want), "{shape}");
                }
                let out = (rows + win_rows - 1, cols + win_cols - 1);
                let got = Host::correlate_input_gradient(&input, &taps, flip);
                let want = naive_correlation(&input, &taps, flip, true, out);
                assert_eq!(bits(got.data()), bits(&want), "gradient, {shape}");
            }
        }
    }
}

#[test]
fn correlations_match_the_definition_bit_for_bit() {
    check_correlations::<f32>();
    check_correlations::<f64>();
}

fn check_tangents<T: Real>(len: usize)
where
    Host: Kernels<T>,
{
    let mut values = noise::<T>(len, 3);
    values[1] = T::nan();
    values[2] = T::from_f64(20_000.0);
    values[3] = T::zero();
    let tangents = noise::<T>(len, 4);
    let (x, d) = (Vector::new(values.clone()), Vector::new(tangents.clone()));
    for op in [
        Analytic::Sin,
        Analytic::Cos,
        Analytic::Tan,
        Analytic::Sec,
        Analytic::Csc,
        Analytic::Arcsin,
        Analytic::Arccos,
        Analytic::Arctan,
        Analytic::Exp,
        Analytic::Ln,
        Analytic::Sinh,
        Analytic::Cosh,
        Analytic::Tanh,
        Analytic::Sqrt,
    ] {
        let (_, got) = Host::vector_unary_dual(&x, &d, op);
        let want: Vec<T> = values
            .iter()
            .zip(&tangents)
            .map(|(&x, &d)| op.derivative(x) * d)
            .collect();
        assert_eq!(bits(got.data()), bits(&want), "{op:?}");
    }
}

#[test]
fn tangents_match_the_scalar_derivative_bit_for_bit() {
    check_tangents::<f32>(1_030);
    check_tangents::<f32>(20_001);
    check_tangents::<f64>(1_030);
    check_tangents::<f16>(1_030);
    check_tangents::<bf16>(1_030);
}

#[test]
fn axis_extremes_and_their_positions_match_the_definition() {
    let shape = [5, 7, 37];
    let mut values = noise::<f32>(shape.iter().product(), 5);
    values.iter_mut().step_by(11).for_each(|x| *x = f32::NAN);
    values.iter_mut().skip(3).step_by(13).for_each(|x| *x = 1.0);
    values
        .iter_mut()
        .skip(4)
        .step_by(17)
        .for_each(|x| *x = -0.0);
    values[..37].fill(f32::NAN);
    values[37..74].fill(f32::NEG_INFINITY);
    let tensor = Tensor::<f32>::from_vec(&shape, values.clone());
    for axis in 0..3 {
        let outer: usize = shape[..axis].iter().product();
        let inner: usize = shape[axis + 1..].iter().product();
        for op in [Reduce::Min, Reduce::Max] {
            let (mut extremes, mut positions) = (Vec::new(), Vec::new());
            for o in 0..outer {
                for i in 0..inner {
                    let slice: Vec<f32> = (0..shape[axis])
                        .map(|k| values[(o * shape[axis] + k) * inner + i])
                        .collect();
                    let extreme = op.fold(&slice);
                    extremes.push(extreme);
                    positions.push(slice.iter().position(|&x| x == extreme).unwrap_or(0) as u32);
                }
            }
            let got = tensor.reduce_axes(op, axis, false);
            assert!(got.to_vec() == extremes, "{op:?} along {axis}");
            let got = match op {
                Reduce::Min => tensor.argmin(axis, false),
                _ => tensor.argmax(axis, false),
            };
            assert_eq!(got.to_vec(), positions, "{op:?} position along {axis}");
        }
    }
}

fn check_axis_sums<T: Real>(tolerance: f64)
where
    Host: Kernels<T>,
{
    let shape = [6, 9, 700];
    let values = noise::<T>(shape.iter().product(), 6);
    let tensor = Tensor::<T>::from_vec(&shape, values.clone());
    for axis in 0..3 {
        let outer: usize = shape[..axis].iter().product();
        let inner: usize = shape[axis + 1..].iter().product();
        let sums = tensor.sum_axes(axis, false).to_vec();
        let variances = tensor
            .var_axes(axis, Correction::Population, false)
            .to_vec();
        for o in 0..outer {
            for i in 0..inner {
                let slice: Vec<f64> = (0..shape[axis])
                    .map(|k| values[(o * shape[axis] + k) * inner + i].into_f64())
                    .collect();
                let n = slice.len() as f64;
                let sum: f64 = slice.iter().sum();
                let variance = slice.iter().map(|x| (x - sum / n).powi(2)).sum::<f64>() / n;
                let close = |got: T, want: f64| {
                    let error = (got.into_f64() - want).abs();
                    assert!(error <= tolerance * (1.0 + want.abs()), "{got} for {want}");
                };
                close(sums[o * inner + i], sum);
                close(variances[o * inner + i], variance);
            }
        }
    }
}

#[test]
fn axis_sums_and_variances_match_an_f64_reference() {
    check_axis_sums::<f32>(1e-5);
    check_axis_sums::<f64>(1e-13);
    check_axis_sums::<f16>(1e-3);
    check_axis_sums::<bf16>(1e-2);
}

fn check_compact<T: Real>(tolerance: f64)
where
    Host: Kernels<T>,
{
    for len in [1, 7, 8, 31, 32, 33, 100, 4099] {
        let (a, b) = (noise::<T>(len, 7), noise::<T>(len, 8));
        let want: f64 = a
            .iter()
            .zip(&b)
            .map(|(x, y)| x.into_f64() * y.into_f64())
            .sum();
        let (x, y) = (Vector::new(a.clone()), Vector::new(b));
        let got = x.dot(&y).into_f64();
        assert!((got - want).abs() <= tolerance * (1.0 + want.abs()), "dot");
        let want: f64 = a.iter().map(|x| x.into_f64()).sum();
        let got = x.sum().into_f64();
        assert!((got - want).abs() <= tolerance * (1.0 + want.abs()), "sum");

        let mut running = 0.0f32;
        let scan: Vec<T> = a
            .iter()
            .map(|x| {
                running += x.into_f64() as f32;
                T::from_f64(f64::from(running))
            })
            .collect();
        assert_eq!(bits(x.prefix_sum().data()), bits(&scan), "prefix sum");

        let mut holes = a;
        holes.iter_mut().step_by(3).for_each(|x| *x = T::nan());
        for op in [Reduce::Min, Reduce::Max] {
            let got = Vector::new(holes.clone()).reduce(op);
            assert_eq!(bits(&[got]), bits(&[op.fold(&holes)]), "{op:?} of {len}");
        }
    }
}

#[test]
fn compact_folds_match_their_definitions() {
    check_compact::<f16>(1e-3);
    check_compact::<bf16>(1e-2);
}

#[test]
fn threaded_maps_match_one_element_at_a_time() {
    let values = noise::<f32>(100_003, 9);
    let x = Vector::new(values.clone());
    let normal = Distribution::Normal {
        mean: 0.1f32,
        stddev: 0.7,
    };
    let each = |f: &dyn Fn(f32) -> f32| values.iter().map(|&x| f(x)).collect::<Vec<_>>();
    assert_eq!(bits(x.cdf(&normal).data()), bits(&each(&|v| normal.cdf(v))));
    assert_eq!(bits(x.pdf(&normal).data()), bits(&each(&|v| normal.pdf(v))));
    assert_eq!(bits(x.pow(2.5).data()), bits(&each(&|v| v.powf(2.5))));
    assert_eq!(bits((&x + &x).data()), bits(&each(&|v| v + v)));
    assert_eq!(
        bits(x.max_scalar(0.25).data()),
        bits(&each(&|v| v.max(0.25)))
    );
    assert_eq!(
        bits(x.clamp(-0.5, 0.5).data()),
        bits(&each(&|v| v.clamp(-0.5, 0.5)))
    );
}

#[test]
fn matrix_vector_products_sum_each_row_as_a_dot_product() {
    for (rows, cols) in [(4, 200), (5, 333), (64, 64), (700, 1001)] {
        let m = Matrix::<f32>::from_flat(rows, cols, noise::<f32>(rows * cols, 10));
        let v = Vector::new(noise::<f32>(cols, 11));
        let want: Vec<f32> = m
            .row_iter()
            .map(|row| Vector::new(row.to_vec()).dot(&v))
            .collect();
        assert_eq!(bits(m.matvec(&v).data()), bits(&want), "{rows}×{cols}");
    }
}

#[test]
fn sparse_products_match_the_definition_bit_for_bit() {
    let (rows, cols) = (20_000, 9_001);
    let entries: Vec<(usize, usize, f32)> = (0..rows)
        .flat_map(|row| {
            (0..row % 9).map(move |k| (row, (row * 31 + k * k * 977) % cols, k as f32 / 7.0 - 0.4))
        })
        .collect();
    let csr = CsrMatrix::<f32>::from_triplets(rows, cols, entries);
    let v = noise::<f32>(cols, 12);
    let want: Vec<f32> = csr
        .row_offsets()
        .windows(2)
        .map(|ends| {
            (ends[0] as usize..ends[1] as usize).fold(0.0, |sum, k| {
                sum + csr.values()[k] * v[csr.column_indices()[k] as usize]
            })
        })
        .collect();
    let got = MatVec::matvec(&csr, &Vector::new(v));
    assert_eq!(bits(got.data()), bits(&want));
}

#[test]
fn permuted_layouts_copy_and_add_in_order() {
    let shape = [5, 33, 18];
    let values = noise::<f32>(shape.iter().product(), 13);
    let tensor = Tensor::<f32>::from_vec(&shape, values.clone());
    let at = |index: [usize; 3]| values[(index[0] * shape[1] + index[1]) * shape[2] + index[2]];
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let mut want = Vec::new();
        for i in 0..shape[order[0]] {
            for j in 0..shape[order[1]] {
                for k in 0..shape[order[2]] {
                    let mut index = [0; 3];
                    (index[order[0]], index[order[1]], index[order[2]]) = (i, j, k);
                    want.push(at(index));
                }
            }
        }
        let turned = tensor.permute(&order);
        let copy = turned.contiguous();
        assert_eq!(copy.to_vec(), want, "{order:?}");
        let sums: Vec<f32> = want.iter().map(|x| x + x).collect();
        let both = turned.elementwise(tensor.permute(&order), BinaryOp::Add);
        assert_eq!(both.to_vec(), sums, "{order:?}");
        let one = copy.elementwise(tensor.permute(&order), BinaryOp::Add);
        assert_eq!(one.to_vec(), sums, "{order:?}");
    }
}

/// Element products against the definition, in the order the operator documents:
/// each row sums its contributing elements in turn.
fn check_elements<T: Field>(cells: usize, value: impl Fn(usize) -> T) {
    const WIDTH: usize = 3;
    let size = cells + WIDTH;
    let dofs: Vec<u32> = (0..cells * WIDTH)
        .map(|k| (k / WIDTH + (k % WIDTH) * 5 % 4) as u32)
        .collect();
    let values: Vec<T> = (0..cells * WIDTH * WIDTH).map(&value).collect();
    let x: Vec<T> = (0..size).map(|i| value(i * 7 + 1)).collect();
    let operator = ElementOperator::new(size, WIDTH, dofs.clone(), values.clone()).unwrap();
    for adjoint in [false, true] {
        let mut want = vec![T::zero(); size];
        for (local, &row) in dofs.iter().enumerate() {
            let (cell, i) = (local / WIDTH, local % WIDTH);
            for j in 0..WIDTH {
                let block = &values[cell * WIDTH * WIDTH..];
                let entry = if adjoint {
                    block[j * WIDTH + i].conj()
                } else {
                    block[i * WIDTH + j]
                };
                let input = x[dofs[cell * WIDTH + j] as usize];
                want[row as usize] = want[row as usize] + entry * input;
            }
        }
        let mut y = Vector::zeros(size);
        if adjoint {
            operator.apply_adjoint(&Vector::new(x.clone()), &mut y);
        } else {
            operator.apply(&Vector::new(x.clone()), &mut y);
        }
        assert!(y.data() == want, "{cells} cells, adjoint {adjoint}");
    }
}

#[test]
fn element_products_match_the_definition() {
    let real = |k: usize| ((k * 7919) % 2003) as f32 / 1001.0 - 1.0;
    // The larger size is split across threads.
    for cells in [5, 20_000] {
        check_elements::<f32>(cells, real);
        check_elements::<f64>(cells, |k| f64::from(real(k)));
        check_elements(cells, |k| Complex::new(real(k), real(k + 1)));
    }
}

#[test]
fn threaded_adjoint_sparse_products_match_the_transpose() {
    let (rows, cols) = (30_000, 25_000);
    let entries: Vec<(usize, usize, f32)> = (0..rows)
        .flat_map(|row| (0..6).map(move |k| (row, (row * 31 + k * 977) % cols, k as f32 - 2.5)))
        .collect();
    let turned = entries.iter().map(|&(row, col, value)| (col, row, value));
    let transpose = CsrMatrix::<f32>::from_triplets(cols, rows, turned);
    let csr = CsrMatrix::<f32>::from_triplets(rows, cols, entries.iter().copied());
    let x = Vector::new(noise::<f32>(rows, 14));
    let (mut got, mut want) = (Vector::zeros(cols), Vector::zeros(cols));
    csr.apply_adjoint(&x, &mut got);
    transpose.apply(&x, &mut want);
    assert_eq!(bits(got.data()), bits(want.data()));
}
