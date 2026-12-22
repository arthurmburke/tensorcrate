//! Row statistics and axis sums around a program.

use std::any::TypeId;

use half::{bf16, f16};

use super::operand::{Source, SourceData};
use super::program::{Program, Remap, RowStatistic};
use super::unfused::load_unfused;
use super::view::{Place, Space};
use crate::numbers::Real;
use crate::tensors::{Axis, Backend, Host, Kernels, Matrix, Vector};

/// A vector of the program's own type as a program input.
pub(crate) fn source_of<B: Backend, T: Real>(vector: &Vector<T, B>) -> Source<'_, B> {
    let storage = vector.storage();
    // SAFETY (each cast): `T` is the type compared with, so `B::Storage<T>` is
    // the storage type cast to.
    let data = unsafe {
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            SourceData::F32(&*std::ptr::from_ref(storage).cast::<B::Storage<f32>>())
        } else if TypeId::of::<T>() == TypeId::of::<f16>() {
            SourceData::F16(&*std::ptr::from_ref(storage).cast::<B::Storage<f16>>())
        } else if TypeId::of::<T>() == TypeId::of::<bf16>() {
            SourceData::Bf16(&*std::ptr::from_ref(storage).cast::<B::Storage<bf16>>())
        } else {
            assert_eq!(TypeId::of::<T>(), TypeId::of::<f64>(), "a float type");
            SourceData::F64(&*std::ptr::from_ref(storage).cast::<B::Storage<f64>>())
        }
    };
    Source {
        data,
        len: vector.len(),
        view: None,
    }
}

/// The input as the `rows × cols` matrix `place` reads of it, in `T`: a copy,
/// converted if it is stored as another type.
pub(crate) fn input_matrix<B: Kernels<T>, T: Real>(
    source: &Source<'_, B>,
    place: Place,
    shape: (usize, usize),
) -> Matrix<T, B> {
    load_unfused(source, shape, place)
}

/// The row statistics a program computes for itself, from its given
/// `inputs`, in the order of their input slots — each pair of moments computed
/// once, by [`Kernels::row_moments`].
pub(crate) fn row_statistics<B: Kernels<T>, T: Real>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, B>],
) -> Vec<Vector<T, B>> {
    let identity = Remap::identity(program.space.len());
    // Each input's mean and deviations, taken as the statistics read them.
    type Moments<T, B> = (u8, Option<Vector<T, B>>, Option<Vector<T, B>>);
    let mut moments: Vec<Moments<T, B>> = Vec::new();
    for &(slot, _) in &program.derived {
        if !moments.iter().any(|&(of, ..)| of == slot) {
            let place = space.places[program.load_index(slot, identity)];
            let (mean, deviations) = B::row_moments(&inputs[usize::from(slot)], place, space.shape);
            moments.push((slot, Some(mean), Some(deviations)));
        }
    }
    program
        .derived
        .iter()
        .map(|&(slot, statistic)| {
            let (_, mean, deviations) = moments
                .iter_mut()
                .find(|(of, ..)| *of == slot)
                .expect("computed above");
            match statistic {
                RowStatistic::Mean => mean.take(),
                RowStatistic::Deviations => deviations.take(),
            }
            .expect("each statistic is read once")
        })
        .collect()
}

/// [`row_moments`](Kernels::row_moments) on the host, read in place when the
/// input is stored as `T`.
pub(crate) fn host_row_moments<T: Real>(
    source: &Source<'_, Host>,
    place: Place,
    shape: (usize, usize),
) -> (Vector<T, Host>, Vector<T, Host>) {
    let in_order = source.view.is_none() && place.offset == 0 && place.in_order(shape.1);
    let moments = match source.typed::<T>().filter(|_| in_order) {
        Some(values) => crate::statistics::axis_moments_of(&values[..], shape, Axis::Rows),
        None => input_matrix::<Host, T>(source, place, shape).moments_axis(Axis::Rows),
    };
    (moments.means, moments.sum_squared_deviations)
}

/// The sums of `matrix` along `axis`, as products with ones — the definition
/// of [`Program::run_sum`].
pub(crate) fn axis_sum<T: Real, B: Kernels<T>>(matrix: Matrix<T, B>, axis: Axis) -> Vector<T, B> {
    let (rows, cols) = matrix.shape();
    match axis {
        Axis::Rows => B::matvec(&matrix, &Vector::filled(cols, T::one())),
        Axis::Columns => B::vecmat(&Vector::filled(rows, T::one()), &matrix),
    }
}
