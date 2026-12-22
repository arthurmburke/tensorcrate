//! The Metal entry points.

use super::interpret::with_product;
use super::operand::{Element, Fresh, Sink, SinkData, Source, SourceData};
use super::program::{DType, Program, Remap, RowStatistic};
use super::rows::{axis_sum, input_matrix, row_statistics, source_of};
use super::view::{Output, Place, Space};
use crate::tensors::{Axis, Kernels, Matrix, Vector};

/// The [`Metal`](crate::tensors::Metal) entry point for [`Kernels::fused`]: one
/// dispatch of the bytecode shader. A non-resident operand or an instruction
/// without a shader implementation is rejected rather than interpreted on the
/// Host.
///
/// The shader is compiled once per [`MetalElement`](crate::metal::MetalElement)
/// and the program's own `T` picks the instance, so a `Program<f16>` runs in
/// `half` registers on the GPU just as it runs in `f16` tiles on the host.
pub(crate) fn metal<T: crate::metal::MetalElement>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, crate::tensors::Metal>],
    updated: &mut [Sink<'_, crate::tensors::Metal>],
) -> Vec<Fresh<crate::tensors::Metal>> {
    crate::tensors::require_metal("fused program", resident(program, space, inputs, updated))
}

/// The [`Metal`](crate::tensors::Metal) entry point for
/// [`Kernels::fused_with_statistics`]: one kernel over whole rows when every
/// operand is device-resident and the program has a kernel of its own, and
/// otherwise the statistics and then [`metal`].
pub(crate) fn metal_with_statistics<T: crate::metal::MetalElement>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, crate::tensors::Metal>],
    updated: &mut [Sink<'_, crate::tensors::Metal>],
) -> Vec<Fresh<crate::tensors::Metal>> {
    if let Some(fresh) = resident_rows(program, space, inputs, updated) {
        return fresh;
    }
    let statistics = row_statistics(program, space, inputs);
    let mut all: Vec<Source<'_, crate::tensors::Metal>> =
        inputs.iter().map(Source::reborrow).collect();
    all.extend(statistics.iter().map(source_of));
    metal(program, space, &all, updated)
}

pub(super) fn resident_rows<T: crate::metal::MetalElement>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, crate::tensors::Metal>],
    updated: &[Sink<'_, crate::tensors::Metal>],
) -> Option<Vec<Fresh<crate::tensors::Metal>>> {
    let shape = space.shape;
    if !program.runs_on_metal() || program.derived.len() > 16 {
        return None;
    }
    let mut read = device::sources(inputs)?;
    // The statistics' slots, which the kernel computes rather than reads.
    let filler = *read.first()?;
    read.extend(program.derived.iter().map(|_| filler));
    let mut written = Vec::with_capacity(program.outputs.len());
    for target in updated {
        let buffer = device::sink(&target.data)?;
        read.push(buffer);
        written.push(buffer);
    }
    let fresh = device::allocate(program, shape.0 * shape.1)?;
    written.extend(fresh.iter().map(device::Allocation::raw));

    let mut statistics = [(0u8, 0u8, 0u8, false); 16];
    let identity = Remap::identity(program.space.len());
    for (entry, &(of, statistic)) in statistics.iter_mut().zip(&program.derived) {
        *entry = (
            of,
            program.inputs[usize::from(of)] as u8,
            program.load_index(of, identity) as u8,
            statistic == RowStatistic::Deviations,
        );
    }
    let statistics = crate::metal::RowStatistics {
        first: program.given_inputs() as u8,
        statistics,
        count: program.derived.len(),
    };
    let places = shader_places(program, space, inputs, 0)?;
    crate::metal::fused_rows::<T>(
        &program.encode(Some(space)),
        shape,
        &read,
        &written,
        &places,
        statistics,
    )?;
    Some(
        fresh
            .into_iter()
            .map(device::Allocation::into_fresh)
            .collect(),
    )
}

/// [`row_moments`](Kernels::row_moments) on Metal: the moments kernel on the
/// input where it lies, when it is resident and of type `T`.
pub(crate) fn metal_row_moments<T: crate::metal::MetalElement>(
    source: &Source<'_, crate::tensors::Metal>,
    place: Place,
    (rows, cols): (usize, usize),
) -> (
    Vector<T, crate::tensors::Metal>,
    Vector<T, crate::tensors::Metal>,
) {
    let in_order = source.view.is_none() && place.offset == 0 && place.in_order(cols);
    let resident = (rows != 0 && cols != 0 && in_order)
        .then(|| source.typed::<T>()?.axis_moments(rows, cols, Axis::Rows))
        .flatten();
    match resident {
        Some((means, deviations)) => (
            Vector::from_storage(rows, means),
            Vector::from_storage(rows, deviations),
        ),
        None => crate::tensors::Metal::matrix_axis_moments(
            &input_matrix(source, place, (rows, cols)),
            Axis::Rows,
        ),
    }
}

/// The [`Metal`](crate::tensors::Metal) entry point for [`Kernels::fused_sum`]: one
/// kernel when the operands are device-resident and the program has a kernel
/// of its own, and otherwise the program and then the sums.
pub(crate) fn metal_sum<T: crate::metal::MetalElement + Element>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, crate::tensors::Metal>],
    axis: Axis,
) -> Vector<T, crate::tensors::Metal> {
    resident_sum(program, space, inputs, axis).unwrap_or_else(|| {
        let data = metal(program, space, inputs, &mut []).remove(0);
        let (rows, cols) = space.shape;
        axis_sum(Output::new(&[rows, cols], data).into_matrix::<T>(), axis)
    })
}

pub(super) fn resident_sum<T: crate::metal::MetalElement + Element>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, crate::tensors::Metal>],
    axis: Axis,
) -> Option<Vector<T, crate::tensors::Metal>> {
    let shape = space.shape;
    use crate::metal::MetalBuffer;
    use crate::tensors::MetalStorage;

    if !program.runs_on_metal() {
        return None;
    }
    let read = device::sources(inputs)?;
    let len = match axis {
        Axis::Rows => shape.0,
        Axis::Columns => shape.1,
    };
    let places = shader_places(program, space, inputs, 0)?;
    let sums = MetalBuffer::<T>::allocate(len)?;
    crate::metal::fused_sum::<T>(
        &program.encode(Some(space)),
        shape,
        &read,
        &places,
        axis == Axis::Rows,
        sums.raw(),
    )?;
    Some(Vector::from_storage(len, MetalStorage::from_device(sums)))
}

/// The [`Metal`](crate::tensors::Metal) entry point for [`Kernels::matmul_epilogue`]:
/// one dispatch when the operands are device-resident and the program runs on
/// the shader, and otherwise the product followed by [`metal`].
pub(crate) fn metal_matmul<T: crate::metal::MetalElement + Element>(
    program: &Program<T>,
    space: &Space,
    a: &Matrix<T, crate::tensors::Metal>,
    b: &Matrix<T, crate::tensors::Metal>,
    inputs: &[Source<'_, crate::tensors::Metal>],
) -> Vec<Fresh<crate::tensors::Metal>> {
    resident_matmul(program, space, a, b, inputs).unwrap_or_else(|| {
        let product = a.matmul(b);
        let sources = with_product(&product, inputs);
        metal(program, space, &sources, &mut [])
    })
}

mod device {
    use half::{bf16, f16};
    use objc2::runtime::ProtocolObject;
    use objc2_metal::MTLBuffer;

    use super::{DType, Fresh, Program, SinkData, Source, SourceData};
    use crate::metal::MetalBuffer;
    use crate::tensors::{Metal, MetalStorage};

    pub(super) type Raw = ProtocolObject<dyn MTLBuffer>;

    pub(super) fn raw<T: Copy + 'static>(storage: &MetalStorage<T>) -> Option<&Raw> {
        Some(storage.device()?.raw())
    }

    /// The device buffer behind each source, or `None` if any is not resident
    /// or is `f64`, which the shaders do not have.
    pub(super) fn sources<'a>(inputs: &'a [Source<'_, Metal>]) -> Option<Vec<&'a Raw>> {
        inputs
            .iter()
            .map(|input| match input.data {
                SourceData::F32(storage) => raw(storage),
                SourceData::F16(storage) => raw(storage),
                SourceData::Bf16(storage) => raw(storage),
                SourceData::F64(_) => None,
            })
            .collect()
    }

    /// The elements in the device buffer behind a source: its storage, whole,
    /// whatever part of it a view reads.
    pub(super) fn stored_len(input: &Source<'_, Metal>) -> Option<usize> {
        Some(match input.data {
            SourceData::F32(storage) => storage.device()?.len(),
            SourceData::F16(storage) => storage.device()?.len(),
            SourceData::Bf16(storage) => storage.device()?.len(),
            SourceData::F64(_) => return None,
        })
    }

    /// The device buffer behind an in-place operand.
    pub(super) fn sink<'a>(data: &'a SinkData<'_, Metal>) -> Option<&'a Raw> {
        match data {
            SinkData::F32(storage) => raw(storage),
            SinkData::F16(storage) => raw(storage),
            SinkData::Bf16(storage) => raw(storage),
            SinkData::F64(_) => None,
        }
    }

    /// A fresh output buffer of one of the shader's storage types.
    pub(super) enum Allocation {
        F32(MetalBuffer<f32>),
        F16(MetalBuffer<f16>),
        Bf16(MetalBuffer<bf16>),
    }

    impl Allocation {
        pub(super) fn raw(&self) -> &Raw {
            match self {
                Allocation::F32(buffer) => buffer.raw(),
                Allocation::F16(buffer) => buffer.raw(),
                Allocation::Bf16(buffer) => buffer.raw(),
            }
        }

        pub(super) fn into_fresh(self) -> Fresh<Metal> {
            match self {
                Allocation::F32(buffer) => Fresh::F32(MetalStorage::from_device(buffer)),
                Allocation::F16(buffer) => Fresh::F16(MetalStorage::from_device(buffer)),
                Allocation::Bf16(buffer) => Fresh::Bf16(MetalStorage::from_device(buffer)),
            }
        }
    }

    /// Buffers for the program's fresh outputs, `len` elements each.
    pub(super) fn allocate<T>(program: &Program<T>, len: usize) -> Option<Vec<Allocation>> {
        program.outputs[program.updated..]
            .iter()
            .map(|dtype| {
                Some(match dtype {
                    DType::F32 => Allocation::F32(MetalBuffer::allocate(len)?),
                    DType::F16 => Allocation::F16(MetalBuffer::allocate(len)?),
                    DType::Bf16 => Allocation::Bf16(MetalBuffer::allocate(len)?),
                    DType::F64 => return None,
                })
            })
            .collect()
    }
}

pub(super) fn resident<T: crate::metal::MetalElement>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, crate::tensors::Metal>],
    updated: &[Sink<'_, crate::tensors::Metal>],
) -> Option<Vec<Fresh<crate::tensors::Metal>>> {
    if !program.runs_on_metal() {
        return None;
    }
    let (shape, len) = (space.shape, space.len());
    let mut read = device::sources(inputs)?;
    let mut written = Vec::with_capacity(program.outputs.len());
    for target in updated {
        let buffer = device::sink(&target.data)?;
        read.push(buffer);
        written.push(buffer);
    }
    let fresh = device::allocate(program, len)?;
    written.extend(fresh.iter().map(device::Allocation::raw));

    // An empty program result needs resident allocations but no kernel. Treat
    // that as successful Metal execution instead of invoking the Host
    // interpreter merely because there are no threads to dispatch.
    if len == 0 {
        return Some(
            fresh
                .into_iter()
                .map(device::Allocation::into_fresh)
                .collect(),
        );
    }

    let places = shader_places(program, space, inputs, 0)?;
    crate::metal::fused_elementwise::<T>(
        &program.encode(Some(space)),
        shape,
        &read,
        &written,
        &places,
    )?;
    Some(
        fresh
            .into_iter()
            .map(device::Allocation::into_fresh)
            .collect(),
    )
}

/// Where each of `program`'s distinct loads reads, for the shaders: entry `k`
/// is load `k`'s [`Place`] as `FusedPlace` lays it out in `common.h`. `inputs`
/// are the given inputs from slot `first` on; every other slot — a product, a
/// statistic, a tensor updated in place — is read in order. `None` if a read
/// would reach past its buffer, or an index does not fit the shaders' 32 bits.
pub(super) fn shader_places<T>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, crate::tensors::Metal>],
    first: usize,
) -> Option<Vec<crate::metal::FusedPlace>> {
    let mut table = Vec::with_capacity(program.loads.len().max(1));
    for (&(slot, _), place) in program.loads.iter().zip(&space.places) {
        let source = usize::from(slot)
            .checked_sub(first)
            .and_then(|index| inputs.get(index));
        if let Some(source) = source
            && space.len() != 0
            && place.end(space.shape) > device::stored_len(source)?
        {
            return None;
        }
        let word = |value: usize| u32::try_from(value).ok();
        let mut entry = crate::metal::FusedPlace {
            offset: word(place.offset)?,
            col: word(place.col)?,
            lead: u32::from(place.lead),
            ..Default::default()
        };
        for k in 0..usize::from(place.lead) {
            entry.dims[k] = word(place.dims[k])?;
            entry.steps[k] = word(place.steps[k])?;
        }
        table.push(entry);
    }
    if table.is_empty() {
        table.push(crate::metal::FusedPlace::default());
    }
    Some(table)
}

pub(super) fn resident_matmul<T: crate::metal::MetalElement>(
    program: &Program<T>,
    space: &Space,
    a: &Matrix<T, crate::tensors::Metal>,
    b: &Matrix<T, crate::tensors::Metal>,
    inputs: &[Source<'_, crate::tensors::Metal>],
) -> Option<Vec<Fresh<crate::tensors::Metal>>> {
    if !program.runs_on_metal() {
        return None;
    }
    let (m, k, n) = (a.rows(), a.cols(), b.cols());
    let left = device::raw(a.storage())?;
    let right = device::raw(b.storage())?;
    let read = device::sources(inputs)?;
    let fresh = device::allocate(program, m * n)?;
    let written: Vec<&device::Raw> = fresh.iter().map(device::Allocation::raw).collect();

    // The product is input 0, and the given inputs follow it.
    let places = shader_places(program, space, inputs, 1)?;
    crate::metal::matmul_epilogue::<T>(
        &program.encode(Some(space)),
        (m, k, n),
        left,
        right,
        &read,
        &written,
        &places,
    )?;
    Some(
        fresh
            .into_iter()
            .map(device::Allocation::into_fresh)
            .collect(),
    )
}
