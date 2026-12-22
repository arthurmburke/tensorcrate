//! Whole-buffer folds and scans: each splits its input into units, one per
//! SIMD group, and combines the units' results in a second dispatch.

use std::mem::size_of;
use std::ptr::NonNull;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLSize};

use crate::tensors::Reduce;

use super::MetalElement;
use super::buffer::MetalBuffer;
use super::device::{Gpu, Pipeline, with_gpu};
use super::sync::{compute, queued};

type Raw = ProtocolObject<dyn MTLBuffer>;

/// Elements a SIMD group reads at once; must match `FOLD_ROW` in the shader.
const ROW: usize = 128;

/// SIMD groups in one threadgroup.
const GROUP: usize = 8;

/// The most units a buffer is split into: enough to occupy every core several
/// times over, and few enough that one SIMD group combines them.
const UNITS: usize = 2048;

/// The shortest unit worth a SIMD group of its own.
const SHORTEST: usize = 1024;

/// The elements of each unit of a `len`-element buffer, and how many units.
fn units(len: usize) -> (usize, usize) {
    let unit = len.div_ceil(UNITS).max(SHORTEST).next_multiple_of(ROW);
    (unit, len.div_ceil(unit))
}

/// What a fold combines, matching `FoldedOp` in the shader.
#[derive(Copy, Clone)]
enum Folded {
    Values(Reduce),
    Products,
    Deviations { divisor: f32 },
}

/// The layout argument of the `fold_units` shader, field for field.
#[repr(C)]
struct FoldLayout {
    count: u32,
    unit: u32,
    folded: u32,
    op: u32,
    divisor: f32,
}

/// The layout argument of the `scan_units` shader, field for field.
#[repr(C)]
struct ScanLayout {
    count: u32,
    unit: u32,
    carried: u32,
}

/// Encode `pipeline` over three buffers and a layout, one SIMD group per unit.
fn encode_units<L>(
    gpu: &Gpu,
    pipeline: &Pipeline,
    buffers: [&Raw; 3],
    layout: &L,
    units: usize,
    work: usize,
) -> Option<()> {
    let encoder = compute(gpu)?;
    encoder.setComputePipelineState(pipeline);
    unsafe {
        for (index, buffer) in buffers.into_iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(buffer), 0, index);
        }
        encoder.setBytes_length_atIndex(NonNull::from(layout).cast(), size_of::<L>(), 3);
    }
    let size = |width| MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    // A short last threadgroup would still be whole SIMD groups, so a buffer
    // of few units starts only those it has.
    let simds = GROUP.min(units);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(
        size(units.div_ceil(simds)),
        size(simds * super::encode::SIMD_LANES),
    );
    queued(gpu, work)
}

/// The fold of a buffer of `len` elements as one `f32` left on the device.
/// `pipeline` is the `fold_units` instance for the buffer's type.
fn fold(
    gpu: &Gpu,
    pipeline: &Pipeline,
    (input, other, len): (&Raw, &Raw, usize),
    folded: Folded,
) -> Option<MetalBuffer<f32>> {
    let (unit, count) = units(len);
    let (kind, op, divisor) = match folded {
        Folded::Values(op) => (0, op, 1.0),
        Folded::Products => (1, Reduce::Sum, 1.0),
        Folded::Deviations { divisor } => (2, Reduce::Sum, divisor),
    };
    let layout = FoldLayout {
        count: u32::try_from(len).ok()?,
        unit: u32::try_from(unit).ok()?,
        folded: kind,
        op: u32::from(u16::from(op)),
        divisor,
    };
    let partials = MetalBuffer::<f32>::allocate(count)?;
    encode_units(
        gpu,
        pipeline,
        [input, other, &partials.raw],
        &layout,
        count,
        len,
    )?;
    if count == 1 {
        return Some(partials);
    }
    let total = MetalBuffer::<f32>::allocate(1)?;
    let layout = FoldLayout {
        count: u32::try_from(count).ok()?,
        unit: u32::try_from(count.next_multiple_of(ROW)).ok()?,
        folded: 0,
        ..layout
    };
    encode_units(
        gpu,
        &gpu.kernels::<f32>().fold,
        [&partials.raw, &partials.raw, &total.raw],
        &layout,
        1,
        count,
    )?;
    Some(total)
}

impl<T: MetalElement> MetalBuffer<T> {
    /// Fold the whole buffer to one value, in at most two dispatches.
    ///
    /// The answer has to come back to the CPU, so this is one of the few
    /// operations that ends in a synchronization rather than leaving work
    /// queued.
    ///
    /// The fold runs in `f32` whatever `T` is, and the `f32` total is what
    /// comes back: rounding it to `T` is the caller's one rounding, and a mean
    /// or a variance built from it should use the unrounded value.
    pub fn reduce(&self, op: Reduce) -> Option<f32> {
        if self.len == 0 {
            return Some(op.identity());
        }
        let total = with_gpu(|gpu| {
            let values = (&**self.raw, &**self.raw, self.len);
            fold(gpu, &gpu.kernels::<T>().fold, values, Folded::Values(op))
        })?;
        Some(total.as_slice()[0])
    }

    /// `Σ xᵢ·yᵢ`, accumulated in `f32`, reading both buffers once and writing
    /// no products. Synchronizes, as [`reduce`](Self::reduce) does.
    pub fn dot(&self, rhs: &Self) -> Option<f32> {
        if self.len != rhs.len {
            return None;
        }
        if self.len == 0 {
            return Some(0.0);
        }
        let total = with_gpu(|gpu| {
            let values = (&**self.raw, &**rhs.raw, self.len);
            fold(gpu, &gpu.kernels::<T>().fold, values, Folded::Products)
        })?;
        Some(total.as_slice()[0])
    }

    /// `Σ(xᵢ − mean)²` over the whole buffer.
    ///
    /// Like [`reduce`](Self::reduce), this accumulates in `f32` and returns the
    /// unrounded `f32` sum; `mean` is the unrounded `f32` mean.
    pub fn sum_squared_deviations(&self, mean: f32) -> Option<f32> {
        if self.len == 0 {
            return Some(0.0);
        }
        let mean = MetalBuffer::<f32>::from_slice(&[mean])?;
        Some(self.deviations(&mean, 1.0)?.as_slice()[0])
    }

    /// The unrounded mean and `Σ(xᵢ − mean)²` of a buffer that is not empty.
    ///
    /// The second pass takes the mean from the first's total on the device, so
    /// the CPU waits once for both.
    pub(crate) fn moments(&self) -> Option<(f32, f32)> {
        if self.len == 0 {
            return None;
        }
        let total = with_gpu(|gpu| {
            let values = (&**self.raw, &**self.raw, self.len);
            let sum = Folded::Values(Reduce::Sum);
            fold(gpu, &gpu.kernels::<T>().fold, values, sum)
        })?;
        let count = self.len as f32;
        let deviations = self.deviations(&total, count)?;
        Some((total.as_slice()[0] / count, deviations.as_slice()[0]))
    }

    /// `Σ(xᵢ − total/divisor)²`, left on the device.
    fn deviations(&self, total: &MetalBuffer<f32>, divisor: f32) -> Option<MetalBuffer<f32>> {
        with_gpu(|gpu| {
            let values = (&**self.raw, &**total.raw, self.len);
            let pipeline = &gpu.kernels::<T>().fold_deviations;
            fold(gpu, pipeline, values, Folded::Deviations { divisor })
        })
    }

    /// Inclusive prefix sum, staying on the device.
    ///
    /// Three dispatches whatever the length: the total of each unit, the scan
    /// of those totals, and the scan of each unit from the total before it. So
    /// the buffer is read twice and written once. The additions land in a
    /// different order from the CPU's running total, which is a rounding
    /// difference rather than a disagreement.
    ///
    /// The running totals are `f32`, and each rounds to `T` once.
    pub fn prefix_sum(&self) -> Option<Self> {
        let output = Self::allocate(self.len)?;
        if self.len == 0 {
            return Some(output);
        }
        let len = self.len;
        let (unit, count) = units(len);
        let layout = ScanLayout {
            count: u32::try_from(len).ok()?,
            unit: u32::try_from(unit).ok()?,
            carried: u32::from(count > 1),
        };
        // One unit has nothing before it, and never reads its carry.
        let carries = MetalBuffer::<f32>::allocate(count)?;
        with_gpu(|gpu| {
            if count > 1 {
                let totals = MetalBuffer::<f32>::allocate(count)?;
                let kernels = gpu.kernels::<T>();
                let sums = FoldLayout {
                    count: layout.count,
                    unit: layout.unit,
                    folded: 0,
                    op: u32::from(u16::from(Reduce::Sum)),
                    divisor: 1.0,
                };
                let buffers = [&**self.raw, &**self.raw, &**totals.raw];
                encode_units(gpu, &kernels.fold, buffers, &sums, count, len)?;
                let whole = ScanLayout {
                    count: u32::try_from(count).ok()?,
                    unit: u32::try_from(count.next_multiple_of(ROW)).ok()?,
                    carried: 0,
                };
                let buffers = [&**totals.raw, &**carries.raw, &**totals.raw];
                encode_units(gpu, &gpu.kernels::<f32>().scan, buffers, &whole, 1, count)?;
            }
            let buffers = [&**self.raw, &**output.raw, &**carries.raw];
            encode_units(gpu, &gpu.kernels::<T>().scan, buffers, &layout, count, len)
        })?;
        Some(output)
    }
}

/// The inclusive scan of a sort's digit counts, as [`MetalBuffer::prefix_sum`]
/// computes it, in `u32`.
pub(super) fn scan_counts(counts: &MetalBuffer<u32>) -> Option<MetalBuffer<u32>> {
    let len = counts.len;
    let (unit, count) = units(len);
    let layout = ScanLayout {
        count: u32::try_from(len).ok()?,
        unit: u32::try_from(unit).ok()?,
        carried: 1,
    };
    let whole = ScanLayout {
        count: u32::try_from(count).ok()?,
        unit: u32::try_from(count.next_multiple_of(ROW)).ok()?,
        carried: 0,
    };
    let output = MetalBuffer::<u32>::allocate(len)?;
    let totals = MetalBuffer::<u32>::allocate(count)?;
    let carries = MetalBuffer::<u32>::allocate(count)?;
    with_gpu(|gpu| {
        let buffers = [&**counts.raw, &**totals.raw, &**totals.raw];
        encode_units(gpu, &gpu.sort_total, buffers, &layout, count, len)?;
        let buffers = [&**totals.raw, &**carries.raw, &**totals.raw];
        encode_units(gpu, &gpu.sort_scan, buffers, &whole, 1, count)?;
        let buffers = [&**counts.raw, &**output.raw, &**carries.raw];
        encode_units(gpu, &gpu.sort_scan, buffers, &layout, count, len)
    })?;
    Some(output)
}
