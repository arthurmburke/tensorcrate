//! The radix sort: counting, scanning and moving keys a digit at a time.

use std::mem::size_of;
use std::ptr::NonNull;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLSize};

use crate::tensors::SortOrder;

use super::MetalElement;
use super::buffer::MetalBuffer;
use super::device::{Gpu, Pipeline, with_gpu};
use super::fold::scan_counts;
use super::sync::{compute, queued};

/// Keys one threadgroup orders at a time; must match `SORT_BLOCK`.
const BLOCK: usize = 4096;

/// Threads per group; must match `SORT_THREADS`.
const THREADS: usize = 256;

/// Values of a digit; must match `SORT_DIGITS`.
const DIGITS: usize = 256;

/// The kernels for keys of one width.
pub(super) struct SortKernels {
    pub(super) count: Pipeline,
    pub(super) scatter: Pipeline,
    pub(super) small: Pipeline,
}

/// The layout argument of the sort shaders, field for field.
#[repr(C)]
struct SortLayout {
    count: u32,
    blocks: u32,
    shift: u32,
    first: u32,
    last: u32,
    descending: u32,
}

/// Encode one sort kernel over `buffers`, with a threadgroup per block. The
/// layout goes at index 2, after the first two buffers.
fn encode(
    gpu: &Gpu,
    pipeline: &Pipeline,
    buffers: &[&ProtocolObject<dyn MTLBuffer>],
    layout: &SortLayout,
) -> Option<()> {
    let encoder = compute(gpu)?;
    encoder.setComputePipelineState(pipeline);
    unsafe {
        for (index, buffer) in buffers.iter().enumerate() {
            let index = if index < 2 { index } else { index + 1 };
            encoder.setBuffer_offset_atIndex(Some(buffer), 0, index);
        }
        encoder.setBytes_length_atIndex(NonNull::from(layout).cast(), size_of::<SortLayout>(), 2);
    }
    let size = |width| MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(size(layout.blocks as usize), size(THREADS));
    queued(gpu, layout.count as usize)
}

impl<T: MetalElement> MetalBuffer<T> {
    /// Sort the elements in IEEE total order, staying on the device.
    ///
    /// A stable radix sort of eight-bit digits, so four passes for `f32` and
    /// two for the 16-bit types, whatever the length. It sorts monotone integer
    /// keys rather than the floats themselves, which is what makes the result
    /// identical to a CPU total-order sort (`f32::total_cmp`, or the 16-bit
    /// types' own) rather than merely similar: NaNs and `−0.0` land where the
    /// total order puts them.
    pub fn sort(&self, order: SortOrder) -> Option<Self> {
        let output = Self::allocate(self.len)?;
        if self.len == 0 {
            return Some(output);
        }
        let blocks = self.len.div_ceil(BLOCK);
        let layout = |shift, first, last| {
            Some(SortLayout {
                count: u32::try_from(self.len).ok()?,
                blocks: u32::try_from(blocks).ok()?,
                shift,
                first: u32::from(first),
                last: u32::from(last),
                descending: u32::from(order == SortOrder::Descending),
            })
        };
        if blocks == 1 {
            with_gpu(|gpu| {
                let buffers = [&**self.raw, &**output.raw];
                encode(
                    gpu,
                    &gpu.sort::<T>().small,
                    &buffers,
                    &layout(0, true, true)?,
                )
            })?;
            return Some(output);
        }

        // An even number of passes, so alternating between a scratch buffer
        // and the output leaves the result in the output.
        let scratch = Self::allocate(self.len)?;
        let passes = size_of::<T>() as u32;
        let table = blocks.checked_mul(DIGITS)?;
        let mut source = self;
        for pass in 0..passes {
            let target = if pass % 2 == 0 { &scratch } else { &output };
            let layout = layout(8 * pass, pass == 0, pass + 1 == passes)?;
            let counts = MetalBuffer::<u32>::allocate(table)?;
            with_gpu(|gpu| {
                let buffers = [&**source.raw, &**counts.raw];
                encode(gpu, &gpu.sort::<T>().count, &buffers, &layout)
            })?;
            let ends = scan_counts(&counts)?;
            with_gpu(|gpu| {
                let buffers = [&**source.raw, &**ends.raw, &**target.raw];
                encode(gpu, &gpu.sort::<T>().scatter, &buffers, &layout)
            })?;
            source = target;
        }
        Some(output)
    }
}
