//! Power-of-two Fourier transforms of interleaved complex values.

use std::mem::size_of;
use std::ptr::NonNull;

use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

use super::buffer::MetalBuffer;
use super::device::{Gpu, with_gpu};
use super::sync::{compute, queued};

/// Points one threadgroup transforms at a time; must match `FFT_POINTS`.
const POINTS: usize = 4096;

/// Points each thread holds; must match `FFT_WIDTH`.
const WIDTH: usize = 16;

/// The most bits of the index one pass of several resolves, which leaves a
/// threadgroup at least sixteen neighbouring columns to read and write.
const PASS_BITS: u32 = 8;

/// The layout argument of the `fft_pass` shader, field for field. Lengths are
/// given by their base-two logarithms.
#[repr(C)]
struct FftLayout {
    count: u32,
    radix: u32,
    columns: u32,
    span: u32,
    inverse: u32,
}

/// The logarithm of each pass's radix over `count` points, a power of two.
fn radices(count: usize) -> Vec<u32> {
    let bits = count.trailing_zeros();
    if count <= POINTS {
        return vec![bits];
    }
    let passes = bits.div_ceil(PASS_BITS);
    // As even as they come, the wider ones first.
    (0..passes)
        .map(|pass| bits / passes + u32::from(pass < bits % passes))
        .collect()
}

fn encode_pass(
    gpu: &Gpu,
    input: &MetalBuffer<f32>,
    output: &MetalBuffer<f32>,
    layout: &FftLayout,
) -> Option<()> {
    let encoder = compute(gpu)?;
    encoder.setComputePipelineState(&gpu.fft);
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(&input.raw), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(&output.raw), 0, 1);
        encoder.setBytes_length_atIndex(NonNull::from(layout).cast(), size_of::<FftLayout>(), 2);
    }
    let size = |width| MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    let count = 1usize << layout.count;
    let points = 1usize << (layout.radix + layout.columns);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(
        size(count / points),
        size((points / WIDTH).max(1)),
    );
    queued(gpu, 2 * count)
}

impl MetalBuffer<f32> {
    /// FFT over interleaved complex values, for a power-of-two count of them.
    /// The layout is `[real0, imag0, real1, imag1, ...]`.
    pub fn fft(&self) -> Option<Self> {
        self.fourier_transform(false)
    }

    /// Normalized inverse FFT over interleaved complex values, as
    /// [`fft`](Self::fft).
    pub fn ifft(&self) -> Option<Self> {
        self.fourier_transform(true)
    }

    /// One dispatch up to [`POINTS`] points, and beyond that one for every
    /// [`PASS_BITS`] bits of the length, begun or whole.
    fn fourier_transform(&self, inverse: bool) -> Option<Self> {
        if !self.len.is_multiple_of(2) {
            return None;
        }
        let count = self.len / 2;
        if count <= 1 {
            return self.duplicate();
        }
        // Indices are 32-bit.
        if !count.is_power_of_two() || count > u32::MAX as usize {
            return None;
        }
        let output = Self::allocate(self.len)?;
        let radices = radices(count);
        let scratch = match radices.len() {
            1 => None,
            _ => Some(Self::allocate(self.len)?),
        };
        let mut source = self;
        let mut span = 0;
        for (pass, &radix) in radices.iter().enumerate() {
            // Alternate so that the last pass writes the output.
            let target = match &scratch {
                Some(scratch) if (radices.len() - pass).is_multiple_of(2) => scratch,
                _ => &output,
            };
            let layout = FftLayout {
                count: count.trailing_zeros(),
                radix,
                columns: count.min(POINTS).trailing_zeros() - radix,
                span,
                inverse: u32::from(inverse),
            };
            with_gpu(|gpu| encode_pass(gpu, source, target, &layout))?;
            source = target;
            span += radix;
        }
        Some(output)
    }
}
