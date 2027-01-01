//! The host tile interpreter.

use std::ops::Range;

use half::{bf16, f16};

use super::convert::{convert, convert_into, same, same_mut};
use super::kernel;
use super::operand::{Element, Fresh, Fusable, Sink, Source};
use super::program::{DType, Instr, Program, REGISTERS, Reg};
use super::rows::axis_sum;
use super::unfused::scalar_binary;
use super::view::Output;
use super::view::{Place, Space};
use crate::numbers::Real;
use crate::parallel::Shared;
use crate::tensors::{Analytic, Axis, Backend, BinaryOp, Host, Matrix, Vector};

/// The fewest elements per tile. Sixteen registers of this many `f32`s plus a
/// spare fill 68 KB, which stays in an Apple-silicon L1 and a typical x86 L2.
pub(super) const TILE: usize = 1024;

/// The most elements per tile.
pub(super) const MAX_TILE: usize = 16 * 1024;

/// The scratch a tile's registers may fill. A program with few registers gets
/// longer tiles inside this budget, which spreads the per-tile cost of
/// interpreting — a dozen nanoseconds — over more elements: a one-operation
/// program over a long tensor otherwise pays it often enough to show.
pub(super) const TILE_BYTES: usize = 64 * 1024;

thread_local! {
    /// The interpreter's register tiles, kept between programs so that a small
    /// one does not pay for allocating and zeroing them every time.
    static SCRATCH: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` over `len` scratch elements of `T`. Their values are whatever the
/// last program left — every bit pattern is a valid float, and the interpreter
/// writes a tile before it reads it.
pub(super) fn with_scratch<T: Real, R>(len: usize, f: impl FnOnce(&mut [T]) -> R) -> R {
    assert!(size_of::<T>() <= 8 && align_of::<T>() <= 8 && 8 % size_of::<T>() == 0);
    let words = (len * size_of::<T>()).div_ceil(8);
    let cast = |words: &mut [u64]| {
        // SAFETY: `T` is a float of at most eight bytes dividing eight, so the
        // words hold `len` of them, suitably aligned, and any bits are valid.
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<T>(), len) }
    };
    SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut words_held) => {
            if words_held.len() < words {
                words_held.resize(words, 0);
            }
            f(cast(&mut words_held[..words]))
        }
        // Re-entered — a kernel that runs a program of its own — so use a
        // scratch of this call's own.
        Err(_) => f(cast(&mut vec![0u64; words])),
    })
}

/// Elements per tile for `physical` register tiles of `T`.
pub(super) fn tile_len<T>(physical: usize, len: usize) -> usize {
    let budget = TILE_BYTES / (physical * size_of::<T>()).max(1);
    let tile = budget.clamp(TILE, MAX_TILE) / 64 * 64;
    tile.min(len.max(1))
}

/// A typed input slice.
#[doc(hidden)]
pub enum Slice<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
    Bf16(&'a [bf16]),
    F64(&'a [f64]),
}

/// A typed output slice.
#[doc(hidden)]
pub enum SliceMut<'a> {
    F32(&'a mut [f32]),
    F16(&'a mut [f16]),
    Bf16(&'a mut [bf16]),
    F64(&'a mut [f64]),
}

impl Slice<'_> {
    /// The values, if they are already `T`s.
    fn typed<T: 'static>(&self) -> Option<&[T]> {
        match self {
            Slice::F32(values) => same(values),
            Slice::F16(values) => same(values),
            Slice::Bf16(values) => same(values),
            Slice::F64(values) => same(values),
        }
    }

    pub(super) fn widen<T: Real>(&self) -> Vec<T> {
        match self {
            Slice::F32(values) => convert(values),
            Slice::F16(values) => convert(values),
            Slice::Bf16(values) => convert(values),
            Slice::F64(values) => convert(values),
        }
    }

    /// Convert `out.len()` contiguous elements from `start` into `out`.
    fn copy_into<T: Real>(&self, start: usize, out: &mut [T]) {
        let end = start + out.len();
        match self {
            Slice::F32(values) => convert_into(&values[start..end], out),
            Slice::F16(values) => convert_into(&values[start..end], out),
            Slice::Bf16(values) => convert_into(&values[start..end], out),
            Slice::F64(values) => convert_into(&values[start..end], out),
        }
    }

    /// Convert `out.len()` elements of a `cols`-wide space from flat index
    /// `start`, each read from this storage where `place` says, into `out`.
    ///
    /// A run of the space within one row reads storage a fixed step apart: a
    /// step of one is a contiguous run, copied as one; zero, one value
    /// repeated — a column broadcast; anything else, a strided walk. So no
    /// element pays more than an addition to find.
    fn gather<T: Real>(&self, start: usize, cols: usize, place: Place, out: &mut [T]) {
        match self {
            Slice::F32(values) => gather_from(values, start, cols, place, out),
            Slice::F16(values) => gather_from(values, start, cols, place, out),
            Slice::Bf16(values) => gather_from(values, start, cols, place, out),
            Slice::F64(values) => gather_from(values, start, cols, place, out),
        }
    }

    /// The elements the storage holds.
    fn len(&self) -> usize {
        match self {
            Slice::F32(values) => values.len(),
            Slice::F16(values) => values.len(),
            Slice::Bf16(values) => values.len(),
            Slice::F64(values) => values.len(),
        }
    }
}

/// [`Slice::gather`] from storage of one type.
fn gather_from<U: Real, T: Real>(
    values: &[U],
    start: usize,
    cols: usize,
    place: Place,
    out: &mut [T],
) {
    if place.in_order(cols) {
        let first = place.offset + start;
        return convert_into(&values[first..first + out.len()], out);
    }
    if place.col > 1
        && let Some(out) = same_mut::<T, U>(out)
    {
        return gather_strided(values, start, cols, place, out);
    }
    let mut offset = 0;
    while offset < out.len() {
        let (row, col) = ((start + offset) / cols, (start + offset) % cols);
        let run = (cols - col).min(out.len() - offset);
        let segment = &mut out[offset..offset + run];
        let first = place.at(row, col);
        match place.col {
            1 => convert_into(&values[first..first + run], segment),
            0 => segment.fill(T::from_f64(values[first].into_f64())),
            step => {
                // Collect a block in its own type, then convert it as one.
                const BLOCK: usize = 64;
                let mut block = [U::zero(); BLOCK];
                let mut first = first;
                for segment in segment.chunks_mut(BLOCK) {
                    let block = &mut block[..segment.len()];
                    for (slot, &x) in block.iter_mut().zip(values[first..].iter().step_by(step)) {
                        *slot = x;
                    }
                    convert_into(block, segment);
                    first += segment.len() * step;
                }
            }
        }
        offset += run;
    }
}

/// [`gather_from`] for rows that step through storage — a transposed operand —
/// without a conversion.
///
/// Neighbouring rows usually lie side by side in storage, so the rows of a tile
/// are read a few columns at a time: each cache line gives every row its
/// element before the walk leaves it.
fn gather_strided<T: Real>(values: &[T], start: usize, cols: usize, place: Place, out: &mut [T]) {
    /// Columns read together, few enough for their lines to share a cache set.
    const BLOCK: usize = 8;
    let step = place.col;
    let walk = |row: usize, columns: Range<usize>, out: &mut [T]| {
        if columns.is_empty() {
            return;
        }
        let values = &values[place.at(row, columns.start)..];
        assert!((columns.len() - 1) * step < values.len());
        for (k, slot) in out[..columns.len()].iter_mut().enumerate() {
            // SAFETY: `k * step` is at most the index just checked.
            *slot = unsafe { *values.get_unchecked(k * step) };
        }
    };
    let (first, col) = (start / cols, start % cols);
    // Up to the first whole row, the whole rows, and what is left.
    let head = if col == 0 {
        0
    } else {
        (cols - col).min(out.len())
    };
    let (head, body) = out.split_at_mut(head);
    walk(first, col..col + head.len(), head);
    let first = first + usize::from(col != 0);
    let rows = body.len() / cols;
    let (body, tail) = body.split_at_mut(rows * cols);
    for (band, body) in body.chunks_mut(BLOCK * cols).enumerate() {
        let first = first + band * BLOCK;
        let rows = body.len() / cols;
        let done = transpose_band(values, first, cols, place, body);
        let block = if rows == 1 { cols } else { BLOCK };
        for start in (done..cols).step_by(block) {
            let columns = start..(start + block).min(cols);
            for (k, row) in body.chunks_exact_mut(cols).enumerate() {
                walk(first + k, columns.clone(), &mut row[columns.clone()]);
            }
        }
    }
    walk(first + rows, 0..tail.len(), tail);
}

/// Gather the leading columns of the rows from `first` on that fill `out` as
/// transposed blocks, returning how many: none unless the build has a kernel for
/// `T`, and there are eight rows side by side in storage.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn transpose_band<T: Real>(
    values: &[T],
    first: usize,
    cols: usize,
    place: Place,
    out: &mut [T],
) -> usize {
    use crate::simd::transpose_f32::{BLOCK, eight_rows};
    let from = place.at(first, 0);
    if out.len() != BLOCK * cols || (1..BLOCK).any(|k| place.at(first + k, 0) != from + k) {
        return 0;
    }
    match (same::<T, f32>(&values[from..]), same_mut::<T, f32>(out)) {
        (Some(values), Some(out)) => eight_rows(values, place.col, cols, out),
        _ => 0,
    }
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
fn transpose_band<T: Real>(_: &[T], _: usize, _: usize, _: Place, _: &mut [T]) -> usize {
    0
}

impl SliceMut<'_> {
    /// The values, if they are `T`s.
    fn typed<T: 'static>(&mut self) -> Option<&mut [T]> {
        match self {
            SliceMut::F32(values) => same_mut(values),
            SliceMut::F16(values) => same_mut(values),
            SliceMut::Bf16(values) => same_mut(values),
            SliceMut::F64(values) => same_mut(values),
        }
    }

    fn view(&self) -> Slice<'_> {
        match self {
            SliceMut::F32(values) => Slice::F32(values),
            SliceMut::F16(values) => Slice::F16(values),
            SliceMut::Bf16(values) => Slice::Bf16(values),
            SliceMut::F64(values) => Slice::F64(values),
        }
    }

    /// Convert `values` into this output from `start`.
    fn scatter<T: Real>(&mut self, start: usize, values: &[T]) {
        let end = start + values.len();
        match self {
            SliceMut::F32(out) => convert_into(values, &mut out[start..end]),
            SliceMut::F16(out) => convert_into(values, &mut out[start..end]),
            SliceMut::Bf16(out) => convert_into(values, &mut out[start..end]),
            SliceMut::F64(out) => convert_into(values, &mut out[start..end]),
        }
    }

    fn fill<T: Real>(&mut self, start: usize, len: usize, value: T) {
        let end = start + len;
        match self {
            SliceMut::F32(out) => out[start..end].fill(f32::from_f64(value.into_f64())),
            SliceMut::F16(out) => out[start..end].fill(f16::from_f64(value.into_f64())),
            SliceMut::Bf16(out) => out[start..end].fill(bf16::from_f64(value.into_f64())),
            SliceMut::F64(out) => out[start..end].fill(value.into_f64()),
        }
    }
}

/// An output's storage, for threads that each write a disjoint window of it.
#[derive(Clone, Copy)]
pub(super) enum Window {
    F32(Shared<f32>),
    F16(Shared<f16>),
    Bf16(Shared<bf16>),
    F64(Shared<f64>),
}

impl SliceMut<'_> {
    fn window(&mut self) -> Window {
        match self {
            SliceMut::F32(values) => Window::F32(Shared(values.as_mut_ptr())),
            SliceMut::F16(values) => Window::F16(Shared(values.as_mut_ptr())),
            SliceMut::Bf16(values) => Window::Bf16(Shared(values.as_mut_ptr())),
            SliceMut::F64(values) => Window::F64(Shared(values.as_mut_ptr())),
        }
    }
}

impl Window {
    /// The elements `range` of the output.
    ///
    /// # Safety
    ///
    /// `range` lies within the output, which outlives the slice, and no other
    /// slice of those elements is in use.
    unsafe fn slice<'a>(self, range: Range<usize>) -> SliceMut<'a> {
        let len = range.len();
        unsafe {
            match self {
                Window::F32(base) => {
                    SliceMut::F32(std::slice::from_raw_parts_mut(base.at(range.start), len))
                }
                Window::F16(base) => {
                    SliceMut::F16(std::slice::from_raw_parts_mut(base.at(range.start), len))
                }
                Window::Bf16(base) => {
                    SliceMut::Bf16(std::slice::from_raw_parts_mut(base.at(range.start), len))
                }
                Window::F64(base) => {
                    SliceMut::F64(std::slice::from_raw_parts_mut(base.at(range.start), len))
                }
            }
        }
    }
}

/// Allocate a program's fresh outputs.
pub(super) fn allocate<T>(program: &Program<T>, len: usize) -> Vec<Owned> {
    program.outputs[program.updated..]
        .iter()
        .map(|dtype| match dtype {
            DType::F32 => Owned::F32(vec![0.0; len]),
            DType::F16 => Owned::F16(vec![f16::ZERO; len]),
            DType::Bf16 => Owned::Bf16(vec![bf16::ZERO; len]),
            DType::F64 => Owned::F64(vec![0.0; len]),
        })
        .collect()
}

pub(super) enum Owned {
    F32(Vec<f32>),
    F16(Vec<f16>),
    Bf16(Vec<bf16>),
    F64(Vec<f64>),
}

impl Owned {
    fn slice(&mut self) -> SliceMut<'_> {
        match self {
            Owned::F32(values) => SliceMut::F32(values),
            Owned::F16(values) => SliceMut::F16(values),
            Owned::Bf16(values) => SliceMut::Bf16(values),
            Owned::F64(values) => SliceMut::F64(values),
        }
    }

    fn store<B: Backend>(self) -> Fresh<B> {
        match self {
            Owned::F32(values) => Fresh::F32(B::from_vec(values)),
            Owned::F16(values) => Fresh::F16(B::from_vec(values)),
            Owned::Bf16(values) => Fresh::Bf16(B::from_vec(values)),
            Owned::F64(values) => Fresh::F64(B::from_vec(values)),
        }
    }
}

/// Run a program on the CPU, over the backend's storage, reading it in place.
/// This is the [`Host`] implementation.
pub(crate) fn interpret_on<B: Backend, T: Real>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, B>],
    updated: &mut [Sink<'_, B>],
) -> Vec<Fresh<B>> {
    let mut fresh = allocate(program, space.len());
    {
        let inputs: Vec<Slice<'_>> = inputs.iter().map(Source::slice).collect();
        let mut outputs: Vec<SliceMut<'_>> = updated.iter_mut().map(Sink::slice).collect();
        outputs.extend(fresh.iter_mut().map(Owned::slice));
        // A lone operation reads its operands whole, so each must be read in
        // order from its start.
        let ordered = space
            .places
            .iter()
            .all(|place| place.offset == 0 && place.in_order(space.shape.1));
        if !ordered || !single_operation(program, &inputs, &mut outputs) {
            interpret(program, space, &inputs, &mut outputs);
        }
    }
    fresh.into_iter().map(Owned::store).collect()
}

/// Run a program of one operation on fresh operands of its own type — a lone
/// activation such as `max(x, 0)` — as the kernel that operation is unfused,
/// over the whole tensor at once, which is what the interpreter would run tile
/// by tile. Whether it did.
///
/// The interpreter's setup and its per-tile dispatch are small, but so is the
/// operation, and on a short tensor they would show.
#[cfg(not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))))]
pub(super) fn single_operation<T: Real>(
    _program: &Program<T>,
    _inputs: &[Slice<'_>],
    _outputs: &mut [SliceMut<'_>],
) -> bool {
    // Without the SIMD tier the interpreter's kernels are the scalar loops,
    // and there is nothing faster to hand the operation to.
    false
}

#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(super) fn single_operation<T: Real>(
    program: &Program<T>,
    inputs: &[Slice<'_>],
    outputs: &mut [SliceMut<'_>],
) -> bool {
    use crate::tensors::simd_dispatch as direct;
    if program.updated != 0 || outputs.len() != 1 || inputs.len() > 2 {
        return false;
    }
    let Some(out) = outputs[0].typed::<T>() else {
        return false;
    };
    let operand = |slot: u8| {
        inputs
            .get(usize::from(slot))
            .and_then(|input| input.typed::<T>())
    };
    match program.code[..] {
        [
            Instr::Load { dst: x, input, .. },
            Instr::Unary { dst, op, a },
            Instr::Store { src, output: 0 },
        ] if a == x && src == dst => {
            let Some(values) = operand(input) else {
                return false;
            };
            crate::vmath::unary_parallel(op, values, out);
            true
        }
        [
            Instr::Load { dst: x, input, .. },
            Instr::Const { dst: c, value },
            ref operation,
            Instr::Store { src, output: 0 },
        ] if x != c && operation.dst() == Some(src) => {
            let Some(values) = operand(input) else {
                return false;
            };
            match *operation {
                Instr::Binary { op, a, b, .. } if (a, b) == (x, c) || (a, b) == (c, x) => {
                    direct::broadcast_into(values, value, op, a == c, out)
                }
                Instr::Cmp { op, a, b, .. } if (a, b) == (x, c) || (a, b) == (c, x) => {
                    direct::compare_scalar_into(values, value, op, a == c, out)
                }
                _ => false,
            }
        }
        [
            Instr::Load {
                dst: x,
                input: first,
                ..
            },
            Instr::Load {
                dst: y,
                input: second,
                ..
            },
            ref operation,
            Instr::Store { src, output: 0 },
        ] if x != y && operation.dst() == Some(src) => {
            let (Some(xs), Some(ys)) = (operand(first), operand(second)) else {
                return false;
            };
            match *operation {
                Instr::Binary { op, a, b, .. } if (a, b) == (x, y) => {
                    direct::elementwise_into(xs, ys, op, out)
                }
                Instr::Binary { op, a, b, .. } if (a, b) == (y, x) => {
                    direct::elementwise_into(ys, xs, op, out)
                }
                Instr::Cmp { op, a, b, .. } if (a, b) == (x, y) => {
                    direct::compare_into(xs, ys, op, out)
                }
                Instr::Cmp { op, a, b, .. } if (a, b) == (y, x) => {
                    direct::compare_into(ys, xs, op, out)
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// The tile interpreter.
///
/// The space is walked in tiles of [`TILE`] elements or more ([`tile_len`]). Within a tile each
/// instruction runs the same vectorized kernel its unfused counterpart would,
/// over tile-sized register slices that stay in cache, so the interpretation
/// cost — one dispatch per instruction per tile — is spread over a thousand
/// elements. Constants never fill a register: an operation with one becomes the
/// scalar-broadcast kernel, exactly as in unfused code.
///
/// Registers avoid copies where they can (see [`Plan`]): a load of an input
/// already in the program's type reads the input where it lies, and an
/// operation whose result is only stored writes it straight into the output.
/// A one-operation program is then one pass over memory, like the kernel it
/// replaces, rather than a copy in, the operation, and a copy out.
///
/// `outputs` holds the in-place tensors first; loads of the last
/// `program.updated()` input slots read them.
pub(super) fn interpret<T: Real>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Slice<'_>],
    outputs: &mut [SliceMut<'_>],
) {
    let plan = Plan::new(program, space, inputs, outputs);
    interpret_range(program, space.shape, inputs, outputs, &plan, 0..space.len());
}

/// [`interpret`] over the elements `range` of the space, whose results fill
/// `outputs` from their start.
fn interpret_range<T: Real>(
    program: &Program<T>,
    shape: (usize, usize),
    inputs: &[Slice<'_>],
    outputs: &mut [SliceMut<'_>],
    plan: &Plan,
    range: Range<usize>,
) {
    let len = range.len();
    // One physical tile per register, plus a spare that receives each result
    // so an instruction may overwrite one of its own operands.
    let physical = program.registers + 1;
    let tile_len = plan
        .tile_len(tile_len::<T>(physical, len), shape.1)
        .min(len.max(1));
    let grain = parallel_grain(program, tile_len);
    if len < 2 * grain || crate::parallel::threads() <= 1 || !crate::parallel::plain_float::<T>() {
        with_scratch::<T, _>(physical * tile_len, |scratch| {
            run_tiles(
                program, shape, inputs, outputs, plan, scratch, tile_len, range,
            )
        });
        return;
    }
    // Every element is computed from the same element of each input — or a
    // broadcast of one, which is only read — and written to the same element
    // of each output, so ranges of tiles can run on separate threads. The
    // tensors updated in place are loaded without a remap, so a range reads
    // only its own window of them.
    let windows: Vec<Window> = outputs.iter_mut().map(SliceMut::window).collect();
    // SAFETY: `T` is a plain float; each range writes only its own window of
    // each output; the program, plan and inputs are only read.
    unsafe {
        crate::parallel::for_ranges_unchecked(len, grain, tile_len, |part| {
            let mut outputs: Vec<SliceMut<'_>> = windows
                .iter()
                .map(|window| window.slice(part.clone()))
                .collect();
            let part = range.start + part.start..range.start + part.end;
            with_scratch::<T, _>(physical * tile_len, |scratch| {
                run_tiles(
                    program,
                    shape,
                    inputs,
                    &mut outputs,
                    plan,
                    scratch,
                    tile_len,
                    part,
                )
            });
        });
    }
}

/// Element-instructions worth giving a thread of their own.
pub(super) const PARALLEL_WORK: usize = 64 * 1024;

/// The fewest elements worth giving a thread however costly each is: a
/// shorter tensor is likely still in the calling core's cache, and splitting
/// it would only move it to other cores.
pub(super) const PARALLEL_ELEMENTS: usize = 8 * 1024;

/// The fewest elements of `program` worth giving a thread: a whole number of
/// tiles, more of them the cheaper each element is.
pub(super) fn parallel_grain<T>(program: &Program<T>, tile_len: usize) -> usize {
    let per_element: usize = program
        .code
        .iter()
        .map(|instr| match instr {
            Instr::Const { .. } => 0,
            Instr::Unary { op, .. } if *op != Analytic::Sqrt => 8,
            Instr::Binary {
                op: BinaryOp::Div | BinaryOp::Rem,
                ..
            } => 2,
            _ => 1,
        })
        .sum();
    let elements = (PARALLEL_WORK / per_element.max(1)).max(PARALLEL_ELEMENTS);
    elements.div_ceil(tile_len).max(1) * tile_len
}

/// The tile loop of [`interpret`] over the elements `range` of the space, with
/// `scratch` holding one `tile_len` tile per physical register. `outputs` are the windows `range` of the
/// program's outputs.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_tiles<T: Real>(
    program: &Program<T>,
    shape: (usize, usize),
    inputs: &[Slice<'_>],
    outputs: &mut [SliceMut<'_>],
    plan: &Plan,
    scratch: &mut [T],
    tile_len: usize,
    range: Range<usize>,
) {
    let fresh_inputs = program.fresh_inputs();
    let physical = program.registers + 1;
    let mut map: [usize; REGISTERS] = std::array::from_fn(|reg| reg.min(physical - 1));
    let mut spare = physical - 1;
    let mut constant: [Option<T>; REGISTERS] = [None; REGISTERS];
    // A register whose value lies outside scratch — in an input it was loaded
    // from, or an output it was written to — for the current tile. Its own
    // tile in `map` is then unused, and comes back into play when it is next
    // written through the spare.
    let mut outside: [Option<*const T>; REGISTERS] = [None; REGISTERS];

    let mut start = range.start;
    while start < range.end {
        let n = tile_len.min(range.end - start);
        // Where the tile lies in the windows of the outputs.
        let local = start - range.start;
        // The tiles are disjoint `n`-long windows of `scratch`.
        let base = scratch.as_mut_ptr();
        let tile = |physical: usize| unsafe { base.add(physical * tile_len) };
        // SAFETY (for every `view`): a register's value is `n` elements, in its
        // own scratch tile or in the window `[start, start + n)` of an input or
        // output, and no instruction writes the memory it reads.
        let place = |reg: Reg, outside: &[Option<*const T>; REGISTERS], map: &[usize]| {
            outside[reg as usize].unwrap_or_else(|| tile(map[reg as usize]).cast_const())
        };

        for (index, instr) in program.code.iter().enumerate() {
            // Where a computed result goes: its output, if the plan sends it
            // there, and otherwise the spare tile.
            let target = |outputs: &mut [SliceMut<'_>]| -> (*mut T, bool) {
                match plan.direct[index] {
                    Some(output) => {
                        let values = outputs[output].typed::<T>().expect("planned");
                        (unsafe { values.as_mut_ptr().add(local) }, true)
                    }
                    None => (tile(spare), false),
                }
            };
            match *instr {
                Instr::Load { dst, input, .. } => {
                    let slot = usize::from(input);
                    let place = plan.places[index];
                    constant[dst as usize] = None;
                    if plan.alias[index] {
                        let values = inputs[slot].typed::<T>().expect("planned");
                        // SAFETY: the plan checked that the space's elements
                        // lie within the input, in order from `place.offset`.
                        outside[dst as usize] =
                            Some(unsafe { values.as_ptr().add(place.offset + start) });
                        continue;
                    }
                    outside[dst as usize] = None;
                    // SAFETY: a register's tile is a distinct window of scratch.
                    let out = unsafe { std::slice::from_raw_parts_mut(tile(map[dst as usize]), n) };
                    if slot < fresh_inputs {
                        inputs[slot].gather(start, shape.1, place, out);
                    } else {
                        // An updated tensor, read in order from its window.
                        outputs[slot - fresh_inputs].view().copy_into(local, out);
                    }
                }
                Instr::Const { dst, value } => {
                    constant[dst as usize] = Some(value);
                    outside[dst as usize] = None;
                }
                Instr::Binary { dst, op, a, b } => {
                    let result = match (constant[a as usize], constant[b as usize]) {
                        (Some(a), Some(b)) => Ok(scalar_binary(op, a, b)),
                        (ca, cb) => {
                            let (out, direct) = target(outputs);
                            // SAFETY: the target is the spare tile, which no
                            // register maps, or an output no register reads
                            // yet, so it cannot overlap an operand.
                            let out = unsafe { std::slice::from_raw_parts_mut(out, n) };
                            let view = |reg: Reg| unsafe {
                                std::slice::from_raw_parts(place(reg, &outside, &map), n)
                            };
                            match (ca, cb) {
                                (None, Some(b)) => kernel::broadcast(view(a), b, op, false, out),
                                (Some(a), None) => kernel::broadcast(view(b), a, op, true, out),
                                _ => kernel::elementwise(view(a), view(b), op, out),
                            }
                            Err(direct.then_some(out.as_ptr()))
                        }
                    };
                    commit(
                        dst,
                        result,
                        &mut map,
                        &mut spare,
                        &mut constant,
                        &mut outside,
                    );
                }
                Instr::Unary { dst, op, a } => {
                    let result = match constant[a as usize] {
                        Some(a) => Ok(op.value(a)),
                        None => {
                            let (out, direct) = target(outputs);
                            let out = unsafe { std::slice::from_raw_parts_mut(out, n) };
                            let a =
                                unsafe { std::slice::from_raw_parts(place(a, &outside, &map), n) };
                            kernel::unary(a, op, out);
                            Err(direct.then_some(out.as_ptr()))
                        }
                    };
                    commit(
                        dst,
                        result,
                        &mut map,
                        &mut spare,
                        &mut constant,
                        &mut outside,
                    );
                }
                Instr::Cmp { dst, op, a, b } => {
                    let result = match (constant[a as usize], constant[b as usize]) {
                        (Some(a), Some(b)) => Ok(op.value(a, b)),
                        (ca, cb) => {
                            let (out, direct) = target(outputs);
                            let out = unsafe { std::slice::from_raw_parts_mut(out, n) };
                            let view = |reg: Reg| unsafe {
                                std::slice::from_raw_parts(place(reg, &outside, &map), n)
                            };
                            match (ca, cb) {
                                (None, Some(b)) => {
                                    kernel::compare_scalar(view(a), b, op, false, out)
                                }
                                (Some(a), None) => {
                                    kernel::compare_scalar(view(b), a, op, true, out)
                                }
                                _ => kernel::compare(view(a), view(b), op, out),
                            }
                            Err(direct.then_some(out.as_ptr()))
                        }
                    };
                    commit(
                        dst,
                        result,
                        &mut map,
                        &mut spare,
                        &mut constant,
                        &mut outside,
                    );
                }
                Instr::Store { src, output } => {
                    let output = &mut outputs[usize::from(output)];
                    match constant[src as usize] {
                        Some(value) => output.fill(local, n, value),
                        None => {
                            let from = place(src, &outside, &map);
                            // Already there if the plan wrote it in place.
                            let there = output.typed::<T>().is_some_and(|values| {
                                std::ptr::eq(from, unsafe { values.as_ptr().add(local) })
                            });
                            if !there {
                                let values = unsafe { std::slice::from_raw_parts(from, n) };
                                output.scatter(local, values);
                            }
                        }
                    }
                }
            }
        }
        start += n;
    }
}

/// Which copies the tile interpreter can skip for one program over one set of
/// operands. Both are decided per instruction, once, before any tile runs.
pub(super) struct Plan {
    /// Where each load reads its input (see [`Place`]); the default for every
    /// other instruction.
    places: Vec<Place>,
    /// A load reads its input in place: the input is already of the program's
    /// type, the space's elements lie in it in order, and it is not one
    /// updated in place (whose memory an earlier tile's stores may have been
    /// written to).
    alias: Vec<bool>,
    /// A computed result is written straight into this output: the output is
    /// of the program's type, the result is what a later store sends there, and
    /// — for a tensor updated in place — nothing loads that tensor afterwards.
    direct: Vec<Option<usize>>,
}

impl Plan {
    fn new<T: Real>(
        program: &Program<T>,
        space: &Space,
        inputs: &[Slice<'_>],
        outputs: &mut [SliceMut<'_>],
    ) -> Self {
        let shape = space.shape;
        let code = &program.code;
        let fresh_inputs = program.fresh_inputs();
        let places: Vec<Place> = code
            .iter()
            .map(|instr| match *instr {
                Instr::Load { input, remap, .. } if usize::from(input) < fresh_inputs => {
                    let slot = usize::from(input);
                    let place = space.places[program.load_index(input, remap)];
                    assert!(
                        shape.0 * shape.1 == 0 || place.end(shape) <= inputs[slot].len(),
                        "fused program: input {slot} is read past its storage"
                    );
                    place
                }
                _ => Place::default(),
            })
            .collect();
        let alias = code
            .iter()
            .zip(&places)
            .map(|(instr, place)| match *instr {
                Instr::Load { input, .. } => {
                    let slot = usize::from(input);
                    slot < fresh_inputs
                        && place.in_order(shape.1)
                        && inputs[slot].typed::<T>().is_some()
                }
                _ => false,
            })
            .collect();

        let mut direct = vec![None; code.len()];
        let mut taken = vec![false; outputs.len()];
        for (store, instr) in code.iter().enumerate() {
            let Instr::Store { src, output } = *instr else {
                continue;
            };
            let output = usize::from(output);
            // The instruction whose value the store reads.
            let Some(source) = (0..store).rev().find(|&k| code[k].dst() == Some(src)) else {
                continue;
            };
            let computed = matches!(
                code[source],
                Instr::Binary { .. } | Instr::Unary { .. } | Instr::Cmp { .. }
            );
            let reloaded = output < program.updated
                && code[source..].iter().any(|instr| {
                    matches!(*instr, Instr::Load { input, .. }
                        if usize::from(input) == fresh_inputs + output)
                });
            if computed
                && !reloaded
                && !taken[output]
                && direct[source].is_none()
                && outputs[output].typed::<T>().is_some()
            {
                direct[source] = Some(output);
                taken[output] = true;
            }
        }
        Plan {
            places,
            alias,
            direct,
        }
    }
}

impl Plan {
    /// Elements per tile given `tile`, the length that suits the registers.
    ///
    /// A load that steps through storage along a row reads a cache line per
    /// element, and the rows next to it want the rest of those lines. So its
    /// tiles are bands of whole rows, at least eight where that is not too long.
    fn tile_len(&self, tile: usize, cols: usize) -> usize {
        const ROWS: usize = 8;
        let band = ROWS * cols;
        if band == 0 || band > MAX_TILE || self.places.iter().all(|place| place.col <= 1) {
            return tile;
        }
        (tile / band).max(1) * band
    }
}

/// Retire an instruction's result: a constant (`Ok`), or a tensor (`Err`) —
/// written either into the spare tile, which becomes `dst`'s tile while `dst`'s
/// old one becomes the spare, or, when the plan sent it there, into an output,
/// where `dst` then reads it.
pub(super) fn commit<T: Real>(
    dst: Reg,
    result: Result<T, Option<*const T>>,
    map: &mut [usize; REGISTERS],
    spare: &mut usize,
    constant: &mut [Option<T>; REGISTERS],
    outside: &mut [Option<*const T>; REGISTERS],
) {
    let dst = dst as usize;
    match result {
        Ok(value) => {
            constant[dst] = Some(value);
            outside[dst] = None;
        }
        Err(written) => {
            if written.is_none() {
                std::mem::swap(&mut map[dst], spare);
            }
            outside[dst] = written;
            constant[dst] = None;
        }
    }
}

/// `product` as input 0, then `inputs`.
pub(super) fn with_product<'a, T: Element, B: Backend>(
    product: &'a Matrix<T, B>,
    inputs: &'a [Source<'_, B>],
) -> Vec<Source<'a, B>> {
    let mut sources = Vec::with_capacity(inputs.len() + 1);
    sources.push(product.source());
    sources.extend(inputs.iter().map(Source::reborrow));
    sources
}

/// The [`Host`] entry point for [`Kernels::matmul_epilogue`]: the product,
/// then the interpreter over it — the unfused computation, without counting
/// two kernels.
pub(crate) fn host_matmul<T: Element>(
    program: &Program<T>,
    space: &Space,
    a: &Matrix<T, Host>,
    b: &Matrix<T, Host>,
    inputs: &[Source<'_, Host>],
) -> Vec<Fresh<Host>> {
    let product = a.matmul(b);
    let sources = with_product(&product, inputs);
    interpret_on(program, space, &sources, &mut [])
}

/// The [`Host`] entry point for [`Kernels::fused`].
pub(crate) fn host<T: Real>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, Host>],
    updated: &mut [Sink<'_, Host>],
) -> Vec<Fresh<Host>> {
    interpret_on(program, space, inputs, updated)
}

/// The [`Host`] entry point for [`Kernels::fused_sum`].
///
/// The output is computed a band of rows at a time and summed while it is still
/// in cache, so it is never stored whole. The bands go through the kernels
/// [`axis_sum`] runs, in the same order, so the totals are the same bit for bit.
pub(crate) fn host_sum<T: Element>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, Host>],
    axis: Axis,
) -> Vector<T, Host> {
    let (rows, cols) = space.shape;
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    if crate::tensors::simd_dispatch::sums_in_bands::<T>(rows, cols) {
        let inputs: Vec<Slice<'_>> = inputs.iter().map(Source::slice).collect();
        return match axis {
            Axis::Rows => banded_row_sums(program, space, &inputs),
            Axis::Columns => banded_column_sums(program, space, &inputs),
        };
    }
    let data = interpret_on(program, space, inputs, &mut []).remove(0);
    axis_sum(Output::new(&[rows, cols], data).into_matrix::<T>(), axis)
}

/// Elements of a fused sum one thread computes before summing them.
#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
const BAND: usize = 16 * 1024;

/// Values of an element type as a program output.
#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn output_of<T: Element>(values: &mut [T]) -> SliceMut<'_> {
    match T::DTYPE {
        DType::F32 => SliceMut::F32(same_mut(values).expect("f32")),
        DType::F16 => SliceMut::F16(same_mut(values).expect("f16")),
        DType::Bf16 => SliceMut::Bf16(same_mut(values).expect("bf16")),
        DType::F64 => SliceMut::F64(same_mut(values).expect("f64")),
    }
}

/// Each row's sum: every thread computes and sums bands of its own.
#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn banded_row_sums<T: Element>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Slice<'_>],
) -> Vector<T, Host> {
    let (rows, cols) = space.shape;
    let plan = Plan::new(program, space, inputs, &mut [output_of::<T>(&mut [])]);
    let ones = vec![T::one(); cols];
    let mut totals = vec![T::zero(); rows];

    let band_rows = (BAND / cols).clamp(1, rows);
    let physical = program.registers + 1;
    let band = band_rows * cols;
    let tile_len = plan.tile_len(tile_len::<T>(physical, band), cols).min(band);
    let registers = physical * tile_len;
    let grain = parallel_grain(program, tile_len).div_ceil(cols);
    let base = Shared(totals.as_mut_ptr());
    // SAFETY: `T` is a plain float; each range writes only its own totals; the
    // program, plan and inputs are only read.
    unsafe {
        crate::parallel::for_ranges_unchecked(rows, grain, band_rows, |part| {
            with_scratch::<T, _>(registers + band_rows * cols, |scratch| {
                let (scratch, values) = scratch.split_at_mut(registers);
                for first in part.clone().step_by(band_rows) {
                    let band = band_rows.min(part.end - first);
                    let values = &mut values[..band * cols];
                    run_tiles(
                        program,
                        space.shape,
                        inputs,
                        &mut [output_of(values)],
                        &plan,
                        scratch,
                        tile_len,
                        first * cols..(first + band) * cols,
                    );
                    let totals = std::slice::from_raw_parts_mut(base.at(first), band);
                    crate::tensors::simd_dispatch::dot_rows(values, &ones, totals);
                }
            });
        });
    }
    Vector::new(totals)
}

/// Each column's sum. The rows accumulate in order, on one thread, so the bands
/// are longer when several threads compute them.
#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn banded_column_sums<T: Element>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Slice<'_>],
) -> Vector<T, Host> {
    let (rows, cols) = space.shape;
    let plan = Plan::new(program, space, inputs, &mut [output_of::<T>(&mut [])]);
    let band = match crate::parallel::threads() {
        1 => BAND,
        threads => 4 * BAND * threads.min(8),
    };
    let band_rows = (band / cols).clamp(1, rows);
    let ones = vec![T::one(); band_rows];
    let mut totals = vec![T::zero(); cols];
    let mut values = vec![T::zero(); band_rows * cols];
    for first in (0..rows).step_by(band_rows) {
        let band = band_rows.min(rows - first);
        let values = &mut values[..band * cols];
        interpret_range(
            program,
            space.shape,
            inputs,
            &mut [output_of(values)],
            &plan,
            first * cols..(first + band) * cols,
        );
        crate::tensors::simd_dispatch::accumulate_rows(&ones[..band], values, &mut totals);
    }
    Vector::new(totals)
}
