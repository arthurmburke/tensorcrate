//! Programs: their instructions, limits and validation.

use std::any::TypeId;
use std::fmt;

use half::{bf16, f16};
use tensorcrate_fusion as optimizer;

use super::builder::Decl;
use super::interpret::with_product;
use super::mode::{Mode, mode};
use super::operand::{Element, Fusable, FusableMut, Sink, Source};
use super::optimize::evaluate;
use super::rows::{axis_sum, row_statistics, source_of};
use super::unfused::{Register, load_unfused, step, unfused};
use super::view::{Output, Place, Space, View};
use crate::counters;
use crate::numbers::Real;
use crate::tensors::layout::{Dims, MAX_RANK};
use crate::tensors::{Analytic, Axis, Backend, BinaryOp, Compare, Kernels, Matrix, Vector};

/// Registers a program may use. Metal keeps them in a per-thread array, so this
/// is also a bound on the shader's register pressure.
pub const REGISTERS: usize = 16;

/// Inputs a program may read, counting the tensors it updates in place.
pub const MAX_INPUTS: usize = 16;

/// Outputs a program may write, counting the tensors it updates in place.
///
/// With [`MAX_INPUTS`] and the two slots for the program itself, this stays
/// under Metal's 31 buffer arguments.
pub const MAX_OUTPUTS: usize = 8;

/// Instructions in one program. The Metal shader receives the program as
/// inline constant data, which is capped at 4 KB.
pub const MAX_INSTRUCTIONS: usize = 256;

/// A register index, below [`REGISTERS`].
pub type Reg = u8;

/// How an input or output is stored. Arithmetic is a separate matter: it runs
/// in the program's own element type, `T` in [`Program<T>`].
///
/// The representation is part of the Metal shader ABI: keep the discriminants
/// stable and only append. The shaders have no `f64`, so a program that touches
/// [`F64`](DType::F64) storage runs on the host.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
    F64 = 3,
}

impl DType {
    /// Bytes per stored element.
    pub fn size(self) -> usize {
        match self {
            DType::F64 => 8,
            DType::F32 => 4,
            DType::F16 | DType::Bf16 => 2,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::Bf16 => "bf16",
            DType::F64 => "f64",
        }
    }
}

/// Where a load reads its input, relative to the element being computed.
///
/// A program iterates over a space of up to [`MAX_RANK`] axes in row-major
/// order. A remap says, for each axis of the space, which axis of the input it
/// walks, or that it walks none and the input repeats along it. Element
/// `[i₀, …]` of the space reads the input where the walked axes say, and at
/// zero along the input's other axes, which must have length one. An input
/// axis of length one that the space walks repeats too, as NumPy broadcasts.
///
/// So the identity reads an input of the space's own shape, a permutation
/// reads one with its axes reordered, never moving it, and a broadcast repeats
/// one along the axes it lacks.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Remap {
    rank: u8,
    /// The input axis each axis of the space walks, or [`Remap::NONE`].
    axes: [u8; MAX_RANK],
}

impl Remap {
    /// An axis of the space that walks no axis of the input.
    const NONE: u8 = u8::MAX;

    /// Each axis of a space of `rank` axes walks the same axis of the input.
    ///
    /// # Panics
    ///
    /// If `rank` is more than [`MAX_RANK`].
    #[track_caller]
    pub fn identity(rank: usize) -> Self {
        let axes: Vec<usize> = (0..rank).collect();
        Self::permute(&axes)
    }

    /// Axis `k` of the space walks axis `axes[k]` of the input, as
    /// [`Tensor::permute`](crate::tensors::Tensor::permute) reorders a tensor's axes.
    ///
    /// # Panics
    ///
    /// If there are more than [`MAX_RANK`] axes.
    #[track_caller]
    pub fn permute(axes: &[usize]) -> Self {
        let axes: Vec<Option<usize>> = axes.iter().copied().map(Some).collect();
        Self::new(&axes)
    }

    /// Axis `k` of the space walks axis `axes[k]` of the input, or, where it
    /// is `None`, no axis: the input repeats along it.
    ///
    /// # Panics
    ///
    /// If there are more than [`MAX_RANK`] axes.
    #[track_caller]
    pub fn new(axes: &[Option<usize>]) -> Self {
        assert!(
            axes.len() <= MAX_RANK,
            "remap: {} axes, more than the {MAX_RANK} a space may have",
            axes.len()
        );
        let mut stored = [Self::NONE; MAX_RANK];
        for (k, axis) in axes.iter().enumerate() {
            stored[k] = axis.map_or(Self::NONE, |axis| {
                u8::try_from(axis)
                    .ok()
                    .filter(|&axis| usize::from(axis) < MAX_RANK)
                    .unwrap_or_else(|| panic!("remap: input axis {axis} out of range"))
            });
        }
        Remap {
            rank: axes.len() as u8,
            axes: stored,
        }
    }

    /// The axes of the space.
    pub fn rank(&self) -> usize {
        usize::from(self.rank)
    }

    /// The input axis that axis `k` of the space walks, if any.
    pub fn axis(&self, k: usize) -> Option<usize> {
        let axis = self.axes[..self.rank()][k];
        (axis != Self::NONE).then_some(usize::from(axis))
    }

    /// Whether every axis of the space walks its own axis of the input.
    pub fn is_identity(&self) -> bool {
        (0..self.rank()).all(|k| self.axis(k) == Some(k))
    }

    /// The input axis each axis of a space walks, when its axis `k` walks axis
    /// `map.axis(k)` of this remap's space: this remap read through `map`.
    pub(super) fn through(&self, map: Remap) -> Self {
        let axes: Vec<Option<usize>> = (0..map.rank())
            .map(|k| map.axis(k).and_then(|axis| self.axis(axis)))
            .collect();
        Self::new(&axes)
    }

    fn name(&self) -> String {
        if self.is_identity() {
            return String::new();
        }
        let axes: Vec<String> = (0..self.rank())
            .map(|k| {
                self.axis(k)
                    .map_or("_".to_string(), |axis| axis.to_string())
            })
            .collect();
        format!("[{}]", axes.join(" "))
    }
}

/// One step of a program. Every operation code is one of the existing kernel
/// enums, so an instruction means exactly what the matching kernel does.
///
/// `T` is the type the program computes in; it defaults to `f32`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Instr<T = f32> {
    /// `dst ← input[remap(i)]`, converted from the input's storage type to `T`.
    Load { dst: Reg, input: u8, remap: Remap },
    /// `dst ← value`, the same for every element.
    Const { dst: Reg, value: T },
    /// `dst ← a op b`.
    Binary {
        dst: Reg,
        op: BinaryOp,
        a: Reg,
        b: Reg,
    },
    /// `dst ← op(a)`.
    Unary { dst: Reg, op: Analytic, a: Reg },
    /// `dst ← op(a, b)`, including the `1.0`/`0.0` predicates.
    Cmp {
        dst: Reg,
        op: Compare,
        a: Reg,
        b: Reg,
    },
    /// `output[i] ← src`, converted to the output's storage type.
    Store { src: Reg, output: u8 },
}

impl<T> Instr<T> {
    /// The register written, if any.
    pub(super) fn dst(&self) -> Option<Reg> {
        match *self {
            Instr::Load { dst, .. }
            | Instr::Const { dst, .. }
            | Instr::Binary { dst, .. }
            | Instr::Unary { dst, .. }
            | Instr::Cmp { dst, .. } => Some(dst),
            Instr::Store { .. } => None,
        }
    }

    /// The registers read.
    fn sources(&self) -> impl Iterator<Item = Reg> {
        let (a, b) = match *self {
            Instr::Binary { a, b, .. } | Instr::Cmp { a, b, .. } => (Some(a), Some(b)),
            Instr::Unary { a, .. } => (Some(a), None),
            Instr::Store { src, .. } => (Some(src), None),
            Instr::Load { .. } | Instr::Const { .. } => (None, None),
        };
        a.into_iter().chain(b)
    }
}

/// Why a program was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgramError {
    TooManyInstructions(usize),
    TooManyInputs(usize),
    TooManyOutputs(usize),
    /// More distinct loads — an input slot read through a remap — than
    /// [`MAX_LOADS`].
    TooManyLoads(usize),
    /// A space or an input of more axes than [`MAX_RANK`].
    TooManyAxes(usize),
    /// More registers are live at once than [`REGISTERS`].
    TooManyRegisters,
    /// Instruction `at` names a register outside [`REGISTERS`].
    BadRegister {
        at: usize,
    },
    /// Instruction `at` reads a register nothing has written.
    Undefined {
        at: usize,
        reg: Reg,
    },
    /// Instruction `at` loads an input slot the program does not declare.
    BadInput {
        at: usize,
    },
    /// Instruction `at` reads its input through a remap that does not fit the
    /// space or the input's shape.
    BadRemap {
        at: usize,
    },
    /// Instruction `at` stores to an output slot the program does not declare.
    BadOutput {
        at: usize,
    },
    /// An output is never stored, or stored twice.
    OutputNotStoredOnce {
        output: u8,
    },
    /// An in-place tensor is read through a remap, which would read elements
    /// other threads may already have overwritten.
    RemappedUpdate {
        at: usize,
    },
    /// An in-place tensor is read after its new value was stored.
    LoadAfterStore {
        at: usize,
    },
    /// An in-place tensor's input and output storage types differ.
    UpdateTypeMismatch {
        slot: usize,
    },
    /// Input `slot` must have the space's shape — an in-place tensor, or one
    /// whose row statistics the program reads — and does not.
    ShapeMismatch {
        slot: usize,
    },
    /// The value stored to `output` does not broadcast to the space.
    OutputShape {
        output: u8,
    },
    /// More in-place tensors than inputs or outputs.
    BadUpdateCount,
    /// The builder multiplies matrices or takes dot products, which one
    /// elementwise kernel cannot: build it with [`Builder::build_graph`](super::Builder::build_graph).
    NotElementwise,
    /// A program with no outputs does nothing.
    NoOutputs,
}

impl fmt::Display for ProgramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProgramError::TooManyInstructions(n) => {
                write!(f, "{n} instructions, over the {MAX_INSTRUCTIONS} limit")
            }
            ProgramError::TooManyInputs(n) => write!(f, "{n} inputs, over the {MAX_INPUTS} limit"),
            ProgramError::TooManyOutputs(n) => {
                write!(f, "{n} outputs, over the {MAX_OUTPUTS} limit")
            }
            ProgramError::TooManyLoads(n) => write!(f, "{n} loads, over the {MAX_LOADS} limit"),
            ProgramError::TooManyAxes(n) => write!(f, "{n} axes, over the {MAX_RANK} limit"),
            ProgramError::TooManyRegisters => {
                write!(f, "more than {REGISTERS} values are live at once")
            }
            ProgramError::BadRegister { at } => {
                write!(f, "instruction {at}: register out of range")
            }
            ProgramError::Undefined { at, reg } => {
                write!(f, "instruction {at}: r{reg} is read before it is written")
            }
            ProgramError::BadInput { at } => write!(f, "instruction {at}: no such input"),
            ProgramError::BadRemap { at } => {
                write!(
                    f,
                    "instruction {at}: the remap does not fit the space or the input"
                )
            }
            ProgramError::BadOutput { at } => write!(f, "instruction {at}: no such output"),
            ProgramError::OutputNotStoredOnce { output } => {
                write!(f, "output {output} must be stored exactly once")
            }
            ProgramError::RemappedUpdate { at } => {
                write!(
                    f,
                    "instruction {at}: an in-place tensor can only be loaded unremapped"
                )
            }
            ProgramError::LoadAfterStore { at } => {
                write!(
                    f,
                    "instruction {at}: an in-place tensor is loaded after it is stored"
                )
            }
            ProgramError::UpdateTypeMismatch { slot } => {
                write!(
                    f,
                    "in-place tensor {slot} is read and written as different types"
                )
            }
            ProgramError::ShapeMismatch { slot } => {
                write!(f, "input {slot} must have the shape of the space")
            }
            ProgramError::OutputShape { output } => {
                write!(f, "output {output} does not broadcast to the space")
            }
            ProgramError::BadUpdateCount => {
                write!(f, "more in-place tensors than inputs or outputs")
            }
            ProgramError::NotElementwise => write!(
                f,
                "the program has matrix or dot products, which need `Builder::build_graph`"
            ),
            ProgramError::NoOutputs => write!(f, "the program has no outputs"),
        }
    }
}

impl std::error::Error for ProgramError {}

/// Distinct loads — an input slot read through one remap — a program may
/// make. The Metal shaders receive where each one reads as inline constant
/// data, which is capped at 4 KB.
pub const MAX_LOADS: usize = 64;

/// A validated elementwise program.
///
/// A program runs over a space of up to [`MAX_RANK`] axes, and every one of its
/// inputs has a shape of its own, which a [`Remap`] relates to the space. Its
/// outputs have the space's shape.
///
/// Its inputs are numbered `0..inputs().len()`, and the last
/// [`updated`](Self::updated) of them are tensors the program also *writes*, in
/// place: they are outputs `0..updated` as well, followed by any fresh outputs.
/// That is how an optimizer step overwrites its parameters and moments rather
/// than allocating new ones.
///
/// `T` is the element type the arithmetic runs in. The storage types of the
/// inputs and outputs are independent of it — see [`DType`] — so a program can
/// compute in `f64` over `f32` data, or in `f32` over `f16` data. It defaults to
/// `f32`, which is also all the Metal backend computes in.
#[derive(Clone, Debug, PartialEq)]
pub struct Program<T = f32> {
    pub(super) code: Vec<Instr<T>>,
    pub(super) inputs: Vec<DType>,
    /// Each input slot's shape.
    shapes: Vec<Dims>,
    pub(super) outputs: Vec<DType>,
    /// The shape of the space, and of every output.
    pub(super) space: Dims,
    /// Every distinct slot and remap the program loads, in order of first
    /// load: where the kernels find where each reads (see [`Space`]).
    pub(super) loads: Vec<(u8, Remap)>,
    pub(super) updated: usize,
    pub(super) registers: usize,
    /// How many uniforms the program has: the first entries of `named`.
    pub(super) uniforms: usize,
    /// The value of every named constant the optimizer saw, uniforms first.
    pub(super) named: Vec<T>,
    /// The instructions whose constants are computed from uniforms, and how.
    pub(super) bound: Vec<(usize, optimizer::Scalar)>,
    /// The inputs the program computes itself, one per statistic it reads
    /// (see [`Builder::row_statistic`]): input slot `given_inputs() + k` is
    /// statistic `derived[k].1` of each row of input `derived[k].0`.
    pub(super) derived: Vec<(u8, RowStatistic)>,
    /// The space as the kernels walk it when every operand is read in order —
    /// the usual case, which then costs a run nothing to work out — without
    /// and with the last axis kept as the row.
    in_order: [Space; 2],
}

/// The storage type that holds a `T` exactly.
pub(super) fn dtype_of<T: 'static>() -> DType {
    if TypeId::of::<T>() == TypeId::of::<f16>() {
        DType::F16
    } else if TypeId::of::<T>() == TypeId::of::<bf16>() {
        DType::Bf16
    } else if TypeId::of::<T>() == TypeId::of::<f64>() {
        DType::F64
    } else {
        DType::F32
    }
}

/// A statistic of each row of a program's input — along its last axis — which
/// the program reads as one value per row — see [`Builder::row_statistic`](super::Builder::row_statistic).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RowStatistic {
    /// The row's mean.
    Mean,
    /// The row's sum of squared deviations from its mean: its variance times
    /// its length.
    Deviations,
}

/// Whether `remap` reads an input of shape `input` over a space of shape
/// `space`: it has the space's axes, walks each input axis at most once and
/// only where the two agree in length or the input's is one, and every input
/// axis it does not walk has length one.
pub(super) fn fits(remap: Remap, space: &[usize], input: &[usize]) -> bool {
    if remap.rank() != space.len() {
        return false;
    }
    let mut walked = [false; MAX_RANK];
    for (k, &extent) in space.iter().enumerate() {
        if let Some(axis) = remap.axis(k) {
            if axis >= input.len() || walked[axis] || (input[axis] != extent && input[axis] != 1) {
                return false;
            }
            walked[axis] = true;
        }
    }
    (0..input.len()).all(|axis| walked[axis] || input[axis] == 1)
}

impl<T: Real> Program<T> {
    /// Check a hand-written program over a space of shape `space`.
    ///
    /// `inputs` declare each input slot's storage type and shape, and `outputs`
    /// each output slot's storage type; every output has the space's shape. The
    /// last `updated` inputs and the first `updated` outputs are the same
    /// in-place tensors, which must have the space's shape.
    pub fn new(
        space: &[usize],
        code: Vec<Instr<T>>,
        inputs: Vec<Decl<'_>>,
        outputs: Vec<DType>,
        updated: usize,
    ) -> Result<Self, ProgramError> {
        if code.len() > MAX_INSTRUCTIONS {
            return Err(ProgramError::TooManyInstructions(code.len()));
        }
        if inputs.len() > MAX_INPUTS {
            return Err(ProgramError::TooManyInputs(inputs.len()));
        }
        if outputs.len() > MAX_OUTPUTS {
            return Err(ProgramError::TooManyOutputs(outputs.len()));
        }
        if outputs.is_empty() {
            return Err(ProgramError::NoOutputs);
        }
        if updated > inputs.len() || updated > outputs.len() {
            return Err(ProgramError::BadUpdateCount);
        }
        let deepest = inputs.iter().map(Decl::rank).chain([space.len()]).max();
        if let Some(rank) = deepest.filter(|&rank| rank > MAX_RANK) {
            return Err(ProgramError::TooManyAxes(rank));
        }
        let space = Dims::new(space, "fused program");
        let shapes: Vec<Dims> = inputs.iter().map(Decl::dims).collect();
        let inputs: Vec<DType> = inputs.iter().map(Decl::dtype).collect();
        let fresh_inputs = inputs.len() - updated;
        for slot in 0..updated {
            if inputs[fresh_inputs + slot] != outputs[slot] {
                return Err(ProgramError::UpdateTypeMismatch { slot });
            }
            if shapes[fresh_inputs + slot] != space {
                return Err(ProgramError::ShapeMismatch {
                    slot: fresh_inputs + slot,
                });
            }
        }

        let mut defined = [false; REGISTERS];
        let mut stored = vec![0usize; outputs.len()];
        let mut registers = 0;
        let mut loads: Vec<(u8, Remap)> = Vec::new();
        for (at, instr) in code.iter().enumerate() {
            for reg in instr.sources() {
                if usize::from(reg) >= REGISTERS {
                    return Err(ProgramError::BadRegister { at });
                }
                if !defined[usize::from(reg)] {
                    return Err(ProgramError::Undefined { at, reg });
                }
            }
            match *instr {
                Instr::Load { input, remap, .. } => {
                    let slot = usize::from(input);
                    if slot >= inputs.len() {
                        return Err(ProgramError::BadInput { at });
                    }
                    if slot >= fresh_inputs {
                        if !remap.is_identity() {
                            return Err(ProgramError::RemappedUpdate { at });
                        }
                        if stored[slot - fresh_inputs] > 0 {
                            return Err(ProgramError::LoadAfterStore { at });
                        }
                    }
                    if !fits(remap, &space, &shapes[slot]) {
                        return Err(ProgramError::BadRemap { at });
                    }
                    if !loads.contains(&(input, remap)) {
                        loads.push((input, remap));
                    }
                }
                Instr::Store { output, .. } => {
                    let output = usize::from(output);
                    if output >= outputs.len() {
                        return Err(ProgramError::BadOutput { at });
                    }
                    stored[output] += 1;
                }
                _ => {}
            }
            if let Some(dst) = instr.dst() {
                if usize::from(dst) >= REGISTERS {
                    return Err(ProgramError::BadRegister { at });
                }
                defined[usize::from(dst)] = true;
                registers = registers.max(usize::from(dst) + 1);
            }
        }
        if let Some(output) = stored.iter().position(|&count| count != 1) {
            return Err(ProgramError::OutputNotStoredOnce {
                output: output as u8,
            });
        }
        if loads.len() > MAX_LOADS {
            return Err(ProgramError::TooManyLoads(loads.len()));
        }

        let mut program = Program {
            code,
            inputs,
            shapes,
            outputs,
            space,
            loads,
            updated,
            registers,
            uniforms: 0,
            named: Vec::new(),
            bound: Vec::new(),
            derived: Vec::new(),
            in_order: Default::default(),
        };
        program.in_order = [program.walk(&[], false), program.walk(&[], true)];
        Ok(program)
    }

    /// Read row statistics of inputs into the slots after the given ones (see
    /// [`Builder::row_statistic`]). Each input a statistic is of must have the
    /// space's shape, which needs an axis, and each statistic's slot the
    /// space's shape with a last axis of one.
    pub(super) fn with_statistics(
        mut self,
        derived: Vec<(u8, RowStatistic)>,
    ) -> Result<Self, ProgramError> {
        let given = self.inputs.len() - self.updated - derived.len();
        let rank = self.space.len();
        for (index, &(of, _)) in derived.iter().enumerate() {
            if rank == 0 || self.shapes[usize::from(of)] != self.space {
                return Err(ProgramError::ShapeMismatch {
                    slot: usize::from(of),
                });
            }
            if self.shapes[given + index] != self.space.with(rank - 1, 1) {
                return Err(ProgramError::ShapeMismatch {
                    slot: given + index,
                });
            }
            // The kernels read the input in order to compute the statistics.
            let read = (of, Remap::identity(rank));
            if !self.loads.contains(&read) {
                self.loads.push(read);
            }
        }
        if self.loads.len() > MAX_LOADS {
            return Err(ProgramError::TooManyLoads(self.loads.len()));
        }
        self.derived = derived;
        self.in_order = [self.walk(&[], false), self.walk(&[], true)];
        Ok(self)
    }

    /// The current value of every uniform, in declaration order (see
    /// [`Builder::uniform`](super::Builder::uniform)). Empty for a hand-written program.
    pub fn uniforms(&self) -> &[T] {
        &self.named[..self.uniforms]
    }

    /// Set uniform `index` to `value`, and every constant computed from it.
    ///
    /// # Panics
    ///
    /// If the program has no uniform `index`.
    #[track_caller]
    pub fn set_uniform(&mut self, index: usize, value: T) {
        assert!(
            index < self.uniforms,
            "fused program: uniform {index} out of {}",
            self.uniforms
        );
        self.named[index] = value;
        for (at, scalar) in &self.bound {
            if let Instr::Const { value, .. } = &mut self.code[*at] {
                *value = evaluate(scalar, &self.named);
            }
        }
    }

    /// The shape of the space the program runs over, which is every output's
    /// shape.
    pub fn space(&self) -> &[usize] {
        &self.space
    }

    /// The shape of input `slot`.
    pub fn input_shape(&self, slot: usize) -> &[usize] {
        &self.shapes[slot]
    }

    /// The instructions.
    pub fn code(&self) -> &[Instr<T>] {
        &self.code
    }

    /// Every input slot's storage type, in-place tensors last.
    pub fn inputs(&self) -> &[DType] {
        &self.inputs
    }

    /// Every output slot's storage type, in-place tensors first.
    pub fn outputs(&self) -> &[DType] {
        &self.outputs
    }

    /// How many tensors the program updates in place.
    pub fn updated(&self) -> usize {
        self.updated
    }

    /// Inputs that are only read, counting the statistics the program
    /// computes for itself.
    pub fn fresh_inputs(&self) -> usize {
        self.inputs.len() - self.updated
    }

    /// The inputs a caller passes: those only read, less the statistics the
    /// program computes for itself.
    pub fn given_inputs(&self) -> usize {
        self.fresh_inputs() - self.derived.len()
    }

    /// The statistics the program computes for itself, in the order of the
    /// input slots after the given ones.
    pub fn row_statistics(&self) -> &[(u8, RowStatistic)] {
        &self.derived
    }

    /// Outputs allocated by each run.
    pub fn fresh_outputs(&self) -> usize {
        self.outputs.len() - self.updated
    }

    /// One more than the highest register written.
    pub fn registers(&self) -> usize {
        self.registers
    }

    /// The elements of the space: of every output.
    pub fn len(&self) -> usize {
        self.space.iter().product()
    }

    /// Whether the space has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes one run over `len` elements moves: every input read once, every
    /// output written once. Remapped broadcasts are charged their full length,
    /// since that is the number of loads, even though most hit cache.
    pub fn bytes(&self, len: usize) -> usize {
        let read: usize = self.inputs.iter().map(|dtype| dtype.size()).sum();
        let written: usize = self.outputs.iter().map(|dtype| dtype.size()).sum();
        (read + written) * len
    }

    /// The index among the program's distinct loads (see [`Space::places`])
    /// of input `slot` read through `remap`.
    pub(crate) fn load_index(&self, slot: u8, remap: Remap) -> usize {
        self.loads
            .iter()
            .position(|&load| load == (slot, remap))
            .expect("every load is listed")
    }

    /// The space as the kernels walk it, given where each input slot's
    /// elements lie (`None`: in order). With `rows`, the last axis stays the
    /// row, as row statistics, sums and matrix products need; otherwise the
    /// axes are merged wherever every load steps across a pair of them as
    /// across one, and axes of length one dropped, so that most programs walk
    /// one or two axes whatever their rank.
    pub(crate) fn walk(&self, views: &[Option<View>], rows: bool) -> Space {
        let space = self.space.as_slice();
        let rank = space.len();
        // Where each load starts, and how far it steps along each axis.
        let reads: Vec<(usize, [usize; MAX_RANK])> = self
            .loads
            .iter()
            .map(|&(slot, remap)| {
                let slot = usize::from(slot);
                let dims = &self.shapes[slot];
                let (offset, strides) = match views.get(slot).copied().flatten() {
                    Some(view) => (view.offset, view.read_as(dims).expect("checked")),
                    None => (0, crate::tensors::layout::contiguous_strides(dims)),
                };
                let mut steps = [0; MAX_RANK];
                for (k, step) in steps.iter_mut().enumerate().take(rank) {
                    if let Some(axis) = remap.axis(k).filter(|&axis| dims[axis] != 1) {
                        *step = strides[axis];
                    }
                }
                (offset, steps)
            })
            .collect();

        let mut extents = [0usize; MAX_RANK];
        let mut steps = vec![[0usize; MAX_RANK]; reads.len()];
        let mut axes = 0;
        for (k, &extent) in space.iter().enumerate() {
            let kept = rows && k + 1 == rank;
            if extent == 1 && !kept {
                continue;
            }
            let joins = axes > 0
                && !kept
                && reads
                    .iter()
                    .zip(&steps)
                    .all(|((_, read), merged)| merged[axes - 1] == read[k] * extent);
            if !joins {
                axes += 1;
                extents[axes - 1] = 1;
            }
            extents[axes - 1] *= extent;
            for ((_, read), merged) in reads.iter().zip(&mut steps) {
                merged[axes - 1] = read[k];
            }
        }
        if axes == 0 {
            axes = 1;
            extents[0] = 1;
        }
        let lead = axes - 1;
        let places = reads
            .iter()
            .zip(&steps)
            .map(|(&(offset, _), steps)| {
                let mut place = Place {
                    offset,
                    col: steps[lead],
                    lead: lead as u8,
                    ..Place::default()
                };
                place.dims[..lead].copy_from_slice(&extents[..lead]);
                place.steps[..lead].copy_from_slice(&steps[..lead]);
                place
            })
            .collect();
        Space {
            shape: (extents[..lead].iter().product(), extents[lead]),
            places,
        }
    }

    /// The space as the kernels walk it, given the inputs a caller passes
    /// from slot `first` on: every other slot — a product, a statistic, a
    /// tensor updated in place — is read in order. See [`walk`](Self::walk).
    fn walk_for<B: Backend>(
        &self,
        first: usize,
        sources: &[Source<'_, B>],
        rows: bool,
    ) -> std::borrow::Cow<'_, Space> {
        if sources.iter().all(|source| source.view.is_none()) {
            return std::borrow::Cow::Borrowed(&self.in_order[usize::from(rows)]);
        }
        let mut views = vec![None; self.inputs.len()];
        for (index, source) in sources.iter().enumerate() {
            views[first + index] = source.view;
        }
        std::borrow::Cow::Owned(self.walk(&views, rows))
    }

    /// Run the program over its space.
    ///
    /// `inputs` are the read-only inputs, in slot order; `updated` are the
    /// in-place tensors, which are read as the last input slots and overwritten
    /// as the first output slots. The fresh outputs come back in slot order,
    /// each of the space's shape.
    ///
    /// An input is read in place through its strides, whatever they are: a
    /// view of a matrix or a tensor, a permuted or broadcast one included.
    ///
    /// # Panics
    ///
    /// If the counts, storage types or shapes disagree with the program.
    #[track_caller]
    pub fn run<B: Kernels<T>>(
        &self,
        inputs: &[&dyn Fusable<B>],
        updated: &mut [&mut dyn FusableMut<B>],
    ) -> Vec<Output<B>> {
        assert_eq!(
            inputs.len(),
            self.given_inputs(),
            "fused program: expected {} inputs, got {}",
            self.given_inputs(),
            inputs.len()
        );
        assert_eq!(
            updated.len(),
            self.updated,
            "fused program: expected {} in-place tensors, got {}",
            self.updated,
            updated.len()
        );
        let len = self.len();
        let sources: Vec<Source<'_, B>> = inputs.iter().map(|input| input.source()).collect();
        for (slot, source) in sources.iter().enumerate() {
            self.check_input(slot, source.dtype(), source.len, source.view);
        }
        let mut sinks: Vec<Sink<'_, B>> = updated.iter_mut().map(|target| target.sink()).collect();
        for (slot, sink) in sinks.iter().enumerate() {
            self.check_input(self.fresh_inputs() + slot, sink.dtype(), sink.len, None);
        }
        let space = self.walk_for(0, &sources, !self.derived.is_empty());

        let fresh = match mode() {
            Mode::Fused if self.derived.is_empty() => {
                counters::kernel(self.bytes(len), self.fresh_outputs());
                B::fused(self, &space, &sources, &mut sinks)
            }
            Mode::Fused => {
                // The statistics are computed from the inputs, not read.
                let statistics = self.derived.len() * space.shape.0 * size_of::<T>();
                counters::kernel(self.bytes(len) - statistics, self.fresh_outputs());
                B::fused_with_statistics(self, &space, &sources, &mut sinks)
            }
            Mode::Unfused => {
                let statistics = row_statistics(self, &space, &sources);
                let mut all: Vec<Source<'_, B>> = sources.iter().map(Source::reborrow).collect();
                all.extend(statistics.iter().map(source_of));
                unfused(self, &space, &all, &mut sinks)
            }
        };
        fresh
            .into_iter()
            .map(|data| Output::new(&self.space, data))
            .collect()
    }

    /// Run a program with one output of its own type, and sum that output
    /// along `axis` — [`Axis::Rows`] totals each row, [`Axis::Columns`] each
    /// column — without keeping it. A row runs along the space's last axis,
    /// and the others are folded together into rows.
    ///
    /// The result is what running the program and summing its output with
    /// [`Kernels::matvec`] or [`Kernels::vecmat`] against ones gives: on the
    /// host exactly that. On Metal, once the program has run before, the
    /// program and the sum are one kernel, and the output is never written to
    /// memory — so a softmax is two passes over its input, the sums and then
    /// the normalized values, with nothing in between.
    ///
    /// ```
    /// use tensorcrate::tensors::fused::{Builder, DType, Decl};
    /// use tensorcrate::tensors::{Analytic, Axis, Matrix};
    ///
    /// // Σⱼ exp(xᵢⱼ), each row.
    /// let mut b = Builder::<f32>::new();
    /// let x = b.input(Decl::matrix(DType::F32, (2, 2)));
    /// let e = b.unary(Analytic::Exp, x);
    /// b.output(e, DType::F32);
    /// let exp = b.build().unwrap();
    ///
    /// let x = Matrix::from_rows([[0.0f32, 0.0], [1.0, 0.0]]);
    /// let sums = exp.run_sum(&[&x], Axis::Rows);
    /// assert_eq!(sums[0], 2.0);
    /// assert_eq!(sums[1], 1.0f32.exp() + 1.0);
    /// ```
    ///
    /// # Panics
    ///
    /// If the program updates tensors in place, does not have exactly one
    /// output, or that output is not of type `T`; or if `inputs` disagree with
    /// the program as in [`run`](Self::run).
    #[track_caller]
    pub fn run_sum<B: Kernels<T>>(&self, inputs: &[&dyn Fusable<B>], axis: Axis) -> Vector<T, B>
    where
        T: Element,
    {
        assert!(
            self.updated == 0 && self.outputs == [T::DTYPE] && self.derived.is_empty(),
            "fused sum: the program must have one {} output, update nothing in place and \
             compute no row statistics",
            T::DTYPE.name()
        );
        assert_eq!(
            inputs.len(),
            self.fresh_inputs(),
            "fused program: expected {} inputs, got {}",
            self.fresh_inputs(),
            inputs.len()
        );
        let sources: Vec<Source<'_, B>> = inputs.iter().map(|input| input.source()).collect();
        for (slot, source) in sources.iter().enumerate() {
            self.check_input(slot, source.dtype(), source.len, source.view);
        }
        let space = self.walk_for(0, &sources, true);
        let (rows, cols) = space.shape;
        match mode() {
            Mode::Fused => {
                let read: usize = self.inputs.iter().map(|dtype| dtype.size()).sum();
                let total = match axis {
                    Axis::Rows => rows,
                    Axis::Columns => cols,
                };
                counters::kernel(read * rows * cols + total * size_of::<T>(), 1);
                B::fused_sum(self, &space, &sources, axis)
            }
            Mode::Unfused => {
                let data = unfused(self, &space, &sources, &mut []).remove(0);
                axis_sum(Output::new(&[rows, cols], data).into_matrix::<T>(), axis)
            }
        }
    }

    /// [`run`](Self::run) for the common case: inputs of the program's own
    /// element type, nothing updated in place, every output of that type too,
    /// each returned flat.
    #[track_caller]
    pub fn run_vectors<B: Kernels<T>>(&self, inputs: &[&Vector<T, B>]) -> Vec<Vector<T, B>>
    where
        T: Element,
    {
        let inputs: Vec<&dyn Fusable<B>> = inputs.iter().map(|&v| v as &dyn Fusable<B>).collect();
        self.run(&inputs, &mut [])
            .into_iter()
            .map(Output::into_vector)
            .collect()
    }

    /// Run the program as the epilogue of the matrix product `a·b`.
    ///
    /// The product is the program's input 0, read without a remap, and is
    /// consumed as it is computed: on Metal the product and the program are one
    /// dispatch, and the product is never written to memory unless the program
    /// stores it. `inputs` fill slots 1 on. The space is the product's shape,
    /// so a bias added to every row is a vector the program broadcasts.
    ///
    /// ```
    /// use tensorcrate::tensors::fused::{Builder, DType, Decl};
    /// use tensorcrate::tensors::{Compare, Matrix, Vector};
    ///
    /// // relu(x·w + bias), one kernel.
    /// let mut b = Builder::new();
    /// let product = b.input(Decl::matrix(DType::F32, (2, 2)));
    /// let bias = b.input(Decl::vector(DType::F32, 2));
    /// let shifted = b.add(product, bias);
    /// let zero = b.constant(0.0);
    /// let relu = b.compare(Compare::Max, shifted, zero);
    /// b.output(relu, DType::F32);
    /// let layer = b.build().unwrap();
    ///
    /// let x = Matrix::from_rows([[1.0f32, 2.0], [3.0, 4.0]]);
    /// let w = Matrix::from_rows([[1.0f32, -1.0], [0.0, 1.0]]);
    /// let bias = Vector::new([0.5f32, -2.5]);
    /// let y = layer.run_matmul(&x, &w, &[&bias]).remove(0).into_matrix::<f32>();
    /// assert_eq!(y.to_rows(), [[1.5, 0.0], [3.5, 0.0]]);
    /// ```
    ///
    /// On the host the product is computed first and the program then runs over
    /// it, which is exactly the unfused computation, so the result is the same
    /// bit for bit. On Metal it agrees within the usual tolerance.
    ///
    /// # Panics
    ///
    /// If the inner dimensions disagree, if the program's space is not the
    /// product's shape, if input 0 is not of that shape, stored as `T` and read
    /// without a remap, if the program updates tensors in place, or if `inputs`
    /// disagree with the program as in [`run`](Self::run).
    #[track_caller]
    pub fn run_matmul<B: Kernels<T>>(
        &self,
        a: &Matrix<T, B>,
        b: &Matrix<T, B>,
        inputs: &[&dyn Fusable<B>],
    ) -> Vec<Output<B>>
    where
        T: Element,
    {
        assert_eq!(
            a.cols(),
            b.rows(),
            "fused matmul: inner dimensions {} and {} disagree",
            a.cols(),
            b.rows()
        );
        let shape = (a.rows(), b.cols());
        assert_eq!(
            self.space(),
            [shape.0, shape.1],
            "fused matmul: the program is over {:?}, the product {}×{}",
            self.space(),
            shape.0,
            shape.1
        );
        assert_eq!(
            self.updated, 0,
            "fused matmul: the epilogue cannot update tensors in place"
        );
        assert!(
            self.derived.is_empty(),
            "fused matmul: the epilogue cannot compute row statistics"
        );
        assert!(
            !self.inputs.is_empty(),
            "fused matmul: the epilogue must read the product as input 0"
        );
        assert_eq!(
            inputs.len() + 1,
            self.fresh_inputs(),
            "fused matmul: expected {} inputs besides the product, got {}",
            self.fresh_inputs() - 1,
            inputs.len()
        );
        for &(slot, remap) in &self.loads {
            assert!(
                slot != 0 || remap.is_identity(),
                "fused matmul: the product is read through {remap:?}"
            );
        }
        let len = shape.0 * shape.1;
        self.check_input(0, T::DTYPE, len, None);
        let sources: Vec<Source<'_, B>> = inputs.iter().map(|input| input.source()).collect();
        for (slot, source) in sources.iter().enumerate() {
            self.check_input(slot + 1, source.dtype(), source.len, source.view);
        }
        let space = self.walk_for(1, &sources, true);

        let fresh = match mode() {
            Mode::Fused => {
                // The operands are read and the product is not.
                let operands = (a.rows() * a.cols() + b.rows() * b.cols()) * T::DTYPE.size();
                counters::kernel(
                    self.bytes(len) - len * T::DTYPE.size() + operands,
                    self.fresh_outputs(),
                );
                B::matmul_epilogue(self, &space, a, b, &sources)
            }
            Mode::Unfused => {
                let product = B::matmul(a, b);
                let sources = with_product(&product, &sources);
                unfused(self, &space, &sources, &mut [])
            }
        };
        fresh
            .into_iter()
            .map(|data| Output::new(&self.space, data))
            .collect()
    }

    /// Run the program unfused — one existing kernel per instruction — and keep
    /// every intermediate.
    ///
    /// `inputs` covers every input slot, in-place tensors included; nothing is
    /// written. Step `k` of the result holds the value instruction `k` produced
    /// (as `T`, before any narrowing), or `None` for a store: a matrix of the
    /// space's last axis by the others folded together.
    #[track_caller]
    pub fn trace<B: Kernels<T>>(&self, inputs: &[&dyn Fusable<B>]) -> Vec<Option<Matrix<T, B>>> {
        let expected = self.inputs.len() - self.derived.len();
        assert_eq!(
            inputs.len(),
            expected,
            "fused trace: expected {expected} inputs, got {}",
            inputs.len()
        );
        let mut sources: Vec<Source<'_, B>> = inputs.iter().map(|input| input.source()).collect();
        // Statistics come before any in-place tensors among the input slots.
        let given = self.given_inputs();
        let mut views = vec![None; self.inputs.len()];
        for (index, source) in sources.iter().enumerate() {
            let slot = if index < given {
                index
            } else {
                index + self.derived.len()
            };
            self.check_input(slot, source.dtype(), source.len, source.view);
            views[slot] = source.view;
        }
        let space = self.walk(&views, !self.derived.is_empty());
        let updated: Vec<Source<'_, B>> = sources.drain(given..).collect();
        let statistics = row_statistics(self, &space, &sources);
        sources.extend(statistics.iter().map(source_of));
        sources.extend(updated);
        let mut registers: Vec<Option<Register<B, T>>> = (0..REGISTERS).map(|_| None).collect();
        self.code
            .iter()
            .map(|instr| {
                step::<B, T>(instr, &mut registers, |slot, remap| {
                    let place = space.places[self.load_index(slot as u8, remap)];
                    load_unfused(&sources[slot], space.shape, place)
                })
                .map(|value| value.materialize(space.shape))
            })
            .collect()
    }

    /// Check an operand for input `slot`: its storage type, and its length,
    /// or the shape of its view, against the slot's declared shape.
    #[track_caller]
    fn check_input(&self, slot: usize, dtype: DType, len: usize, view: Option<View>) {
        assert_eq!(
            dtype,
            self.inputs[slot],
            "fused program: input {slot} is {} but the program reads {}",
            dtype.name(),
            self.inputs[slot].name()
        );
        let dims = self.shapes[slot].as_slice();
        if let Some(view) = view {
            assert!(
                view.read_as(dims).is_some(),
                "fused program: input {slot} is a view of shape {:?}, which cannot be read \
                 as {dims:?}",
                view.dims.as_slice()
            );
        }
        let expected: usize = dims.iter().product();
        assert_eq!(
            len, expected,
            "fused program: input {slot} holds {len} elements, but its shape {dims:?} needs \
             {expected}"
        );
    }

    /// The fixed-width encoding the Metal shader interprets, for a run over
    /// `space`, which says how many axes each load's rows fold together; a
    /// kernel compiled for the program reads the common one or none without
    /// dividing. With no space the count is left open.
    #[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
    pub(crate) fn encode(&self, space: Option<&Space>) -> Vec<Encoded> {
        self.code
            .iter()
            .map(|instr| match *instr {
                Instr::Load { dst, input, remap } => {
                    let load = self.load_index(input, remap);
                    Encoded {
                        kind: 0,
                        op: load as u16,
                        dst,
                        a: input,
                        b: self.inputs[usize::from(input)] as u8,
                        aux: space.map_or(Encoded::ANY_LEAD, |space| space.places[load].lead),
                        value: 0.0,
                    }
                }
                Instr::Const { dst, value } => Encoded {
                    kind: 1,
                    op: 0,
                    dst,
                    a: 0,
                    b: 0,
                    aux: 0,
                    value: value.into_f64() as f32,
                },
                Instr::Binary { dst, op, a, b } => Encoded {
                    kind: 2,
                    op: op as u16,
                    dst,
                    a,
                    b,
                    aux: 0,
                    value: 0.0,
                },
                Instr::Unary { dst, op, a } => Encoded {
                    kind: 3,
                    op: op as u16,
                    dst,
                    a,
                    b: 0,
                    aux: 0,
                    value: 0.0,
                },
                Instr::Cmp { dst, op, a, b } => Encoded {
                    kind: 4,
                    op: op as u16,
                    dst,
                    a,
                    b,
                    aux: 0,
                    value: 0.0,
                },
                Instr::Store { src, output } => Encoded {
                    kind: 5,
                    op: 0,
                    dst: 0,
                    a: src,
                    b: self.outputs[usize::from(output)] as u8,
                    aux: output,
                    value: 0.0,
                },
            })
            .collect()
    }

    /// Whether every instruction has a Metal implementation. The shaders have
    /// no remainder, matching the unfused kernels.
    #[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
    pub(crate) fn runs_on_metal(&self) -> bool {
        // The shaders have no `f64` storage and no remainder.
        !self.inputs.contains(&DType::F64)
            && !self.outputs.contains(&DType::F64)
            && !self.code.iter().any(|instr| {
                matches!(
                    instr,
                    Instr::Binary {
                        op: BinaryOp::Rem,
                        ..
                    }
                )
            })
    }
}

/// An instruction as the Metal shader reads it: twelve bytes, four-aligned. A
/// load's `op` is its index among the program's distinct loads, which is where
/// the shader finds where it reads (see [`Space::places`]).
///
/// | kind | op          | dst | a      | b      | aux    | value |
/// |------|-------------|-----|--------|--------|--------|-------|
/// | 0 load  | load     | reg | input  | dtype  | lead   |       |
/// | 1 const |          | reg |        |        |        | value |
/// | 2 binary| BinaryOp | reg | reg    | reg    |        |       |
/// | 3 unary | Analytic | reg | reg    |        |        |       |
/// | 4 cmp   | Compare  | reg | reg    | reg    |        |       |
/// | 5 store |          |     | reg    | dtype  | output |       |
#[repr(C)]
#[derive(Copy, Clone, Debug)]
#[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
pub(crate) struct Encoded {
    pub kind: u16,
    pub op: u16,
    pub dst: u8,
    pub a: u8,
    pub b: u8,
    pub aux: u8,
    pub value: f32,
}

impl Encoded {
    /// A load's `aux` when the axes its rows fold together are not known.
    pub(crate) const ANY_LEAD: u8 = u8::MAX;
}

impl<T: Real + fmt::Debug> fmt::Display for Program<T> {
    /// A disassembly: one instruction per line.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let types = |types: &[DType]| {
            types
                .iter()
                .map(|dtype| dtype.name())
                .collect::<Vec<_>>()
                .join(", ")
        };
        writeln!(
            f,
            "program({}) -> ({}) over {:?}, {} in place, {} registers",
            types(&self.inputs),
            types(&self.outputs),
            self.space,
            self.updated,
            self.registers
        )?;
        for (at, instr) in self.code.iter().enumerate() {
            write!(f, "  {at:>3}: ")?;
            match *instr {
                Instr::Load { dst, input, remap } => {
                    writeln!(f, "r{dst} = in{input}{}", remap.name())?
                }
                Instr::Const { dst, value } => writeln!(f, "r{dst} = {value:?}")?,
                Instr::Binary { dst, op, a, b } => {
                    writeln!(f, "r{dst} = {} r{a}, r{b}", op.name())?
                }
                Instr::Unary { dst, op, a } => writeln!(f, "r{dst} = {op:?} r{a}")?,
                Instr::Cmp { dst, op, a, b } => writeln!(f, "r{dst} = {op:?} r{a}, r{b}")?,
                Instr::Store { src, output } => writeln!(f, "out{output} = r{src}")?,
            }
        }
        Ok(())
    }
}
