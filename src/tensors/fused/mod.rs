//! Fused elementwise programs: many elementwise operations, one kernel.
//!
//! Every [`Kernels`] operation reads its operands from memory and writes a fresh
//! result back. A chain of them — the fourteen that make one [`Adam`] step, say —
//! therefore streams the whole tensor through memory once per link, and on Metal
//! pays a command buffer per link as well. A [`Program`] is the same chain as a
//! short register program that runs once per element: intermediates live in
//! registers, only the program's real inputs are read and only its real outputs
//! are written, and the whole chain costs one kernel.
//!
//! [`Adam`]: crate::optim::Adam
//!
//! # Writing a program
//!
//! [`Builder`] is the usual way in. Inputs are declared with their shapes, and it
//! hands out [`Var`]s, which are single-assignment, and allocates registers
//! itself:
//!
//! ```
//! use tensorcrate::tensors::fused::{Builder, DType, Decl};
//! use tensorcrate::tensors::{Analytic, Vector};
//!
//! // y = sqrt(a·b + 1), in one pass.
//! let mut b = Builder::new();
//! let vector = Decl::vector(DType::F32, 2);
//! let (x, w) = (b.input(vector.clone()), b.input(vector));
//! let product = b.mul(x, w);
//! let one = b.constant(1.0);
//! let shifted = b.add(product, one);
//! let root = b.unary(Analytic::Sqrt, shifted);
//! b.output(root, DType::F32);
//! let program = b.build().unwrap();
//!
//! let a = Vector::new([3.0f32, 0.0]);
//! let w = Vector::new([1.0f32, 5.0]);
//! let y = program.run_vectors(&[&a, &w]).remove(0);
//! assert_eq!(y.as_slice(), [2.0, 1.0]);
//! ```
//!
//! [`Program::new`] takes the instructions directly, for when the register
//! assignment matters or the program comes from somewhere else.
//!
//! # Optimization
//!
//! [`Builder::build`] does not emit the operations as built: it hands them to
//! the optimizer, which considers equivalent programs — common subexpressions
//! merged, exact identities applied, associative chains regrouped with their
//! constants folded, constants and loads recomputed where that frees a
//! register, and many instruction orders — and keeps the one with the lowest
//! cost under a [`CostModel`]:
//!
//! ```text
//! C = α · instructions + β · peak registers + γ · critical path
//!   + δ · memory traffic + ε · special operations
//! ```
//!
//! [`Program::cost`] reports a program's terms, and [`Builder::build_with`]
//! takes the model and the [`Algebra`]. Plans are cached per thread by the
//! program's structure with its constants as placeholders, so a program
//! rebuilt every step with new constants is optimized once.
//!
//! # Exactness
//!
//! A program performs, for every element, exactly the operations of its own
//! instructions — in the program's own element type — in order. On the
//! [`Host`] backend a program fused is therefore identical to the same program
//! unfused bit for bit — [`Mode::Unfused`] exists to check that, and the tests
//! do. (The one gap is the sign of a zero from `Min`/`Max` when `−0.0` meets
//! `+0.0`, which the unfused kernels do not pin down either; see [`Compare`].)
//!
//! Against the operations as *built*, that holds under [`Algebra::Exact`],
//! whose rewrites are all exact. Under [`Algebra::Reassociate`], the default,
//! the optimizer may also regroup `(a + b) + c` as `a + (b + c)`, which can
//! round differently.
//!
//! Metal builds its shaders with the compiler's fast-math defaults, fused ones
//! included, and inside one kernel the compiler may contract `a·b + c` into a
//! fused multiply-add across what used to be separate kernels. Metal results
//! therefore agree with the host within the usual tolerance rather than
//! exactly — the same promise the unfused Metal kernels make. A program run
//! more than once on Metal is compiled into a kernel of its own rather than
//! interpreted; it calls the interpreter's own functions, so the two agree.
//!
//! # Debugging
//!
//! - A program prints as a disassembly (`{program}`).
//! - [`Program::trace`] runs it unfused, one existing kernel per instruction,
//!   and returns every intermediate as a tensor.
//! - [`set_mode`] / [`with_mode`] turn fusion off for everything on this thread
//!   that runs a program — the optimizers included — so a suspected fusion bug
//!   can be confirmed or ruled out without changing the code under test.
//!
//! # Storage types
//!
//! Every input and output has its own [`DType`], independent of the type the
//! arithmetic runs in. A [`Program<T>`] computes in `T` — `f32` by default, or
//! `f64`, `f16`, `bf16` — loads convert to `T` and stores convert from it, so
//! the compact storage types only change how many bytes cross memory, and `f64`
//! storage and arithmetic give a program the same precision as the unfused
//! `f64` kernels. The Metal shader is compiled for `f32`, `f16` and `bf16`
//! arithmetic, so a `Program<f16>` runs in `half` registers on the GPU; a
//! program in `f64`, or over `f64` storage, runs on the host.

use std::any::TypeId;
use std::cell::Cell;
use std::fmt;
use std::ops::Range;

use half::{bf16, f16};

use super::layout::{Dims, MAX_RANK};
use super::{Analytic, Axis, Backend, BinaryOp, Compare, Host, Kernels, Matrix, Vector};
use crate::counters;
use crate::numbers::Real;
use crate::parallel::Shared;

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

    fn name(self) -> &'static str {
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
    /// [`Tensor::permute`](super::Tensor::permute) reorders a tensor's axes.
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
    fn through(&self, map: Remap) -> Self {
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
    fn dst(&self) -> Option<Reg> {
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
    /// elementwise kernel cannot: build it with [`Builder::build_graph`].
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
    code: Vec<Instr<T>>,
    inputs: Vec<DType>,
    /// Each input slot's shape.
    shapes: Vec<Dims>,
    outputs: Vec<DType>,
    /// The shape of the space, and of every output.
    space: Dims,
    /// Every distinct slot and remap the program loads, in order of first
    /// load: where the kernels find where each reads (see [`Space`]).
    loads: Vec<(u8, Remap)>,
    updated: usize,
    registers: usize,
    /// How many uniforms the program has: the first entries of `named`.
    uniforms: usize,
    /// The value of every named constant the optimizer saw, uniforms first.
    named: Vec<T>,
    /// The instructions whose constants are computed from uniforms, and how.
    bound: Vec<(usize, optimizer::Scalar)>,
    /// The inputs the program computes itself, one per statistic it reads
    /// (see [`Builder::row_statistic`]): input slot `given_inputs() + k` is
    /// statistic `derived[k].1` of each row of input `derived[k].0`.
    derived: Vec<(u8, RowStatistic)>,
    /// The space as the kernels walk it when every operand is read in order —
    /// the usual case, which then costs a run nothing to work out — without
    /// and with the last axis kept as the row.
    in_order: [Space; 2],
}

/// The storage type that holds a `T` exactly.
fn dtype_of<T: 'static>() -> DType {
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
/// the program reads as one value per row — see [`Builder::row_statistic`].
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
fn fits(remap: Remap, space: &[usize], input: &[usize]) -> bool {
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
    fn with_statistics(mut self, derived: Vec<(u8, RowStatistic)>) -> Result<Self, ProgramError> {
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
    /// [`Builder::uniform`]). Empty for a hand-written program.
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
                    None => (0, super::layout::contiguous_strides(dims)),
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

// ---- building programs --------------------------------------------------------

/// A scalar value inside a [`Builder`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScalarVar {
    id: usize,
    dtype: DType,
}

/// A vector value inside a [`Builder`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct VectorVar {
    id: usize,
    shape: usize,
    dtype: DType,
}

/// A matrix value inside a [`Builder`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MatrixVar {
    id: usize,
    shape: (usize, usize),
    dtype: DType,
}

/// A tensor value inside a [`Builder`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorVar {
    id: usize,
    shape: Dims,
    dtype: DType,
}

/// The declaration of an input or an in-place tensor: its storage type and
/// its shape.
///
/// A program runs over the shape its outputs have, which the shapes of the
/// values it stores broadcast to. [`Program::run`] checks every operand
/// against its declaration.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Decl<'a> {
    /// One element.
    Scalar { dtype: DType },
    /// `shape` elements along one axis.
    Vector { dtype: DType, shape: usize },
    /// A `rows × cols` matrix.
    Matrix { dtype: DType, shape: (usize, usize) },
    /// A tensor of up to [`MAX_RANK`] axes.
    Tensor { dtype: DType, shape: &'a [usize] },
}

impl<'a> Decl<'a> {
    /// The declaration for a tensor of `dims`: a scalar for none, a vector for
    /// one, a matrix for two and a tensor beyond.
    pub fn of(dtype: DType, dims: &'a [usize]) -> Self {
        match *dims {
            [] => Decl::Scalar { dtype },
            [len] => Decl::Vector { dtype, shape: len },
            [rows, cols] => Decl::Matrix {
                dtype,
                shape: (rows, cols),
            },
            _ => Decl::Tensor { dtype, shape: dims },
        }
    }

    pub fn scalar(dtype: DType) -> Self {
        Decl::Scalar { dtype }
    }

    pub fn vector(dtype: DType, len: usize) -> Self {
        Decl::Vector { dtype, shape: len }
    }

    pub fn matrix(dtype: DType, shape: (usize, usize)) -> Self {
        Decl::Matrix { dtype, shape }
    }

    pub fn tensor(dtype: DType, shape: &'a [usize]) -> Self {
        Decl::Tensor { dtype, shape }
    }

    /// The storage type.
    pub fn dtype(&self) -> DType {
        match *self {
            Decl::Scalar { dtype }
            | Decl::Vector { dtype, .. }
            | Decl::Matrix { dtype, .. }
            | Decl::Tensor { dtype, .. } => dtype,
        }
    }

    /// How many axes the declared tensor has.
    pub fn rank(&self) -> usize {
        match *self {
            Decl::Scalar { .. } => 0,
            Decl::Vector { .. } => 1,
            Decl::Matrix { .. } => 2,
            Decl::Tensor { shape, .. } => shape.len(),
        }
    }

    /// How many elements the declared tensor holds.
    pub fn elements(&self) -> usize {
        self.dims().iter().product()
    }

    /// The axes' lengths.
    #[track_caller]
    fn dims(&self) -> Dims {
        match *self {
            Decl::Scalar { .. } => Dims::default(),
            Decl::Vector { shape, .. } => Dims::new(&[shape], "declaration"),
            Decl::Matrix { shape, .. } => Dims::new(&[shape.0, shape.1], "declaration"),
            Decl::Tensor { shape, .. } => Dims::new(shape, "declaration"),
        }
    }
}

/// A value inside a [`Builder`]: written once, read any number of times.
///
/// It knows its shape. A declared input has the shape it was declared with.
/// The result of an operation on two values has the shape they broadcast to,
/// as NumPy broadcasts: aligned at their last axes, where a missing axis or an
/// axis of one repeats. [`Builder::permute`] and [`Builder::broadcast_to`]
/// reshape one explicitly. Shapes that cannot be combined panic when the
/// operation is built, not when the program is run.
///
/// The variant follows the shape's axes: none is a scalar, one a vector, two a
/// matrix and more a tensor. A value computed from a declared tensor stays a
/// tensor whatever its axes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Var {
    Scalar(ScalarVar),
    Vector(VectorVar),
    Matrix(MatrixVar),
    Tensor(TensorVar),
}

impl Var {
    fn new(id: usize, meta: Meta) -> Var {
        let Meta {
            dims,
            dtype,
            tensor,
        } = meta;
        match *dims {
            _ if tensor || dims.len() > 2 => Var::Tensor(TensorVar {
                id,
                shape: dims,
                dtype,
            }),
            [] => Var::Scalar(ScalarVar { id, dtype }),
            [len] => Var::Vector(VectorVar {
                id,
                shape: len,
                dtype,
            }),
            [rows, cols] => Var::Matrix(MatrixVar {
                id,
                shape: (rows, cols),
                dtype,
            }),
            _ => unreachable!("matched above"),
        }
    }

    fn id(&self) -> usize {
        match *self {
            Var::Scalar(v) => v.id,
            Var::Vector(v) => v.id,
            Var::Matrix(v) => v.id,
            Var::Tensor(v) => v.id,
        }
    }

    /// The type the value is read in: the storage type it was declared with,
    /// or for a computed value the program's own element type.
    pub fn dtype(&self) -> DType {
        match *self {
            Var::Scalar(v) => v.dtype,
            Var::Vector(v) => v.dtype,
            Var::Matrix(v) => v.dtype,
            Var::Tensor(v) => v.dtype,
        }
    }

    /// The axes' lengths: none for a scalar.
    pub fn shape(&self) -> Vec<usize> {
        match *self {
            Var::Scalar(_) => Vec::new(),
            Var::Vector(v) => vec![v.shape],
            Var::Matrix(v) => vec![v.shape.0, v.shape.1],
            Var::Tensor(v) => v.shape.to_vec(),
        }
    }
}

/// What the builder knows of a value.
#[derive(Copy, Clone, Debug)]
struct Meta {
    dims: Dims,
    dtype: DType,
    /// Whether the value is of a declared tensor.
    tensor: bool,
}

#[derive(Copy, Clone, Debug)]
enum Node<T> {
    /// Input `slot` read through a remap from the value's axes to the input's.
    Load(u8, Remap),
    Const(T),
    /// Uniform number `k`, in declaration order.
    Uniform(usize),
    Binary(BinaryOp, usize, usize),
    Unary(Analytic, usize),
    Cmp(Compare, usize, usize),
    /// The matrix product of two matrices.
    MatMul(usize, usize),
    /// The dot products of two values along their last axis, after they
    /// broadcast together.
    Dot(usize, usize),
    /// A product's value — a [`MatMul`](Node::MatMul) or a
    /// [`Dot`](Node::Dot) — read through a remap from this value's axes to
    /// the product's.
    View(usize, Remap),
}

/// Assembles a [`Program`] from single-assignment values, allocating registers.
///
/// Declare read-only inputs with [`input`](Self::input), in-place tensors with
/// [`update`](Self::update) — which returns the tensor's current value, to be
/// given its new one with [`set`](Self::set) — and fresh outputs with
/// [`output`](Self::output). The operations are emitted in the order they were
/// built; loads of the same input through the same remap are shared.
///
/// Every value has a shape (see [`Var`]). The program runs over the shape its
/// stored values broadcast to, and an operand is read in place however it is
/// permuted or broadcast: [`permute`](Self::permute) and
/// [`broadcast_to`](Self::broadcast_to) only change where each element is
/// read from.
///
/// [`matmul`](Self::matmul) and [`dot`](Self::dot) are not elementwise: a
/// builder that uses them builds a [`Graph`] of several kernels with
/// [`build_graph`](Self::build_graph), the elementwise work around each
/// product fused into it.
///
/// `T` is the element type the program will compute in, and is normally inferred
/// from the first constant or the tensors the program runs over.
#[derive(Clone, Debug)]
pub struct Builder<T = f32> {
    nodes: Vec<Node<T>>,
    /// What is known of each node's value.
    meta: Vec<Meta>,
    /// Each given input's storage type and shape.
    inputs: Vec<(DType, Dims)>,
    /// Each in-place tensor's storage type, shape and new value.
    updates: Vec<(DType, Dims, Option<Var>)>,
    outputs: Vec<(DType, Var)>,
    /// The node each slot is loaded by through each remap, as a value of each
    /// shape.
    loads: std::collections::HashMap<(u8, Remap, Dims), usize>,
    /// The node each node is when its axes are read through a remap as a
    /// value of a shape.
    reindexed: std::collections::HashMap<(usize, Remap, Dims), usize>,
    /// Each uniform's initial value, in declaration order.
    uniforms: Vec<T>,
    /// The row statistics the program reads, in declaration order: the input
    /// slot each is of, and which.
    derived: Vec<(u8, RowStatistic)>,
}

impl<T: Real> Default for Builder<T> {
    fn default() -> Self {
        Builder {
            nodes: Vec::new(),
            meta: Vec::new(),
            inputs: Vec::new(),
            updates: Vec::new(),
            outputs: Vec::new(),
            loads: std::collections::HashMap::new(),
            reindexed: std::collections::HashMap::new(),
            uniforms: Vec::new(),
            derived: Vec::new(),
        }
    }
}

impl<T: Real> Builder<T> {
    pub fn new() -> Self {
        Self::default()
    }

    fn node(&mut self, node: Node<T>, meta: Meta) -> usize {
        self.nodes.push(node);
        self.meta.push(meta);
        self.nodes.len() - 1
    }

    fn var(&self, id: usize) -> Var {
        Var::new(id, self.meta[id])
    }

    /// A value the same everywhere, in the program's own type.
    fn everywhere(&self) -> Meta {
        Meta {
            dims: Dims::default(),
            dtype: dtype_of::<T>(),
            tensor: false,
        }
    }

    /// The node loading `slot` through `remap`, made if there is none yet.
    fn load(&mut self, slot: u8, remap: Remap, meta: Meta) -> usize {
        if let Some(&id) = self.loads.get(&(slot, remap, meta.dims)) {
            return id;
        }
        let id = self.node(Node::Load(slot, remap), meta);
        self.loads.insert((slot, remap, meta.dims), id);
        id
    }

    /// Declare a read-only input. Inputs are numbered in declaration order.
    #[track_caller]
    pub fn input(&mut self, decl: Decl) -> Var {
        let dims = decl.dims();
        self.inputs.push((decl.dtype(), dims));
        let slot = (self.inputs.len() - 1) as u8;
        let meta = Meta {
            dims,
            dtype: decl.dtype(),
            tensor: matches!(decl, Decl::Tensor { .. }),
        };
        let id = self.load(slot, Remap::identity(dims.len()), meta);
        self.var(id)
    }

    /// A statistic of each row of `input` — the values along its last axis —
    /// as a value with that axis of length one, which repeats along the row
    /// when combined with one of the input's shape. `input` must be a value an
    /// [`input`](Self::input) returned, of the program's whole space.
    ///
    /// The program computes it from the input itself: running the program is
    /// running [`Kernels::matrix_axis_moments`] along [`Axis::Rows`] on the
    /// input, its leading axes folded into rows, converted to `T`, and passing
    /// the result as another input. On the host that is what happens, so the
    /// program fused and unfused agree bit for bit. On Metal a program that has
    /// run before is one kernel, with each row's statistics and then its
    /// elements computed by one SIMD group — so a layer norm reads its input
    /// once, and writes only its result.
    ///
    /// ```
    /// use tensorcrate::tensors::fused::{Builder, DType, Decl, RowStatistic};
    /// use tensorcrate::tensors::Matrix;
    ///
    /// // (x − mean) / sqrt(deviations / n), each row.
    /// let mut b = Builder::<f32>::new();
    /// let x = b.input(Decl::matrix(DType::F32, (2, 2)));
    /// let mean = b.row_statistic(x, RowStatistic::Mean);
    /// let deviations = b.row_statistic(x, RowStatistic::Deviations);
    /// let variance = b.scale(deviations, 0.5);
    /// let deviation = b.unary(tensorcrate::tensors::Analytic::Sqrt, variance);
    /// let centered = b.sub(x, mean);
    /// let normalized = b.div(centered, deviation);
    /// b.output(normalized, DType::F32);
    /// let program = b.build().unwrap();
    ///
    /// let x = Matrix::from_rows([[1.0f32, 3.0], [10.0, 20.0]]);
    /// let y = program.run(&[&x], &mut []).remove(0).into_matrix::<f32>();
    /// assert_eq!(y.to_rows(), [[-1.0, 1.0], [-1.0, 1.0]]);
    /// ```
    ///
    /// # Panics
    ///
    /// If `input` is not a value an [`input`](Self::input) returned, or has no
    /// axes.
    #[track_caller]
    pub fn row_statistic(&mut self, input: Var, statistic: RowStatistic) -> Var {
        let slot = match self.nodes[input.id()] {
            Node::Load(slot, remap)
                if usize::from(slot) < MAX_INPUTS
                    && remap.is_identity()
                    && !self.meta[input.id()].dims.is_empty() =>
            {
                slot
            }
            _ => panic!("fused builder: a row statistic is of a value `input` returned"),
        };
        let index = match self.derived.iter().position(|&d| d == (slot, statistic)) {
            Some(index) => index,
            None => {
                self.derived.push((slot, statistic));
                self.derived.len() - 1
            }
        };
        let of = self.meta[input.id()];
        let dims = of.dims.with(of.dims.len() - 1, 1);
        let meta = Meta {
            dims,
            dtype: dtype_of::<T>(),
            tensor: of.tensor,
        };
        // Numbered after the given inputs in `build`, once their count is known.
        let id = self.load(
            (2 * MAX_INPUTS + index) as u8,
            Remap::identity(dims.len()),
            meta,
        );
        self.var(id)
    }

    /// Declare a tensor updated in place and return its current value. It
    /// must have the shape of the program's space.
    #[track_caller]
    pub fn update(&mut self, decl: Decl) -> Var {
        let dims = decl.dims();
        self.updates.push((decl.dtype(), dims, None));
        // The final slot number is only known once every input is declared, so
        // update slots are numbered from the top of the range and renumbered in
        // `build`.
        let slot = (MAX_INPUTS + self.updates.len() - 1) as u8;
        let meta = Meta {
            dims,
            dtype: decl.dtype(),
            tensor: matches!(decl, Decl::Tensor { .. }),
        };
        let id = self.load(slot, Remap::identity(dims.len()), meta);
        self.var(id)
    }

    /// Give in-place tensor `index` (in [`update`](Self::update) order) its
    /// new value, which broadcasts to its shape.
    pub fn set(&mut self, index: usize, value: Var) {
        self.updates[index].2 = Some(value);
    }

    /// Store `value` to a fresh output of type `dtype`, of the program's space,
    /// which `value` broadcasts to. Outputs are numbered in declaration order,
    /// after the in-place tensors.
    pub fn output(&mut self, value: Var, dtype: DType) {
        self.outputs.push((dtype, value));
    }

    pub fn constant(&mut self, value: T) -> Var {
        let meta = self.everywhere();
        let id = self.node(Node::Const(value), meta);
        self.var(id)
    }

    /// A constant that can be changed after the program is built: the same for
    /// every element, like [`constant`](Self::constant), but set again with
    /// [`Program::set_uniform`] at the index this is (uniforms are numbered in
    /// declaration order) without building the program again.
    ///
    /// This is what lets a program be built once and run with new scalars every
    /// time — an optimizer's step size, or a bias correction that changes with
    /// the step count. Arithmetic on uniforms and constants alone is folded
    /// into the program's constants, so it runs once per
    /// [`set_uniform`](Program::set_uniform), in the program's element type,
    /// rather than once per element.
    pub fn uniform(&mut self, value: T) -> Var {
        self.uniforms.push(value);
        let index = self.uniforms.len() - 1;
        let meta = self.everywhere();
        let id = self.node(Node::Uniform(index), meta);
        self.var(id)
    }

    /// What a value computed from `a` and `b` is: of the shape they broadcast
    /// to.
    #[track_caller]
    fn join(&self, a: Var, b: Var) -> Meta {
        let (x, y) = (self.meta[a.id()], self.meta[b.id()]);
        let dims = super::layout::broadcast_shape(&x.dims, &y.dims).unwrap_or_else(|| {
            panic!(
                "fused builder: shapes {:?} and {:?} do not broadcast together",
                x.dims, y.dims
            )
        });
        Meta {
            dims,
            dtype: dtype_of::<T>(),
            tensor: x.tensor || y.tensor,
        }
    }

    #[track_caller]
    pub fn binary(&mut self, op: BinaryOp, a: Var, b: Var) -> Var {
        let meta = self.join(a, b);
        let id = self.node(Node::Binary(op, a.id(), b.id()), meta);
        self.var(id)
    }

    #[track_caller]
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        self.binary(BinaryOp::Add, a, b)
    }

    #[track_caller]
    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        self.binary(BinaryOp::Sub, a, b)
    }

    #[track_caller]
    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        self.binary(BinaryOp::Mul, a, b)
    }

    #[track_caller]
    pub fn div(&mut self, a: Var, b: Var) -> Var {
        self.binary(BinaryOp::Div, a, b)
    }

    /// `a · factor`, the fused form of a scalar broadcast.
    pub fn scale(&mut self, a: Var, factor: T) -> Var {
        let factor = self.constant(factor);
        self.mul(a, factor)
    }

    /// `a + offset`.
    pub fn shift(&mut self, a: Var, offset: T) -> Var {
        let offset = self.constant(offset);
        self.add(a, offset)
    }

    pub fn unary(&mut self, op: Analytic, a: Var) -> Var {
        let meta = Meta {
            dtype: dtype_of::<T>(),
            ..self.meta[a.id()]
        };
        let id = self.node(Node::Unary(op, a.id()), meta);
        self.var(id)
    }

    #[track_caller]
    pub fn compare(&mut self, op: Compare, a: Var, b: Var) -> Var {
        let meta = self.join(a, b);
        let id = self.node(Node::Cmp(op, a.id(), b.id()), meta);
        self.var(id)
    }

    /// The matrix product `a·b` of an `m × k` matrix and a `k × n` one: an
    /// `m × n` matrix.
    ///
    /// A product is not elementwise, so a builder that uses one builds a
    /// [`Graph`] with [`build_graph`](Self::build_graph). Elementwise work
    /// that reads the product is fused into the product's kernel as its
    /// epilogue, and an operand computed elementwise is computed by a kernel
    /// of its own first — or by the epilogue of the product it is computed
    /// from.
    ///
    /// ```
    /// use tensorcrate::tensors::fused::{Builder, DType, Decl};
    /// use tensorcrate::tensors::{Compare, Matrix, Vector};
    ///
    /// // relu(x·w + bias): one product, the rest its epilogue.
    /// let mut b = Builder::<f32>::new();
    /// let x = b.input(Decl::matrix(DType::F32, (2, 2)));
    /// let w = b.input(Decl::matrix(DType::F32, (2, 2)));
    /// let bias = b.input(Decl::vector(DType::F32, 2));
    /// let product = b.matmul(x, w);
    /// let shifted = b.add(product, bias);
    /// let zero = b.constant(0.0);
    /// let relu = b.compare(Compare::Max, shifted, zero);
    /// b.output(relu, DType::F32);
    /// let layer = b.build_graph().unwrap();
    /// assert_eq!(layer.kernels(), 1);
    ///
    /// let x = Matrix::from_rows([[1.0f32, 2.0], [3.0, 4.0]]);
    /// let w = Matrix::from_rows([[1.0f32, -1.0], [0.0, 1.0]]);
    /// let bias = Vector::new([0.5f32, -2.5]);
    /// let y = layer.run(&[&x, &w, &bias], &mut []).remove(0).into_matrix::<f32>();
    /// assert_eq!(y.to_rows(), [[1.5, 0.0], [3.5, 0.0]]);
    /// ```
    ///
    /// # Panics
    ///
    /// If either operand is not a matrix, or their inner dimensions differ.
    #[track_caller]
    pub fn matmul(&mut self, a: Var, b: Var) -> Var {
        let (x, y) = (self.meta[a.id()], self.meta[b.id()]);
        let fits = x.dims.len() == 2 && y.dims.len() == 2 && x.dims[1] == y.dims[0];
        assert!(
            fits,
            "fused builder: cannot multiply a {:?} value by a {:?} one as matrices",
            x.dims, y.dims
        );
        let meta = Meta {
            dims: Dims::new(&[x.dims[0], y.dims[1]], "fused builder"),
            dtype: dtype_of::<T>(),
            tensor: x.tensor || y.tensor,
        };
        let id = self.node(Node::MatMul(a.id(), b.id()), meta);
        self.var(id)
    }

    /// The dot products of `a` and `b` along their last axis, after they
    /// broadcast together: of two vectors, a scalar; of a `rows × n` matrix
    /// and an `n`-vector, the `rows` dot products of each row with it.
    ///
    /// A dot product is not elementwise, so a builder that uses one builds a
    /// [`Graph`] with [`build_graph`](Self::build_graph). The products of the
    /// elements, and the elementwise work they are computed from, are fused
    /// into the kernel that sums them: on Metal they are never stored.
    ///
    /// ```
    /// use tensorcrate::tensors::fused::{Builder, DType, Decl};
    /// use tensorcrate::tensors::{Matrix, Vector};
    ///
    /// // Each row of x, scaled by two, dotted with v.
    /// let mut b = Builder::<f32>::new();
    /// let x = b.input(Decl::matrix(DType::F32, (2, 3)));
    /// let v = b.input(Decl::vector(DType::F32, 3));
    /// let doubled = b.scale(x, 2.0);
    /// let dots = b.dot(doubled, v);
    /// b.output(dots, DType::F32);
    /// let graph = b.build_graph().unwrap();
    ///
    /// let x = Matrix::from_rows([[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    /// let v = Vector::new([1.0f32, 0.0, -1.0]);
    /// let y = graph.run(&[&x, &v], &mut []).remove(0).into_vector::<f32>();
    /// assert_eq!(y.to_vec(), [-4.0, -4.0]);
    /// ```
    ///
    /// # Panics
    ///
    /// If `a` and `b` do not broadcast together, or broadcast to a scalar.
    #[track_caller]
    pub fn dot(&mut self, a: Var, b: Var) -> Var {
        let joined = self.join(a, b);
        assert!(
            !joined.dims.is_empty(),
            "fused builder: a dot product needs an axis to sum along"
        );
        let meta = Meta {
            dims: joined.dims.removed(joined.dims.len() - 1),
            ..joined
        };
        let id = self.node(Node::Dot(a.id(), b.id()), meta);
        self.var(id)
    }

    /// `x` with its axes reordered: axis `k` of the result is axis `axes[k]`
    /// of `x`, as [`Tensor::permute`](super::Tensor::permute) reorders a
    /// tensor's. Nothing moves: every input `x` is computed from is read
    /// through the permutation instead.
    ///
    /// ```
    /// use tensorcrate::tensors::fused::{Builder, DType, Decl};
    /// use tensorcrate::tensors::Tensor;
    ///
    /// // y[i, j, k] = x[j, k, i] + 1.
    /// let mut b = Builder::<f32>::new();
    /// let x = b.input(Decl::tensor(DType::F32, &[2, 3, 4]));
    /// let moved = b.permute(x, &[2, 0, 1]);
    /// let y = b.shift(moved, 1.0);
    /// b.output(y, DType::F32);
    /// let program = b.build().unwrap();
    /// assert_eq!(program.space(), [4, 2, 3]);
    ///
    /// let x = Tensor::<f32>::from_vec(&[2, 3, 4], (0..24).map(|v| v as f32).collect::<Vec<_>>());
    /// let y = program.run(&[&x], &mut []).remove(0).into_tensor::<f32>();
    /// assert_eq!(y.get(&[3, 1, 2]), Some(x.get(&[1, 2, 3]).unwrap() + 1.0));
    /// ```
    ///
    /// # Panics
    ///
    /// If `axes` is not a permutation of `x`'s axes.
    #[track_caller]
    pub fn permute(&mut self, x: Var, axes: &[usize]) -> Var {
        let dims = self.meta[x.id()].dims;
        let mut seen = [false; MAX_RANK];
        let permutation = axes.len() == dims.len()
            && axes
                .iter()
                .all(|&axis| axis < dims.len() && !std::mem::replace(&mut seen[axis], true));
        assert!(
            permutation,
            "fused builder: {axes:?} is not a permutation of the axes of a {dims:?} value"
        );
        let shape: Vec<usize> = axes.iter().map(|&axis| dims[axis]).collect();
        let id = self.reindex(
            x.id(),
            Remap::permute(axes),
            Dims::new(&shape, "fused builder"),
        );
        self.var(id)
    }

    /// `x` with axes `a` and `b` swapped: a matrix's transpose for `(0, 1)`.
    ///
    /// # Panics
    ///
    /// If either axis is not one of `x`'s.
    #[track_caller]
    pub fn transpose(&mut self, x: Var, a: usize, b: usize) -> Var {
        let rank = self.meta[x.id()].dims.len();
        assert!(
            a < rank && b < rank,
            "fused builder: axes {a} and {b} of a value of {rank} axes"
        );
        let mut axes: Vec<usize> = (0..rank).collect();
        axes.swap(a, b);
        self.permute(x, &axes)
    }

    /// `x` repeated to `shape`, as NumPy broadcasts: aligned at the last axes,
    /// where every axis `x` lacks, and every axis of one it has, repeats.
    ///
    /// Operations broadcast their operands to a common shape anyway; this is
    /// for a value that should take a shape it would not otherwise, such as a
    /// column vector stored as a vector: `broadcast_to(permute(…))`, or an
    /// output larger than everything it is computed from.
    ///
    /// # Panics
    ///
    /// If `x` does not broadcast to `shape`.
    #[track_caller]
    pub fn broadcast_to(&mut self, x: Var, shape: &[usize]) -> Var {
        let dims = self.meta[x.id()].dims;
        let fits = super::layout::broadcast_shape(&dims, shape)
            .is_some_and(|common| common.as_slice() == shape);
        assert!(
            fits,
            "fused builder: a {dims:?} value does not broadcast to {shape:?}"
        );
        let shift = shape.len() - dims.len();
        let axes: Vec<Option<usize>> = (0..shape.len()).map(|k| k.checked_sub(shift)).collect();
        let id = self.reindex(x.id(), Remap::new(&axes), Dims::new(shape, "fused builder"));
        self.var(id)
    }

    /// Node `id` as a value of shape `dims`, its axis `k` being axis `map[k]`
    /// of the node's own value or, where `map` names none, repeating it: every
    /// load it is computed from read through `map`.
    fn reindex(&mut self, id: usize, map: Remap, dims: Dims) -> usize {
        if let Some(&found) = self.reindexed.get(&(id, map, dims)) {
            return found;
        }
        let meta = Meta {
            dims,
            ..self.meta[id]
        };
        let found = match self.nodes[id] {
            Node::Load(slot, remap) => self.load(slot, remap.through(map), meta),
            Node::Const(_) | Node::Uniform(_) => id,
            Node::Binary(op, a, b) => {
                let (a, b) = (
                    self.operand(a, id, map, dims),
                    self.operand(b, id, map, dims),
                );
                self.rebuilt(id, Node::Binary(op, a, b), meta)
            }
            Node::Unary(op, a) => {
                let a = self.operand(a, id, map, dims);
                self.rebuilt(id, Node::Unary(op, a), meta)
            }
            Node::Cmp(op, a, b) => {
                let (a, b) = (
                    self.operand(a, id, map, dims),
                    self.operand(b, id, map, dims),
                );
                self.rebuilt(id, Node::Cmp(op, a, b), meta)
            }
            // A product's value is computed whole, then read through the
            // remap like an input.
            Node::MatMul(..) | Node::Dot(..) => self.node(Node::View(id, map), meta),
            Node::View(of, remap) => self.node(Node::View(of, remap.through(map)), meta),
        };
        self.reindexed.insert((id, map, dims), found);
        found
    }

    /// Operand `a` of node `of`, reindexed as `of` is by `map` to `dims`. The
    /// operand's axes are aligned with the last of `of`'s, as broadcasting
    /// aligns them.
    fn operand(&mut self, a: usize, of: usize, map: Remap, dims: Dims) -> usize {
        let shift = self.meta[of].dims.len() - self.meta[a].dims.len();
        let axes: Vec<Option<usize>> = (0..map.rank())
            .map(|k| map.axis(k).and_then(|axis| axis.checked_sub(shift)))
            .collect();
        self.reindex(a, Remap::new(&axes), dims)
    }

    /// `node` in place of node `id`: `id` itself if `node` is what it already
    /// is.
    fn rebuilt(&mut self, id: usize, node: Node<T>, meta: Meta) -> usize {
        let same = match (self.nodes[id], node) {
            (Node::Binary(_, a, b), Node::Binary(_, x, y))
            | (Node::Cmp(_, a, b), Node::Cmp(_, x, y)) => (a, b) == (x, y),
            (Node::Unary(_, a), Node::Unary(_, x)) => a == x,
            _ => false,
        };
        if same && self.meta[id].dims == meta.dims {
            id
        } else {
            self.node(node, meta)
        }
    }

    /// Optimize, allocate registers and validate, with this thread's
    /// [`Algebra`] and the [`CostModel::BALANCED`] cost model — a program is
    /// built before anyone knows which backend will run it.
    ///
    /// The values are compiled to the cheapest equivalent program the
    /// optimizer finds (see [`build_with`](Self::build_with)), which never
    /// costs more than the operations in the order they were built.
    pub fn build(self) -> Result<Program<T>, ProgramError> {
        self.build_with(&CostModel::BALANCED, algebra())
    }

    /// [`build`](Self::build) under a cost model and algebra of your choosing.
    ///
    /// The optimizer considers equivalent programs — common subexpressions
    /// merged, exact identities applied, associative chains regrouped when
    /// `algebra` allows, constants and loads recomputed rather than held, and
    /// many instruction orders — and keeps the one with the lowest
    ///
    /// ```text
    /// C = α · instructions + β · peak registers + γ · critical path
    ///   + δ · memory traffic + ε · special operations
    /// ```
    ///
    /// under `model`, among those that fit [`REGISTERS`] and
    /// [`MAX_INSTRUCTIONS`]. Plans are cached per thread by the program's
    /// structure, with constants as placeholders, so a program rebuilt every
    /// step with new constants — an optimizer's — is optimized once.
    pub fn build_with(
        mut self,
        model: &CostModel,
        algebra: Algebra,
    ) -> Result<Program<T>, ProgramError> {
        // The given inputs, then the statistics, then the in-place tensors.
        let given = self.inputs.len();
        let fresh_inputs = given + self.derived.len();
        let slot_of = |slot: u8| -> u8 {
            let slot = usize::from(slot);
            if slot >= 2 * MAX_INPUTS {
                (given + slot - 2 * MAX_INPUTS) as u8
            } else if slot >= MAX_INPUTS {
                (fresh_inputs + slot - MAX_INPUTS) as u8
            } else {
                slot as u8
            }
        };

        // Stores, in-place tensors first.
        let mut stores: Vec<(Var, u8)> = Vec::new();
        for (index, &(_, _, value)) in self.updates.iter().enumerate() {
            let Some(value) = value else {
                return Err(ProgramError::OutputNotStoredOnce {
                    output: index as u8,
                });
            };
            stores.push((value, index as u8));
        }
        for (index, &(_, value)) in self.outputs.iter().enumerate() {
            stores.push((value, (self.updates.len() + index) as u8));
        }

        // The space: the shape every stored value and in-place tensor
        // broadcasts to.
        let mut space = Dims::default();
        for (index, &(_, dims, _)) in self.updates.iter().enumerate() {
            space = super::layout::broadcast_shape(&space, &dims).ok_or(
                ProgramError::ShapeMismatch {
                    slot: fresh_inputs + index,
                },
            )?;
        }
        for &(value, output) in &stores {
            space = super::layout::broadcast_shape(&space, &self.meta[value.id()].dims)
                .ok_or(ProgramError::OutputShape { output })?;
        }

        // Every stored value as a value of the space, so that each load reads
        // its input through a remap from the space's axes.
        let roots: Vec<(usize, u8)> = stores
            .iter()
            .map(|&(value, output)| {
                let rank = self.meta[value.id()].dims.len();
                let shift = space.len() - rank;
                let axes: Vec<Option<usize>> =
                    (0..space.len()).map(|k| k.checked_sub(shift)).collect();
                (self.reindex(value.id(), Remap::new(&axes), space), output)
            })
            .collect();

        // The nodes the stores read, in order: operands come before the nodes
        // that read them.
        let mut reached = vec![false; self.nodes.len()];
        let mut pending: Vec<usize> = roots.iter().map(|&(id, _)| id).collect();
        while let Some(id) = pending.pop() {
            if std::mem::replace(&mut reached[id], true) {
                continue;
            }
            match self.nodes[id] {
                Node::Binary(_, a, b) | Node::Cmp(_, a, b) => pending.extend([a, b]),
                Node::Unary(_, a) => pending.push(a),
                Node::Load(..) | Node::Const(_) | Node::Uniform(_) => {}
                Node::MatMul(..) | Node::Dot(..) | Node::View(..) => {
                    return Err(ProgramError::NotElementwise);
                }
            }
        }

        let mut dtypes: Vec<DType> = self.inputs.iter().map(|&(dtype, _)| dtype).collect();
        let mut dims: Vec<Dims> = self.inputs.iter().map(|&(_, dims)| dims).collect();
        for _ in &self.derived {
            dtypes.push(dtype_of::<T>());
            dims.push(space.with(space.len().saturating_sub(1), 1));
        }
        for &(dtype, shape, _) in &self.updates {
            dtypes.push(dtype);
            dims.push(shape);
        }
        let mut outputs: Vec<DType> = self.updates.iter().map(|&(dtype, ..)| dtype).collect();
        outputs.extend(self.outputs.iter().map(|&(dtype, _)| dtype));
        if dtypes.len() > MAX_INPUTS {
            return Err(ProgramError::TooManyInputs(dtypes.len()));
        }

        // Uniforms are the first named constants, each its own name whatever
        // its value; the ordinary constants are named after them. Each distinct
        // slot and remap is a load of its own, which the optimizer sees as a
        // remap code.
        let uniforms = self.uniforms.len();
        let mut constants: Vec<T> = self.uniforms.clone();
        let mut loads: Vec<(u8, Remap)> = Vec::new();
        let mut position = vec![usize::MAX; self.nodes.len()];
        let mut nodes = Vec::new();
        for id in (0..self.nodes.len()).filter(|&id| reached[id]) {
            let at = |operand: usize| position[operand];
            let node = match self.nodes[id] {
                Node::Load(slot, remap) => {
                    let load = (slot_of(slot), remap);
                    let code = match loads.iter().position(|&known| known == load) {
                        Some(code) => code,
                        None => {
                            loads.push(load);
                            loads.len() - 1
                        }
                    };
                    let code = u8::try_from(code).map_err(|_| ProgramError::TooManyLoads(code))?;
                    optimizer::Node::Load {
                        slot: load.0,
                        remap: code,
                    }
                }
                Node::Const(value) => {
                    optimizer::Node::Const(placeholder(value, &mut constants, uniforms))
                }
                Node::Uniform(index) => {
                    optimizer::Node::Const(optimizer::Scalar::Named(index as u32))
                }
                Node::Binary(op, a, b) => optimizer::Node::Binary(bin(op), at(a), at(b)),
                Node::Unary(op, a) => optimizer::Node::Unary(optimizer::Function(op as u16), at(a)),
                Node::Cmp(op, a, b) => optimizer::Node::Cmp(cmp(op), at(a), at(b)),
                Node::MatMul(..) | Node::Dot(..) | Node::View(..) => {
                    unreachable!("refused above")
                }
            };
            position[id] = nodes.len();
            nodes.push(node);
        }
        if loads.len() > MAX_LOADS {
            return Err(ProgramError::TooManyLoads(loads.len()));
        }
        let graph = optimizer::Graph {
            nodes,
            stores: roots
                .iter()
                .map(|&(id, output)| optimizer::Store {
                    value: position[id],
                    output,
                })
                .collect(),
            input_bytes: dtypes.iter().map(|dtype| dtype.size() as u8).collect(),
            output_bytes: outputs.iter().map(|dtype| dtype.size() as u8).collect(),
        };
        let optimized = optimized(graph, model, algebra)?;
        let code = optimized
            .iter()
            .map(|instr| lower(instr, &constants, &loads))
            .collect();
        let decls: Vec<Decl<'_>> = dtypes
            .iter()
            .zip(&dims)
            .map(|(&dtype, dims)| Decl::of(dtype, dims))
            .collect();
        let program = Program::new(&space, code, decls, outputs, self.updates.len())?;
        let mut program = program.with_statistics(self.derived)?;
        // The constants that depend on a uniform, to compute again when one is set.
        program.bound = optimized
            .iter()
            .enumerate()
            .filter_map(|(at, instr)| match instr {
                optimizer::Instr::Const { value, .. } if names_below(value, uniforms) => {
                    Some((at, value.clone()))
                }
                _ => None,
            })
            .collect();
        program.named = constants;
        program.uniforms = uniforms;
        Ok(program)
    }
}

mod graph;
pub use graph::Graph;

// ---- optimization -----------------------------------------------------------------

use tensorcrate_fusion as optimizer;
pub use tensorcrate_fusion::{Cost, CostModel, Latency};

/// Which rewrites the program optimizer may make.
///
/// Every program built with a [`Builder`], and every kernel `math!` fuses, is
/// optimized; this says whether results may change by rounding in exchange.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub enum Algebra {
    /// Only rewrites that leave every result bit-identical to the operations
    /// as built: merging common subexpressions, exact identities such as
    /// `x · 1 = x`, reordering, and register choices.
    Exact,
    /// Also regroup associative chains — `(a + b) + c` as `a + (b + c)`,
    /// `a / b / c` as `a / (b · c)`, constants gathered and folded — when that
    /// is cheaper. Results may differ from the operations as built by
    /// rounding. The default.
    #[default]
    Reassociate,
}

thread_local! {
    static ALGEBRA: Cell<Algebra> = const { Cell::new(Algebra::Reassociate) };
    /// Optimized programs, by structure.
    static PLANS: std::cell::RefCell<std::collections::HashMap<PlanKey, Vec<optimizer::Instr>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// This thread's [`Algebra`].
pub fn algebra() -> Algebra {
    ALGEBRA.with(Cell::get)
}

/// Set this thread's [`Algebra`].
pub fn set_algebra(algebra: Algebra) {
    ALGEBRA.with(|cell| cell.set(algebra));
}

/// Run `f` with this thread's [`Algebra`] set to `algebra`, restoring the
/// previous one afterwards — even if `f` panics.
pub fn with_algebra<R>(algebra: Algebra, f: impl FnOnce() -> R) -> R {
    struct Restore(Algebra);
    impl Drop for Restore {
        fn drop(&mut self) {
            set_algebra(self.0);
        }
    }
    let _restore = Restore(self::algebra());
    set_algebra(algebra);
    f()
}

/// A program's structure, constants abstracted, and how it is optimized.
#[derive(Clone, PartialEq, Eq, Hash)]
struct PlanKey {
    graph: optimizer::Graph,
    reassociate: bool,
    model: [u64; 11],
}

fn model_bits(model: &CostModel) -> [u64; 11] {
    let l = &model.latency;
    [
        model.alpha,
        model.beta,
        model.gamma,
        model.delta,
        model.epsilon,
        l.load,
        l.constant,
        l.arithmetic,
        l.divide,
        l.sqrt,
        l.transcendental,
    ]
    .map(f64::to_bits)
}

/// Programs kept per thread before the cache starts over.
const PLAN_CACHE: usize = 512;

/// The optimized code for `graph`, from the cache if its structure has been
/// seen.
fn optimized(
    graph: optimizer::Graph,
    model: &CostModel,
    algebra: Algebra,
) -> Result<Vec<optimizer::Instr>, ProgramError> {
    let key = PlanKey {
        graph,
        reassociate: algebra == Algebra::Reassociate,
        model: model_bits(model),
    };
    if let Some(code) = PLANS.with(|plans| plans.borrow().get(&key).cloned()) {
        return Ok(code);
    }
    let options = optimizer::Options {
        model: *model,
        reassociate: key.reassociate,
        max_registers: REGISTERS,
        max_instructions: MAX_INSTRUCTIONS,
        ..optimizer::Options::default()
    };
    let plan =
        optimizer::optimize(&key.graph, &options).map_err(|_| ProgramError::TooManyRegisters)?;
    PLANS.with(|plans| {
        let mut plans = plans.borrow_mut();
        if plans.len() >= PLAN_CACHE {
            plans.clear();
        }
        plans.insert(key, plan.code.clone());
    });
    Ok(plan.code)
}

/// The optimizer's view of a constant. Zeros and ones are kept as literals —
/// the identities the optimizer applies depend on them — and every other value
/// is a placeholder numbered by its distinct bits, so programs that differ only
/// in such constants share a plan.
fn placeholder<T: Real>(value: T, constants: &mut Vec<T>, uniforms: usize) -> optimizer::Scalar {
    let wide = value.into_f64();
    if wide == 0.0 || wide == 1.0 || wide == -1.0 {
        return optimizer::Scalar::literal(wide);
    }
    let bits = wide.to_bits();
    // A uniform equal to it is not the same constant: the uniform may change.
    let found = constants[uniforms..]
        .iter()
        .position(|c| c.into_f64().to_bits() == bits)
        .map(|index| uniforms + index);
    let index = match found {
        Some(index) => index,
        None => {
            constants.push(value);
            constants.len() - 1
        }
    };
    optimizer::Scalar::Named(index as u32)
}

/// Whether `scalar` reads any named constant below `limit` — a uniform.
fn names_below(scalar: &optimizer::Scalar, limit: usize) -> bool {
    match scalar {
        optimizer::Scalar::Literal(_) => false,
        optimizer::Scalar::Named(index) => (*index as usize) < limit,
        optimizer::Scalar::Binary(_, a, b) => names_below(a, limit) || names_below(b, limit),
    }
}

/// A constant's value in `T`, its folds evaluated as the unfused kernels would
/// combine them.
fn evaluate<T: Real>(scalar: &optimizer::Scalar, constants: &[T]) -> T {
    match scalar {
        optimizer::Scalar::Literal(bits) => T::from_f64(f64::from_bits(*bits)),
        optimizer::Scalar::Named(index) => constants[*index as usize],
        optimizer::Scalar::Binary(op, a, b) => scalar_binary(
            binary_op(*op),
            evaluate(a, constants),
            evaluate(b, constants),
        ),
    }
}

fn bin(op: BinaryOp) -> optimizer::Bin {
    optimizer::Bin::from_code(op as u16).expect("the operation codes agree")
}

fn binary_op(op: optimizer::Bin) -> BinaryOp {
    BinaryOp::try_from(op as u16).expect("the operation codes agree")
}

fn cmp(op: Compare) -> optimizer::Cmp {
    optimizer::Cmp::from_code(op as u16).expect("the comparison codes agree")
}

/// An optimized instruction as one of ours. A load's remap code is its index
/// in `loads`.
fn lower<T: Real>(instr: &optimizer::Instr, constants: &[T], loads: &[(u8, Remap)]) -> Instr<T> {
    match *instr {
        optimizer::Instr::Load { dst, slot, remap } => Instr::Load {
            dst,
            input: slot,
            remap: loads[usize::from(remap)].1,
        },
        optimizer::Instr::Const { dst, ref value } => Instr::Const {
            dst,
            value: evaluate(value, constants),
        },
        optimizer::Instr::Binary { dst, op, a, b } => Instr::Binary {
            dst,
            op: binary_op(op),
            a,
            b,
        },
        optimizer::Instr::Unary { dst, function, a } => Instr::Unary {
            dst,
            op: Analytic::try_from(function.0).expect("the function codes agree"),
            a,
        },
        optimizer::Instr::Cmp { dst, op, a, b } => Instr::Cmp {
            dst,
            op: Compare::try_from(op as u16).expect("the comparison codes agree"),
            a,
            b,
        },
        optimizer::Instr::Store { src, output } => Instr::Store { src, output },
    }
}

impl<T: Real> Program<T> {
    /// What this program costs under `model`, as it stands: its instructions
    /// in their order and registers.
    pub fn cost(&self, model: &CostModel) -> Cost {
        let mut nodes = Vec::with_capacity(self.code.len());
        let mut stores = Vec::new();
        let mut value_of = [usize::MAX; REGISTERS];
        for instr in &self.code {
            let read = |reg: Reg| value_of[usize::from(reg)];
            let node = match *instr {
                Instr::Load { input, remap, .. } => optimizer::Node::Load {
                    slot: input,
                    remap: self.load_index(input, remap) as u8,
                },
                Instr::Const { .. } => optimizer::Node::Const(optimizer::Scalar::Named(0)),
                Instr::Binary { op, a, b, .. } => {
                    optimizer::Node::Binary(bin(op), read(a), read(b))
                }
                Instr::Unary { op, a, .. } => {
                    optimizer::Node::Unary(optimizer::Function(op as u16), read(a))
                }
                Instr::Cmp { op, a, b, .. } => optimizer::Node::Cmp(cmp(op), read(a), read(b)),
                Instr::Store { src, output } => {
                    stores.push(optimizer::Store {
                        value: read(src),
                        output,
                    });
                    continue;
                }
            };
            nodes.push(node);
            if let Some(dst) = instr.dst() {
                value_of[usize::from(dst)] = nodes.len() - 1;
            }
        }
        optimizer::cost(
            &optimizer::Graph {
                nodes,
                stores,
                input_bytes: self.inputs.iter().map(|dtype| dtype.size() as u8).collect(),
                output_bytes: self
                    .outputs
                    .iter()
                    .map(|dtype| dtype.size() as u8)
                    .collect(),
            },
            model,
        )
    }
}

// ---- operands -----------------------------------------------------------------

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for half::f16 {}
    impl Sealed for half::bf16 {}
}

/// An element type a program can load and store: the four [`Real`] types.
pub trait Element: Real + sealed::Sealed {
    const DTYPE: DType;

    #[doc(hidden)]
    fn source<B: Backend>(storage: &B::Storage<Self>) -> SourceData<'_, B>;

    #[doc(hidden)]
    fn sink<B: Backend>(storage: &mut B::Storage<Self>) -> SinkData<'_, B>;

    #[doc(hidden)]
    fn unwrap<B: Backend>(fresh: Fresh<B>) -> Option<B::Storage<Self>>;
}

macro_rules! element {
    ($ty:ty, $variant:ident) => {
        impl Element for $ty {
            const DTYPE: DType = DType::$variant;

            fn source<B: Backend>(storage: &B::Storage<Self>) -> SourceData<'_, B> {
                SourceData::$variant(storage)
            }

            fn sink<B: Backend>(storage: &mut B::Storage<Self>) -> SinkData<'_, B> {
                SinkData::$variant(storage)
            }

            fn unwrap<B: Backend>(fresh: Fresh<B>) -> Option<B::Storage<Self>> {
                match fresh {
                    Fresh::$variant(storage) => Some(storage),
                    _ => None,
                }
            }
        }
    };
}

element!(f32, F32);
element!(f16, F16);
element!(bf16, Bf16);
element!(f64, F64);

/// Borrowed storage of one of the [`DType`]s.
#[doc(hidden)]
pub enum SourceData<'a, B: Backend> {
    F32(&'a B::Storage<f32>),
    F16(&'a B::Storage<f16>),
    Bf16(&'a B::Storage<bf16>),
    F64(&'a B::Storage<f64>),
}

// Shared references whatever `B` is, so copyable without `B: Copy`.
impl<B: Backend> Clone for SourceData<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for SourceData<'_, B> {}

/// Mutably borrowed storage of one of the [`DType`]s.
#[doc(hidden)]
pub enum SinkData<'a, B: Backend> {
    F32(&'a mut B::Storage<f32>),
    F16(&'a mut B::Storage<f16>),
    Bf16(&'a mut B::Storage<bf16>),
    F64(&'a mut B::Storage<f64>),
}

/// Owned storage of one of the [`DType`]s, as a program allocates it.
#[doc(hidden)]
pub enum Fresh<B: Backend> {
    F32(B::Storage<f32>),
    F16(B::Storage<f16>),
    Bf16(B::Storage<bf16>),
    F64(B::Storage<f64>),
}

/// A program input: storage and its length.
#[doc(hidden)]
pub struct Source<'a, B: Backend> {
    pub data: SourceData<'a, B>,
    /// The elements the source holds: its length, or a view's rows times its
    /// columns.
    pub len: usize,
    /// Where the elements lie in `data`, if not simply in order from its
    /// start.
    pub view: Option<View>,
}

/// An in-place program operand: storage and its length.
#[doc(hidden)]
pub struct Sink<'a, B: Backend> {
    pub data: SinkData<'a, B>,
    pub len: usize,
}

impl<B: Backend> Source<'_, B> {
    /// Another handle on the same storage.
    pub(crate) fn reborrow(&self) -> Source<'_, B> {
        Source {
            data: self.data,
            len: self.len,
            view: self.view,
        }
    }

    fn dtype(&self) -> DType {
        match self.data {
            SourceData::F32(_) => DType::F32,
            SourceData::F16(_) => DType::F16,
            SourceData::Bf16(_) => DType::Bf16,
            SourceData::F64(_) => DType::F64,
        }
    }

    /// The storage, if it holds `T`s.
    fn typed<T: 'static>(&self) -> Option<&B::Storage<T>> {
        fn cast<B: Backend, U: 'static, T: 'static>(
            storage: &B::Storage<U>,
        ) -> Option<&B::Storage<T>> {
            // SAFETY: `U` is `T`, so the two storage types are one type.
            (TypeId::of::<U>() == TypeId::of::<T>())
                .then(|| unsafe { &*(storage as *const B::Storage<U>).cast::<B::Storage<T>>() })
        }
        match self.data {
            SourceData::F32(storage) => cast::<B, f32, T>(storage),
            SourceData::F16(storage) => cast::<B, f16, T>(storage),
            SourceData::Bf16(storage) => cast::<B, bf16, T>(storage),
            SourceData::F64(storage) => cast::<B, f64, T>(storage),
        }
    }

    pub(crate) fn slice(&self) -> Slice<'_> {
        match self.data {
            SourceData::F32(storage) => Slice::F32(B::as_slice(storage)),
            SourceData::F16(storage) => Slice::F16(B::as_slice(storage)),
            SourceData::Bf16(storage) => Slice::Bf16(B::as_slice(storage)),
            SourceData::F64(storage) => Slice::F64(B::as_slice(storage)),
        }
    }
}

impl<B: Backend> Sink<'_, B> {
    fn dtype(&self) -> DType {
        match self.data {
            SinkData::F32(_) => DType::F32,
            SinkData::F16(_) => DType::F16,
            SinkData::Bf16(_) => DType::Bf16,
            SinkData::F64(_) => DType::F64,
        }
    }

    pub(crate) fn slice(&mut self) -> SliceMut<'_> {
        match &mut self.data {
            SinkData::F32(storage) => SliceMut::F32(B::as_mut_slice(storage)),
            SinkData::F16(storage) => SliceMut::F16(B::as_mut_slice(storage)),
            SinkData::Bf16(storage) => SliceMut::Bf16(B::as_mut_slice(storage)),
            SinkData::F64(storage) => SliceMut::F64(B::as_mut_slice(storage)),
        }
    }

    fn as_source(&self) -> Source<'_, B> {
        let data = match &self.data {
            SinkData::F32(storage) => SourceData::F32(&**storage),
            SinkData::F16(storage) => SourceData::F16(&**storage),
            SinkData::Bf16(storage) => SourceData::Bf16(&**storage),
            SinkData::F64(storage) => SourceData::F64(&**storage),
        };
        Source {
            data,
            len: self.len,
            view: None,
        }
    }

    /// Replace the storage with a program's result of the same type.
    fn replace(&mut self, fresh: Fresh<B>) {
        match (&mut self.data, fresh) {
            (SinkData::F32(storage), Fresh::F32(value)) => **storage = value,
            (SinkData::F16(storage), Fresh::F16(value)) => **storage = value,
            (SinkData::Bf16(storage), Fresh::Bf16(value)) => **storage = value,
            (SinkData::F64(storage), Fresh::F64(value)) => **storage = value,
            _ => unreachable!("in-place types are checked against the program"),
        }
    }
}

/// A tensor a [`Program`] can read: a [`Vector`], a [`Matrix`] — read in
/// row-major order — or a [`MatrixView`] of one, of any [`Element`] type.
pub trait Fusable<B: Backend> {
    #[doc(hidden)]
    fn source(&self) -> Source<'_, B>;

    /// The tensor's shape, if it has one beyond its length — a matrix's or a
    /// view's.
    #[doc(hidden)]
    fn shape(&self) -> Option<(usize, usize)> {
        None
    }

    /// The tensor itself, for a [`Graph`] to hand to a product kernel that
    /// takes a [`Matrix`] — when it is one. Anything else is copied into one.
    #[doc(hidden)]
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }
}

/// A tensor a [`Program`] can also update in place: a [`Vector`], a
/// [`Matrix`] or a [`Tensor`](super::Tensor), which own their elements. A
/// view cannot be updated.
pub trait FusableMut<B: Backend>: Fusable<B> {
    #[doc(hidden)]
    fn sink(&mut self) -> Sink<'_, B>;
}

/// A tensor of elements `T` a [`Program`] can read: a [`Vector`], a [`Matrix`]
/// or a [`MatrixView`] of `T`. It is [`Fusable`] with the element type in the
/// type, for an interface that needs a particular one — an optimizer's
/// gradient, which must be of the parameters' type.
pub trait FusableOf<T, B: Backend>: Fusable<B> {}

impl<T: Element, B: Backend> FusableOf<T, B> for Vector<T, B> {}
impl<T: Element, B: Backend> FusableOf<T, B> for Matrix<T, B> {}
impl<T: Element, B: Backend> FusableOf<T, B> for MatrixView<'_, T, B> {}

impl<T: Element, B: Backend> Fusable<B> for Vector<T, B> {
    fn source(&self) -> Source<'_, B> {
        Source {
            data: T::source::<B>(self.storage()),
            len: self.len(),
            view: None,
        }
    }
}

impl<T: Element, B: Backend> FusableMut<B> for Vector<T, B> {
    fn sink(&mut self) -> Sink<'_, B> {
        let len = self.len();
        Sink {
            data: T::sink::<B>(self.storage_mut()),
            len,
        }
    }
}

impl<T: Element, B: Backend> Fusable<B> for Matrix<T, B> {
    fn source(&self) -> Source<'_, B> {
        Source {
            data: T::source::<B>(self.storage()),
            len: self.rows() * self.cols(),
            view: None,
        }
    }

    fn shape(&self) -> Option<(usize, usize)> {
        Some(Matrix::shape(self))
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
}

impl<T: Element, B: Backend> FusableMut<B> for Matrix<T, B> {
    fn sink(&mut self) -> Sink<'_, B> {
        let len = self.rows() * self.cols();
        Sink {
            data: T::sink::<B>(self.storage_mut()),
            len,
        }
    }
}

// ---- views ----------------------------------------------------------------------

/// Where the elements of a strided source lie in its storage: element
/// `[i₀, …]` of a source of shape `dims` is storage element
/// `offset + Σ iₖ·strides[k]`.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct View {
    pub(crate) offset: usize,
    pub(crate) dims: Dims,
    pub(crate) strides: Dims,
}

impl View {
    pub(crate) fn new(offset: usize, dims: &[usize], strides: &[usize]) -> Self {
        View {
            offset,
            dims: Dims::new(dims, "view"),
            strides: Dims::new(strides, "view"),
        }
    }

    /// The strides that read this view as a tensor of shape `dims`: its own,
    /// or — for a shape of as many elements — those of the view reshaped to
    /// it, when it can be without moving an element, as a view of whole rows
    /// can, or one that differs only in axes of length one. `None` otherwise.
    pub(crate) fn read_as(&self, dims: &[usize]) -> Option<Dims> {
        if self.dims.as_slice() == dims {
            return Some(self.strides);
        }
        let len = |dims: &[usize]| dims.iter().product::<usize>();
        if len(&self.dims) != len(dims) {
            return None;
        }
        super::layout::reshape_strides(&self.dims, &self.strides, dims)
    }
}

/// A rectangle of a [`Matrix`], read in place — a block of rows and columns,
/// a single row or column, or the whole matrix transposed — without copying
/// it.
///
/// A view is an input to a [`Program`] like any tensor, read through its
/// strides on both backends, so a fused program over part of a matrix costs
/// what it would over a matrix of that part's size. A view of one row or one
/// column also reads as a vector.
///
/// ```
/// use tensorcrate::tensors::fused::{Builder, DType, Decl};
/// use tensorcrate::tensors::Matrix;
///
/// // The middle two columns of each row, plus the matrix's last column.
/// let m = Matrix::from_rows([[1.0f32, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]);
/// let mut b = Builder::<f32>::new();
/// let block = b.input(Decl::matrix(DType::F32, (2, 2)));
/// let last = b.input(Decl::matrix(DType::F32, (2, 1)));
/// let sum = b.add(block, last);
/// b.output(sum, DType::F32);
/// let program = b.build().unwrap();
///
/// let y = program
///     .run(&[&m.view(.., 1..3), &m.column_view(3)], &mut [])
///     .remove(0)
///     .into_matrix::<f32>();
/// assert_eq!(y.to_rows(), [[6.0, 7.0], [14.0, 15.0]]);
/// ```
pub struct MatrixView<'a, T, B: Backend = Host> {
    matrix: &'a Matrix<T, B>,
    view: View,
}

impl<T: Copy + 'static, B: Backend> Matrix<T, B> {
    /// The rows `rows` and columns `cols` of this matrix, read in place.
    ///
    /// # Panics
    ///
    /// If either range reaches past the matrix.
    #[track_caller]
    pub fn view(
        &self,
        rows: impl std::ops::RangeBounds<usize>,
        cols: impl std::ops::RangeBounds<usize>,
    ) -> MatrixView<'_, T, B> {
        let (rows, cols) = (bounds(rows, self.rows()), bounds(cols, self.cols()));
        MatrixView {
            matrix: self,
            view: View::new(
                rows.start * self.cols() + cols.start,
                &[rows.len(), cols.len()],
                &[self.cols(), 1],
            ),
        }
    }

    /// Row `row` of this matrix, read in place: a `1 × cols` view.
    #[track_caller]
    pub fn row_view(&self, row: usize) -> MatrixView<'_, T, B> {
        self.view(row..=row, ..)
    }

    /// Column `col` of this matrix, read in place: a `rows × 1` view.
    #[track_caller]
    pub fn column_view(&self, col: usize) -> MatrixView<'_, T, B> {
        self.view(.., col..=col)
    }

    /// The transpose of this matrix, read in place: a `cols × rows` view.
    pub fn transposed_view(&self) -> MatrixView<'_, T, B> {
        self.view(.., ..).t()
    }
}

/// `range` of `0..len`, checked.
#[track_caller]
fn bounds(range: impl std::ops::RangeBounds<usize>, len: usize) -> Range<usize> {
    use std::ops::Bound;
    let start = match range.start_bound() {
        Bound::Included(&start) => start,
        Bound::Excluded(&start) => start + 1,
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&end) => end + 1,
        Bound::Excluded(&end) => end,
        Bound::Unbounded => len,
    };
    assert!(
        start <= end && end <= len,
        "view: {start}..{end} reaches past an extent of {len}"
    );
    start..end
}

impl<'a, T: Copy + 'static, B: Backend> MatrixView<'a, T, B> {
    pub fn rows(&self) -> usize {
        self.view.dims[0]
    }

    pub fn cols(&self) -> usize {
        self.view.dims[1]
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows(), self.cols())
    }

    /// The rows `rows` and columns `cols` of this view, read in place.
    ///
    /// # Panics
    ///
    /// If either range reaches past the view.
    #[track_caller]
    pub fn view(
        &self,
        rows: impl std::ops::RangeBounds<usize>,
        cols: impl std::ops::RangeBounds<usize>,
    ) -> MatrixView<'a, T, B> {
        let v = self.view;
        let (rows, cols) = (bounds(rows, self.rows()), bounds(cols, self.cols()));
        MatrixView {
            matrix: self.matrix,
            view: View::new(
                v.offset + rows.start * v.strides[0] + cols.start * v.strides[1],
                &[rows.len(), cols.len()],
                &v.strides,
            ),
        }
    }

    /// This view transposed, still in place.
    pub fn t(&self) -> MatrixView<'a, T, B> {
        let v = self.view;
        MatrixView {
            matrix: self.matrix,
            view: View::new(
                v.offset,
                &[v.dims[1], v.dims[0]],
                &[v.strides[1], v.strides[0]],
            ),
        }
    }

    /// The view's elements, copied into a matrix of their own.
    pub fn to_matrix(&self) -> Matrix<T, B> {
        let v = self.view;
        let place = Place::grid(v.offset, v.strides[0], v.strides[1], self.rows());
        Matrix::from_storage(
            self.rows(),
            self.cols(),
            B::gather(self.matrix.storage(), place, self.shape()),
        )
    }
}

impl<T: Element, B: Backend> Fusable<B> for MatrixView<'_, T, B> {
    fn source(&self) -> Source<'_, B> {
        Source {
            data: T::source::<B>(self.matrix.storage()),
            len: self.rows() * self.cols(),
            view: Some(self.view),
        }
    }

    fn shape(&self) -> Option<(usize, usize)> {
        Some(MatrixView::shape(self))
    }
}

/// Where element `(row, col)` of a `rows × cols` walk of a space reads a
/// source: storage element `offset + col·self.col` plus, for the row index
/// split into the axes it folds together, each coordinate times its axis's
/// step. A remap, a view, a permutation and a broadcast of any source are
/// all one of these.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Place {
    pub offset: usize,
    /// The step along a row.
    pub col: usize,
    /// The axes the row index folds together, outermost first: their extents,
    /// whose product is the rows, and their steps.
    pub(crate) lead: u8,
    pub(crate) dims: [usize; MAX_RANK - 1],
    pub(crate) steps: [usize; MAX_RANK - 1],
}

impl Place {
    /// `rows` rows a step of `row` apart, each a step of `col` along.
    pub(crate) fn grid(offset: usize, row: usize, col: usize, rows: usize) -> Place {
        let mut place = Place {
            offset,
            col,
            lead: 1,
            ..Place::default()
        };
        place.dims[0] = rows;
        place.steps[0] = row;
        place
    }

    /// The storage element `(row, col)` reads.
    #[inline]
    pub(crate) fn at(&self, row: usize, col: usize) -> usize {
        let mut at = self.offset + col * self.col;
        let lead = usize::from(self.lead);
        if lead > 0 {
            let mut row = row;
            for k in (1..lead).rev() {
                at += (row % self.dims[k]) * self.steps[k];
                row /= self.dims[k];
            }
            at += row * self.steps[0];
        }
        at
    }

    /// The extents and steps of the walk over a space `cols` wide, as a
    /// strided copy takes them.
    pub(crate) fn layout(&self, cols: usize) -> (Dims, Dims) {
        let lead = usize::from(self.lead);
        let (mut dims, mut steps) = ([0; MAX_RANK], [0; MAX_RANK]);
        dims[..lead].copy_from_slice(&self.dims[..lead]);
        steps[..lead].copy_from_slice(&self.steps[..lead]);
        (dims[lead], steps[lead]) = (cols, self.col);
        (
            Dims::new(&dims[..=lead], "fused load"),
            Dims::new(&steps[..=lead], "fused load"),
        )
    }

    /// Whether the elements of a space `cols` wide lie in order from
    /// `offset`, as an unviewed tensor read without a remap does. The tile
    /// interpreter asks for every tile, so this allocates nothing.
    #[inline]
    pub(crate) fn in_order(&self, cols: usize) -> bool {
        let lead = usize::from(self.lead);
        if cols == 0 || self.dims[..lead].contains(&0) {
            return true;
        }
        if cols != 1 && self.col != 1 {
            return false;
        }
        let mut step = cols;
        for k in (0..lead).rev() {
            if self.dims[k] != 1 && self.steps[k] != step {
                return false;
            }
            step *= self.dims[k];
        }
        true
    }

    /// The last storage element a `rows × cols` space reads, plus one.
    pub(crate) fn end(&self, (rows, cols): (usize, usize)) -> usize {
        if rows == 0 || cols == 0 {
            return self.offset;
        }
        let (dims, steps) = self.layout(cols);
        self.offset
            + dims
                .iter()
                .zip(steps.iter())
                .map(|(&extent, &step)| (extent - 1) * step)
                .sum::<usize>()
            + 1
    }
}

/// The space a program runs over as its kernels walk it: `rows × cols`, every
/// axis but the last folded into the rows — fewer when merging axes allows —
/// and where each of the program's distinct loads reads, in the program's
/// order of them.
#[doc(hidden)]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Space {
    pub shape: (usize, usize),
    pub places: Vec<Place>,
}

impl Space {
    pub(crate) fn len(&self) -> usize {
        self.shape.0 * self.shape.1
    }
}

/// A fresh result of a [`Program`], of the shape of its space.
pub struct Output<B: Backend> {
    shape: Dims,
    data: Fresh<B>,
}

impl<B: Backend> Output<B> {
    pub(crate) fn new(shape: &[usize], data: Fresh<B>) -> Self {
        Output {
            shape: Dims::new(shape, "fused output"),
            data,
        }
    }

    pub fn dtype(&self) -> DType {
        match self.data {
            Fresh::F32(_) => DType::F32,
            Fresh::F16(_) => DType::F16,
            Fresh::Bf16(_) => DType::Bf16,
            Fresh::F64(_) => DType::F64,
        }
    }

    /// The axes' lengths.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The result as a flat vector.
    ///
    /// # Panics
    ///
    /// If the output's storage type is not `T`.
    #[track_caller]
    pub fn into_vector<T: Element>(self) -> Vector<T, B> {
        let dtype = self.dtype();
        let len = self.shape.iter().product();
        match T::unwrap::<B>(self.data) {
            Some(storage) => Vector::from_storage(len, storage),
            None => panic!("fused output is {}, not {}", dtype.name(), T::DTYPE.name()),
        }
    }

    /// The result as a matrix of its last axis by the rest folded together.
    #[track_caller]
    pub fn into_matrix<T: Element>(self) -> Matrix<T, B> {
        let (rows, cols) = match *self.shape {
            [] => (1, 1),
            [ref leading @ .., last] => (leading.iter().product(), last),
        };
        let storage = self.into_vector::<T>().into_storage();
        Matrix::from_storage(rows, cols, storage)
    }

    /// The result as a tensor of its shape.
    #[track_caller]
    pub fn into_tensor<T: Element>(self) -> super::Tensor<T, B> {
        let shape = self.shape;
        super::Tensor::from_vector(&shape, self.into_vector())
    }
}

// ---- fusion on and off ----------------------------------------------------------

/// Whether programs run as one kernel, or as one kernel per instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub enum Mode {
    #[default]
    Fused,
    /// Every instruction becomes the existing [`Kernels`] operation it names,
    /// with every intermediate materialized — what the code did before fusion,
    /// and on the host the exact reference fusion is tested against.
    Unfused,
}

thread_local! {
    static MODE: Cell<Mode> = const { Cell::new(Mode::Fused) };
}

/// This thread's fusion mode.
pub fn mode() -> Mode {
    MODE.with(Cell::get)
}

/// Set this thread's fusion mode.
pub fn set_mode(mode: Mode) {
    MODE.with(|cell| cell.set(mode));
}

/// Run `f` with this thread's fusion mode set to `mode`, restoring the previous
/// one afterwards — even if `f` panics.
pub fn with_mode<R>(mode: Mode, f: impl FnOnce() -> R) -> R {
    struct Restore(Mode);
    impl Drop for Restore {
        fn drop(&mut self) {
            set_mode(self.0);
        }
    }
    let _restore = Restore(self::mode());
    set_mode(mode);
    f()
}

// ---- unfused evaluation -----------------------------------------------------------

/// A register's contents in unfused evaluation. Constants stay scalars so that
/// an operation with one becomes the scalar broadcast kernel, which is what the
/// unfused code called.
enum Register<B: Backend, T: Real> {
    Scalar(T),
    Tensor(Matrix<T, B>),
}

impl<B: Kernels<T>, T: Real> Register<B, T> {
    /// The value as a tensor of its own, filling a constant out to the shape.
    fn materialize(&self, (rows, cols): (usize, usize)) -> Matrix<T, B> {
        match self {
            Register::Scalar(value) => Matrix::filled(rows, cols, *value),
            Register::Tensor(tensor) => tensor.to_backend::<B>(),
        }
    }
}

/// Evaluate one instruction with the unfused kernels.
///
/// `load` reads an input slot through a remap. A store changes no register and
/// is left to the caller; everything else writes its destination, whose new
/// value is returned.
fn step<'r, B: Kernels<T>, T: Real>(
    instr: &Instr<T>,
    registers: &'r mut [Option<Register<B, T>>],
    load: impl FnOnce(usize, Remap) -> Matrix<T, B>,
) -> Option<&'r Register<B, T>> {
    let value = {
        let get = |reg: Reg| {
            registers[usize::from(reg)]
                .as_ref()
                .expect("programs are validated")
        };
        match *instr {
            Instr::Load { input, remap, .. } => Register::Tensor(load(usize::from(input), remap)),
            Instr::Const { value, .. } => Register::Scalar(value),
            Instr::Binary { op, a, b, .. } => match (get(a), get(b)) {
                (Register::Scalar(a), Register::Scalar(b)) => {
                    Register::Scalar(scalar_binary(op, *a, *b))
                }
                (Register::Tensor(a), Register::Scalar(b)) => {
                    Register::Tensor(B::matrix_broadcast(a, *b, op, false))
                }
                (Register::Scalar(a), Register::Tensor(b)) => {
                    Register::Tensor(B::matrix_broadcast(b, *a, op, true))
                }
                (Register::Tensor(a), Register::Tensor(b)) => {
                    Register::Tensor(B::matrix_elementwise(a, b, op))
                }
            },
            Instr::Unary { op, a, .. } => match get(a) {
                Register::Scalar(a) => Register::Scalar(op.value(*a)),
                Register::Tensor(a) => Register::Tensor(B::matrix_unary(a, op)),
            },
            Instr::Cmp { op, a, b, .. } => match (get(a), get(b)) {
                (Register::Scalar(a), Register::Scalar(b)) => Register::Scalar(op.value(*a, *b)),
                (Register::Tensor(a), Register::Scalar(b)) => {
                    Register::Tensor(B::matrix_compare_scalar(a, *b, op, false))
                }
                (Register::Scalar(a), Register::Tensor(b)) => {
                    Register::Tensor(B::matrix_compare_scalar(b, *a, op, true))
                }
                (Register::Tensor(a), Register::Tensor(b)) => {
                    Register::Tensor(B::matrix_compare(a, b, op))
                }
            },
            Instr::Store { .. } => return None,
        }
    };
    let dst = usize::from(instr.dst().expect("every instruction but a store writes"));
    registers[dst] = Some(value);
    registers[dst].as_ref()
}

/// A load as unfused kernels: convert if needed, then copy the elements
/// `place` reads into order — a transpose, a permutation, or a stack of copies
/// for a broadcast.
fn load_unfused<B: Kernels<T>, T: Real>(
    source: &Source<'_, B>,
    (rows, cols): (usize, usize),
    place: Place,
) -> Matrix<T, B> {
    // An input already of the program's type is copied on its own backend —
    // on Metal, on the GPU — rather than read back through the CPU, which on a
    // device would wait for every queued kernel.
    let widened = match source.typed::<T>() {
        Some(_) => None,
        None => Some(B::store(&source.slice().widen::<T>())),
    };
    let storage = widened
        .as_ref()
        .or(source.typed::<T>())
        .expect("one of the two");
    let stored = if source.view.is_none() && place.offset == 0 && place.in_order(cols) {
        B::duplicate(storage)
    } else {
        // A view, a permutation or a broadcast: every element copied into
        // place, exactly.
        B::gather(storage, place, (rows, cols))
    };
    Matrix::from_storage(rows, cols, stored)
}

/// `storage` reinterpreted as storage of `U`, when `T` is `U`.
fn retype<B: Backend, T: 'static, U: 'static>(
    storage: B::Storage<T>,
) -> Result<B::Storage<U>, B::Storage<T>> {
    if TypeId::of::<T>() != TypeId::of::<U>() {
        return Err(storage);
    }
    let storage = std::mem::ManuallyDrop::new(storage);
    // SAFETY: `T` is `U`, so the two storage types are one type; the value is
    // moved, since the original is never dropped.
    Ok(unsafe { std::mem::transmute_copy::<B::Storage<T>, B::Storage<U>>(&storage) })
}

fn scalar_binary<T: Real>(op: BinaryOp, a: T, b: T) -> T {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Rem => a % b,
    }
}

/// Convert a `T` tensor to an output's storage type.
fn narrow<B: Kernels<T>, T: Real>(tensor: Matrix<T, B>, dtype: DType) -> Fresh<B> {
    let storage = tensor.into_storage();
    // Storage of the program's own type is the result as it stands.
    let storage = match dtype {
        DType::F32 => retype::<B, T, f32>(storage).map(Fresh::F32),
        DType::F16 => retype::<B, T, f16>(storage).map(Fresh::F16),
        DType::Bf16 => retype::<B, T, bf16>(storage).map(Fresh::Bf16),
        DType::F64 => retype::<B, T, f64>(storage).map(Fresh::F64),
    };
    let storage = match storage {
        Ok(fresh) => return fresh,
        Err(storage) => storage,
    };
    let values = B::as_slice(&storage);
    match dtype {
        DType::F32 => Fresh::F32(B::from_vec(convert(values))),
        DType::F16 => Fresh::F16(B::from_vec(convert(values))),
        DType::Bf16 => Fresh::Bf16(B::from_vec(convert(values))),
        DType::F64 => Fresh::F64(B::from_vec(convert(values))),
    }
}

/// Run a program as one existing kernel per instruction.
fn unfused<B: Kernels<T>, T: Real>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, B>],
    updated: &mut [Sink<'_, B>],
) -> Vec<Fresh<B>> {
    let shape = space.shape;
    let fresh_inputs = program.fresh_inputs();
    let mut registers: Vec<Option<Register<B, T>>> = (0..REGISTERS).map(|_| None).collect();
    let mut stored: Vec<Option<Fresh<B>>> = (0..program.outputs.len()).map(|_| None).collect();
    for instr in &program.code {
        if let Instr::Store { src, output } = *instr {
            let value = registers[usize::from(src)]
                .as_ref()
                .expect("programs are validated")
                .materialize(shape);
            let output = usize::from(output);
            stored[output] = Some(narrow(value, program.outputs[output]));
            continue;
        }
        step::<B, T>(instr, &mut registers, |slot, remap| {
            let place = space.places[program.load_index(slot as u8, remap)];
            if slot < fresh_inputs {
                load_unfused(&inputs[slot], shape, place)
            } else {
                load_unfused(&updated[slot - fresh_inputs].as_source(), shape, place)
            }
        });
    }

    let mut stored = stored.into_iter().map(|value| value.expect("validated"));
    for sink in updated.iter_mut() {
        sink.replace(stored.next().expect("validated"));
    }
    stored.collect()
}

// ---- element conversion ---------------------------------------------------------

/// `values` as `U`s: a copy when the types are the same, and otherwise one
/// rounding per element, through the exact `f64` widening.
fn convert<T: Real, U: Real>(values: &[T]) -> Vec<U> {
    match same::<T, U>(values) {
        Some(values) => values.to_vec(),
        None => {
            let mut out = vec![U::zero(); values.len()];
            convert_into(values, &mut out);
            out
        }
    }
}

/// Convert `values` into `out`, element for element.
fn convert_into<T: Real, U: Real>(values: &[T], out: &mut [U]) {
    match same::<T, U>(values) {
        Some(values) => out.copy_from_slice(values),
        None if crate::compact::convert(values, out) => {}
        None => {
            for (out, &x) in out.iter_mut().zip(values) {
                *out = U::from_f64(x.into_f64());
            }
        }
    }
}

/// `&[T]` as `&[U]` when they are the same type. A no-op conversion is the
/// common case — `f32` data under `f32` arithmetic — and this is what keeps it
/// a `memcpy`.
fn same<T: 'static, U: 'static>(values: &[T]) -> Option<&[U]> {
    // SAFETY: equal `TypeId`s mean one type, so the layouts are identical.
    (TypeId::of::<T>() == TypeId::of::<U>())
        .then(|| unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<U>(), values.len()) })
}

/// The mutable form of [`same`].
#[cfg_attr(
    not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))),
    allow(dead_code)
)]
fn same_mut<T: 'static, U: 'static>(values: &mut [T]) -> Option<&mut [U]> {
    // SAFETY: as in `same`.
    (TypeId::of::<T>() == TypeId::of::<U>()).then(|| unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<U>(), values.len())
    })
}

// ---- the host tile interpreter ------------------------------------------------

/// The fewest elements per tile. Sixteen registers of this many `f32`s plus a
/// spare fill 68 KB, which stays in an Apple-silicon L1 and a typical x86 L2.
const TILE: usize = 1024;

/// The most elements per tile.
const MAX_TILE: usize = 16 * 1024;

/// The scratch a tile's registers may fill. A program with few registers gets
/// longer tiles inside this budget, which spreads the per-tile cost of
/// interpreting — a dozen nanoseconds — over more elements: a one-operation
/// program over a long tensor otherwise pays it often enough to show.
const TILE_BYTES: usize = 64 * 1024;

thread_local! {
    /// The interpreter's register tiles, kept between programs so that a small
    /// one does not pay for allocating and zeroing them every time.
    static SCRATCH: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` over `len` scratch elements of `T`. Their values are whatever the
/// last program left — every bit pattern is a valid float, and the interpreter
/// writes a tile before it reads it.
fn with_scratch<T: Real, R>(len: usize, f: impl FnOnce(&mut [T]) -> R) -> R {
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
fn tile_len<T>(physical: usize, len: usize) -> usize {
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

    fn widen<T: Real>(&self) -> Vec<T> {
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
enum Window {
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
fn allocate<T>(program: &Program<T>, len: usize) -> Vec<Owned> {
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

enum Owned {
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
fn single_operation<T: Real>(
    _program: &Program<T>,
    _inputs: &[Slice<'_>],
    _outputs: &mut [SliceMut<'_>],
) -> bool {
    // Without the SIMD tier the interpreter's kernels are the scalar loops,
    // and there is nothing faster to hand the operation to.
    false
}

#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn single_operation<T: Real>(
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
                    direct::broadcast(values, value, op, a == c, out)
                }
                Instr::Cmp { op, a, b, .. } if (a, b) == (x, c) || (a, b) == (c, x) => {
                    direct::compare_scalar(values, value, op, a == c, out)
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
                    direct::elementwise(xs, ys, op, out)
                }
                Instr::Binary { op, a, b, .. } if (a, b) == (y, x) => {
                    direct::elementwise(ys, xs, op, out)
                }
                Instr::Cmp { op, a, b, .. } if (a, b) == (x, y) => direct::compare(xs, ys, op, out),
                Instr::Cmp { op, a, b, .. } if (a, b) == (y, x) => direct::compare(ys, xs, op, out),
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
fn interpret<T: Real>(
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
const PARALLEL_WORK: usize = 64 * 1024;

/// The fewest elements worth giving a thread however costly each is: a
/// shorter tensor is likely still in the calling core's cache, and splitting
/// it would only move it to other cores.
const PARALLEL_ELEMENTS: usize = 8 * 1024;

/// The fewest elements of `program` worth giving a thread: a whole number of
/// tiles, more of them the cheaper each element is.
fn parallel_grain<T>(program: &Program<T>, tile_len: usize) -> usize {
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
fn run_tiles<T: Real>(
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
struct Plan {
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
fn commit<T: Real>(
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

/// The per-tile kernels: the SIMD tier where the build has one for the element
/// type, and otherwise the scalar definitions the SIMD kernels are tested
/// against.
mod kernel {
    use super::super::{Analytic, BinaryOp, Compare};
    use super::{Real, scalar_binary};
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    use super::{same, same_mut};

    pub fn elementwise<T: Real>(a: &[T], b: &[T], op: BinaryOp, out: &mut [T]) {
        if crate::compact::elementwise(a, b, op, out) {
            return;
        }
        #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
        if op != BinaryOp::Rem {
            if let (Some(a), Some(b), Some(out)) = (
                same::<T, f32>(a),
                same::<T, f32>(b),
                same_mut::<T, f32>(out),
            ) {
                return crate::simd::f32k::elementwise(a, b, op, out);
            }
            if let (Some(a), Some(b), Some(out)) = (
                same::<T, f64>(a),
                same::<T, f64>(b),
                same_mut::<T, f64>(out),
            ) {
                return crate::simd::f64k::elementwise(a, b, op, out);
            }
        }
        for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
            *out = scalar_binary(op, a, b);
        }
    }

    pub fn broadcast<T: Real>(
        values: &[T],
        scalar: T,
        op: BinaryOp,
        scalar_left: bool,
        out: &mut [T],
    ) {
        if crate::compact::broadcast(values, scalar, op, scalar_left, out) {
            return;
        }
        #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
        if op != BinaryOp::Rem {
            if let (Some(values), Some(scalar), Some(out)) = (
                same::<T, f32>(values),
                same::<T, f32>(std::slice::from_ref(&scalar)),
                same_mut::<T, f32>(out),
            ) {
                return crate::simd::f32k::broadcast(values, scalar[0], op, scalar_left, out);
            }
            if let (Some(values), Some(scalar), Some(out)) = (
                same::<T, f64>(values),
                same::<T, f64>(std::slice::from_ref(&scalar)),
                same_mut::<T, f64>(out),
            ) {
                return crate::simd::f64k::broadcast(values, scalar[0], op, scalar_left, out);
            }
        }
        for (out, &x) in out.iter_mut().zip(values) {
            *out = if scalar_left {
                scalar_binary(op, scalar, x)
            } else {
                scalar_binary(op, x, scalar)
            };
        }
    }

    pub fn compare<T: Real>(a: &[T], b: &[T], op: Compare, out: &mut [T]) {
        if crate::compact::compare(a, b, op, out) {
            return;
        }
        #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            if let (Some(a), Some(b), Some(out)) = (
                same::<T, f32>(a),
                same::<T, f32>(b),
                same_mut::<T, f32>(out),
            ) {
                return crate::simd::f32k::compare(a, b, op, out);
            }
            if let (Some(a), Some(b), Some(out)) = (
                same::<T, f64>(a),
                same::<T, f64>(b),
                same_mut::<T, f64>(out),
            ) {
                return crate::simd::f64k::compare(a, b, op, out);
            }
        }
        for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
            *out = op.value(a, b);
        }
    }

    pub fn compare_scalar<T: Real>(
        values: &[T],
        scalar: T,
        op: Compare,
        scalar_left: bool,
        out: &mut [T],
    ) {
        if crate::compact::compare_scalar(values, scalar, op, scalar_left, out) {
            return;
        }
        #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            if let (Some(values), Some(scalar), Some(out)) = (
                same::<T, f32>(values),
                same::<T, f32>(std::slice::from_ref(&scalar)),
                same_mut::<T, f32>(out),
            ) {
                return crate::simd::f32k::compare_scalar(values, scalar[0], op, scalar_left, out);
            }
            if let (Some(values), Some(scalar), Some(out)) = (
                same::<T, f64>(values),
                same::<T, f64>(std::slice::from_ref(&scalar)),
                same_mut::<T, f64>(out),
            ) {
                return crate::simd::f64k::compare_scalar(values, scalar[0], op, scalar_left, out);
            }
        }
        for (out, &x) in out.iter_mut().zip(values) {
            *out = if scalar_left {
                op.value(scalar, x)
            } else {
                op.value(x, scalar)
            };
        }
    }

    /// `sqrt` is correctly rounded in hardware, so its vector form is exact; the
    /// other functions are the vectorized `vmath` ones, which the unfused
    /// kernels use too.
    pub fn unary<T: Real>(values: &[T], op: Analytic, out: &mut [T]) {
        if op == Analytic::Sqrt && crate::compact::sqrt(values, out) {
            return;
        }
        #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
        if op == Analytic::Sqrt {
            if let (Some(values), Some(out)) = (same::<T, f32>(values), same_mut::<T, f32>(out)) {
                return crate::simd::f32k::sqrt(values, out);
            }
            if let (Some(values), Some(out)) = (same::<T, f64>(values), same_mut::<T, f64>(out)) {
                return crate::simd::f64k::sqrt(values, out);
            }
        }
        crate::vmath::unary_slice(op, values, out);
    }
}

/// `product` as input 0, then `inputs`.
fn with_product<'a, T: Element, B: Backend>(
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
    if super::simd_dispatch::sums_in_bands::<T>(rows, cols) {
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
                    super::simd_dispatch::dot_rows(values, &ones, totals);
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
        super::simd_dispatch::accumulate_rows(&ones[..band], values, &mut totals);
    }
    Vector::new(totals)
}

/// The [`Metal`](super::Metal) entry point for [`Kernels::fused`]: one
/// dispatch of the bytecode shader. A non-resident operand or an instruction
/// without a shader implementation is rejected rather than interpreted on the
/// Host.
///
/// The shader is compiled once per [`MetalElement`](crate::metal::MetalElement)
/// and the program's own `T` picks the instance, so a `Program<f16>` runs in
/// `half` registers on the GPU just as it runs in `f16` tiles on the host.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn metal<T: crate::metal::MetalElement>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, super::Metal>],
    updated: &mut [Sink<'_, super::Metal>],
) -> Vec<Fresh<super::Metal>> {
    super::require_metal("fused program", resident(program, space, inputs, updated))
}

/// The [`Metal`](super::Metal) entry point for
/// [`Kernels::fused_with_statistics`]: one kernel over whole rows when every
/// operand is device-resident and the program has a kernel of its own, and
/// otherwise the statistics and then [`metal`].
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn metal_with_statistics<T: crate::metal::MetalElement>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, super::Metal>],
    updated: &mut [Sink<'_, super::Metal>],
) -> Vec<Fresh<super::Metal>> {
    if let Some(fresh) = resident_rows(program, space, inputs, updated) {
        return fresh;
    }
    let statistics = row_statistics(program, space, inputs);
    let mut all: Vec<Source<'_, super::Metal>> = inputs.iter().map(Source::reborrow).collect();
    all.extend(statistics.iter().map(source_of));
    metal(program, space, &all, updated)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn resident_rows<T: crate::metal::MetalElement>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, super::Metal>],
    updated: &[Sink<'_, super::Metal>],
) -> Option<Vec<Fresh<super::Metal>>> {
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
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn metal_row_moments<T: crate::metal::MetalElement>(
    source: &Source<'_, super::Metal>,
    place: Place,
    (rows, cols): (usize, usize),
) -> (Vector<T, super::Metal>, Vector<T, super::Metal>) {
    let in_order = source.view.is_none() && place.offset == 0 && place.in_order(cols);
    let resident = (rows != 0 && cols != 0 && in_order)
        .then(|| source.typed::<T>()?.axis_moments(rows, cols, Axis::Rows))
        .flatten();
    match resident {
        Some((means, deviations)) => (
            Vector::from_storage(rows, means),
            Vector::from_storage(rows, deviations),
        ),
        None => super::Metal::matrix_axis_moments(
            &input_matrix(source, place, (rows, cols)),
            Axis::Rows,
        ),
    }
}

/// The [`Metal`](super::Metal) entry point for [`Kernels::fused_sum`]: one
/// kernel when the operands are device-resident and the program has a kernel
/// of its own, and otherwise the program and then the sums.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn metal_sum<T: crate::metal::MetalElement + Element>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, super::Metal>],
    axis: Axis,
) -> Vector<T, super::Metal> {
    resident_sum(program, space, inputs, axis).unwrap_or_else(|| {
        let data = metal(program, space, inputs, &mut []).remove(0);
        let (rows, cols) = space.shape;
        axis_sum(Output::new(&[rows, cols], data).into_matrix::<T>(), axis)
    })
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn resident_sum<T: crate::metal::MetalElement + Element>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, super::Metal>],
    axis: Axis,
) -> Option<Vector<T, super::Metal>> {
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

/// The [`Metal`](super::Metal) entry point for [`Kernels::matmul_epilogue`]:
/// one dispatch when the operands are device-resident and the program runs on
/// the shader, and otherwise the product followed by [`metal`].
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn metal_matmul<T: crate::metal::MetalElement + Element>(
    program: &Program<T>,
    space: &Space,
    a: &Matrix<T, super::Metal>,
    b: &Matrix<T, super::Metal>,
    inputs: &[Source<'_, super::Metal>],
) -> Vec<Fresh<super::Metal>> {
    resident_matmul(program, space, a, b, inputs).unwrap_or_else(|| {
        let product = a.matmul(b);
        let sources = with_product(&product, inputs);
        metal(program, space, &sources, &mut [])
    })
}

#[cfg(all(feature = "metal", target_os = "macos"))]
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

#[cfg(all(feature = "metal", target_os = "macos"))]
fn resident<T: crate::metal::MetalElement>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, super::Metal>],
    updated: &[Sink<'_, super::Metal>],
) -> Option<Vec<Fresh<super::Metal>>> {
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
#[cfg(all(feature = "metal", target_os = "macos"))]
fn shader_places<T>(
    program: &Program<T>,
    space: &Space,
    inputs: &[Source<'_, super::Metal>],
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

#[cfg(all(feature = "metal", target_os = "macos"))]
fn resident_matmul<T: crate::metal::MetalElement>(
    program: &Program<T>,
    space: &Space,
    a: &Matrix<T, super::Metal>,
    b: &Matrix<T, super::Metal>,
    inputs: &[Source<'_, super::Metal>],
) -> Option<Vec<Fresh<super::Metal>>> {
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
