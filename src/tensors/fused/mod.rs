//! Fused elementwise programs: many elementwise operations, one kernel.
//!
//! Every [`Kernels`](crate::tensors::Kernels) operation reads its operands from memory and writes a fresh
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
//! [`Host`](crate::tensors::Host) backend a program fused is therefore identical to the same program
//! unfused bit for bit — [`Mode::Unfused`] exists to check that, and the tests
//! do. (The one gap is the sign of a zero from `Min`/`Max` when `−0.0` meets
//! `+0.0`, which the unfused kernels do not pin down either; see [`Compare`](crate::tensors::Compare).)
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

mod builder;
mod convert;
mod graph;
mod interpret;
mod kernel;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
mod mode;
mod operand;
mod optimize;
mod program;
mod rows;
mod unfused;
mod view;

pub use builder::{Builder, Decl, MatrixVar, ScalarVar, TensorVar, Var, VectorVar};
pub use graph::Graph;
pub use interpret::{Slice, SliceMut};
pub(crate) use interpret::{host, host_matmul, host_sum};
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) use metal::{metal, metal_matmul, metal_row_moments, metal_sum, metal_with_statistics};
pub use mode::{Mode, mode, set_mode, with_mode};
pub use operand::{
    Element, Fresh, Fusable, FusableMut, FusableOf, Sink, SinkData, Source, SourceData,
};
pub use optimize::{Algebra, algebra, set_algebra, with_algebra};
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) use program::Encoded;
pub use program::{
    DType, Instr, MAX_INPUTS, MAX_INSTRUCTIONS, MAX_LOADS, MAX_OUTPUTS, Program, ProgramError,
    REGISTERS, Reg, Remap, RowStatistic,
};
pub(crate) use rows::{axis_sum, host_row_moments, input_matrix, row_statistics, source_of};
pub use tensorcrate_fusion::{Cost, CostModel, Latency};
pub use view::{MatrixView, Output, Place, Space, View};
