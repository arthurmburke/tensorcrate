//! The program optimizer, over [`tensorcrate_fusion`].

use std::cell::Cell;

use tensorcrate_fusion::{self as optimizer, Cost, CostModel};

use super::program::{Instr, MAX_INSTRUCTIONS, Program, ProgramError, REGISTERS, Reg, Remap};
use super::unfused::scalar_binary;
use crate::numbers::Real;
use crate::tensors::{Analytic, BinaryOp, Compare};

/// Which rewrites the program optimizer may make.
///
/// Every program built with a [`Builder`](super::Builder), and every kernel `math!` fuses, is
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
pub(super) struct PlanKey {
    graph: optimizer::Graph,
    reassociate: bool,
    model: [u64; 11],
}

pub(super) fn model_bits(model: &CostModel) -> [u64; 11] {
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
pub(super) const PLAN_CACHE: usize = 512;

/// The optimized code for `graph`, from the cache if its structure has been
/// seen.
pub(super) fn optimized(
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
pub(super) fn placeholder<T: Real>(
    value: T,
    constants: &mut Vec<T>,
    uniforms: usize,
) -> optimizer::Scalar {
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
pub(super) fn names_below(scalar: &optimizer::Scalar, limit: usize) -> bool {
    match scalar {
        optimizer::Scalar::Literal(_) => false,
        optimizer::Scalar::Named(index) => (*index as usize) < limit,
        optimizer::Scalar::Binary(_, a, b) => names_below(a, limit) || names_below(b, limit),
    }
}

/// A constant's value in `T`, its folds evaluated as the unfused kernels would
/// combine them.
pub(super) fn evaluate<T: Real>(scalar: &optimizer::Scalar, constants: &[T]) -> T {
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

pub(super) fn bin(op: BinaryOp) -> optimizer::Bin {
    optimizer::Bin::from_code(op as u16).expect("the operation codes agree")
}

pub(super) fn binary_op(op: optimizer::Bin) -> BinaryOp {
    BinaryOp::try_from(op as u16).expect("the operation codes agree")
}

pub(super) fn cmp(op: Compare) -> optimizer::Cmp {
    optimizer::Cmp::from_code(op as u16).expect("the comparison codes agree")
}

/// An optimized instruction as one of ours. A load's remap code is its index
/// in `loads`.
pub(super) fn lower<T: Real>(
    instr: &optimizer::Instr,
    constants: &[T],
    loads: &[(u8, Remap)],
) -> Instr<T> {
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
