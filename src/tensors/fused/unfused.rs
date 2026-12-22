//! Running a program one kernel at a time.

use std::any::TypeId;

use half::{bf16, f16};

use super::convert::convert;
use super::operand::{Fresh, Sink, Source};
use super::program::REGISTERS;
use super::program::{DType, Instr, Program, Reg, Remap};
use super::view::{Place, Space};
use crate::numbers::Real;
use crate::tensors::{Backend, BinaryOp, Kernels, Matrix};

/// A register's contents in unfused evaluation. Constants stay scalars so that
/// an operation with one becomes the scalar broadcast kernel, which is what the
/// unfused code called.
pub(super) enum Register<B: Backend, T: Real> {
    Scalar(T),
    Tensor(Matrix<T, B>),
}

impl<B: Kernels<T>, T: Real> Register<B, T> {
    /// The value as a tensor of its own, filling a constant out to the shape.
    pub(super) fn materialize(&self, (rows, cols): (usize, usize)) -> Matrix<T, B> {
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
pub(super) fn step<'r, B: Kernels<T>, T: Real>(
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
pub(super) fn load_unfused<B: Kernels<T>, T: Real>(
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
pub(super) fn retype<B: Backend, T: 'static, U: 'static>(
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

pub(super) fn scalar_binary<T: Real>(op: BinaryOp, a: T, b: T) -> T {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Rem => a % b,
    }
}

/// Convert a `T` tensor to an output's storage type.
pub(super) fn narrow<B: Kernels<T>, T: Real>(tensor: Matrix<T, B>, dtype: DType) -> Fresh<B> {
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
pub(super) fn unfused<B: Kernels<T>, T: Real>(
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
