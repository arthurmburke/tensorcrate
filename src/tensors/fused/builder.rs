//! Building programs from named operands.

use tensorcrate_fusion::{self as optimizer, CostModel};

use super::optimize::{Algebra, algebra, bin, cmp, lower, names_below, optimized, placeholder};
use super::program::{
    DType, MAX_INPUTS, MAX_LOADS, Program, ProgramError, Remap, RowStatistic, dtype_of,
};
use crate::numbers::Real;
use crate::tensors::layout::{Dims, MAX_RANK, broadcast_shape};
use crate::tensors::{Analytic, BinaryOp, Compare};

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
    pub(super) fn dims(&self) -> Dims {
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

    pub(super) fn id(&self) -> usize {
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
pub(super) struct Meta {
    pub(super) dims: Dims,
    pub(super) dtype: DType,
    /// Whether the value is of a declared tensor.
    pub(super) tensor: bool,
}

#[derive(Copy, Clone, Debug)]
pub(super) enum Node<T> {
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
/// builder that uses them builds a [`Graph`](super::Graph) of several kernels with
/// [`build_graph`](Self::build_graph), the elementwise work around each
/// product fused into it.
///
/// `T` is the element type the program will compute in, and is normally inferred
/// from the first constant or the tensors the program runs over.
#[derive(Clone, Debug)]
pub struct Builder<T = f32> {
    pub(super) nodes: Vec<Node<T>>,
    /// What is known of each node's value.
    pub(super) meta: Vec<Meta>,
    /// Each given input's storage type and shape.
    pub(super) inputs: Vec<(DType, Dims)>,
    /// Each in-place tensor's storage type, shape and new value.
    pub(super) updates: Vec<(DType, Dims, Option<Var>)>,
    pub(super) outputs: Vec<(DType, Var)>,
    /// The node each slot is loaded by through each remap, as a value of each
    /// shape.
    loads: std::collections::HashMap<(u8, Remap, Dims), usize>,
    /// The node each node is when its axes are read through a remap as a
    /// value of a shape.
    reindexed: std::collections::HashMap<(usize, Remap, Dims), usize>,
    /// Each uniform's initial value, in declaration order.
    pub(super) uniforms: Vec<T>,
    /// The row statistics the program reads, in declaration order: the input
    /// slot each is of, and which.
    pub(super) derived: Vec<(u8, RowStatistic)>,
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

    pub(super) fn node(&mut self, node: Node<T>, meta: Meta) -> usize {
        self.nodes.push(node);
        self.meta.push(meta);
        self.nodes.len() - 1
    }

    pub(super) fn var(&self, id: usize) -> Var {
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
    /// running [`Kernels::matrix_axis_moments`](crate::tensors::Kernels::matrix_axis_moments) along [`Axis::Rows`](crate::tensors::Axis::Rows) on the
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
    pub(super) fn join(&self, a: Var, b: Var) -> Meta {
        let (x, y) = (self.meta[a.id()], self.meta[b.id()]);
        let dims = broadcast_shape(&x.dims, &y.dims).unwrap_or_else(|| {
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
    /// [`Graph`](super::Graph) with [`build_graph`](Self::build_graph). Elementwise work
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
    /// [`Graph`](super::Graph) with [`build_graph`](Self::build_graph). The products of the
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
    /// of `x`, as [`Tensor::permute`](crate::tensors::Tensor::permute) reorders a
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
        let fits = broadcast_shape(&dims, shape).is_some_and(|common| common.as_slice() == shape);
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
    pub(super) fn reindex(&mut self, id: usize, map: Remap, dims: Dims) -> usize {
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
    /// under `model`, among those that fit [`REGISTERS`](super::REGISTERS) and
    /// [`MAX_INSTRUCTIONS`](super::MAX_INSTRUCTIONS). Plans are cached per thread by the program's
    /// structure, with constants as placeholders, so a program rebuilt every
    /// step with new constants — an optimizer's — is optimized once.
    pub fn build_with(
        mut self,
        model: &CostModel,
        algebra: Algebra,
    ) -> Result<Program<T>, ProgramError> {
        let stores = self.stores()?;
        let space = self.store_space(&stores)?;
        // Every stored value as a value of the space, so that each load reads
        // its input through a remap from the space's axes.
        let roots: Vec<(usize, u8)> = stores
            .iter()
            .map(|&(value, output)| {
                let shift = space.len() - self.meta[value.id()].dims.len();
                let axes: Vec<Option<usize>> =
                    (0..space.len()).map(|k| k.checked_sub(shift)).collect();
                (self.reindex(value.id(), Remap::new(&axes), space), output)
            })
            .collect();
        let reached = self.elementwise_nodes(&roots)?;

        let (dtypes, dims) = self.operands(&space);
        if dtypes.len() > MAX_INPUTS {
            return Err(ProgramError::TooManyInputs(dtypes.len()));
        }
        let mut outputs: Vec<DType> = self.updates.iter().map(|&(dtype, ..)| dtype).collect();
        outputs.extend(self.outputs.iter().map(|&(dtype, _)| dtype));

        let Lowered {
            nodes,
            position,
            loads,
            constants,
        } = self.lower_nodes(&reached)?;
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
        let uniforms = self.uniforms.len();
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

    /// Each stored value and the output it goes to, in-place tensors first.
    fn stores(&self) -> Result<Vec<(Var, u8)>, ProgramError> {
        let mut stores = Vec::new();
        for (index, &(_, _, value)) in self.updates.iter().enumerate() {
            let output = index as u8;
            let value = value.ok_or(ProgramError::OutputNotStoredOnce { output })?;
            stores.push((value, output));
        }
        for (index, &(_, value)) in self.outputs.iter().enumerate() {
            stores.push((value, (self.updates.len() + index) as u8));
        }
        Ok(stores)
    }

    /// The shape every stored value and in-place tensor broadcasts to.
    fn store_space(&self, stores: &[(Var, u8)]) -> Result<Dims, ProgramError> {
        let mut space = Dims::default();
        for (index, &(_, dims, _)) in self.updates.iter().enumerate() {
            let slot = self.fresh_inputs() + index;
            space = broadcast_shape(&space, &dims).ok_or(ProgramError::ShapeMismatch { slot })?;
        }
        for &(value, output) in stores {
            space = broadcast_shape(&space, &self.meta[value.id()].dims)
                .ok_or(ProgramError::OutputShape { output })?;
        }
        Ok(space)
    }

    /// How many inputs the program reads besides its in-place tensors.
    fn fresh_inputs(&self) -> usize {
        self.inputs.len() + self.derived.len()
    }

    /// The program's slot for a builder's: the given inputs, then the
    /// statistics, then the in-place tensors.
    fn program_slot(&self, slot: u8) -> u8 {
        let slot = usize::from(slot);
        let packed = if slot >= 2 * MAX_INPUTS {
            self.inputs.len() + slot - 2 * MAX_INPUTS
        } else if slot >= MAX_INPUTS {
            self.fresh_inputs() + slot - MAX_INPUTS
        } else {
            slot
        };
        packed as u8
    }

    /// The storage type and shape of the operand in each program slot.
    fn operands(&self, space: &Dims) -> (Vec<DType>, Vec<Dims>) {
        let statistic = space.with(space.len().saturating_sub(1), 1);
        let given = self.inputs.iter().copied();
        let derived = self.derived.iter().map(|_| (dtype_of::<T>(), statistic));
        let updates = self.updates.iter().map(|&(dtype, dims, _)| (dtype, dims));
        given.chain(derived).chain(updates).unzip()
    }

    /// Whether `roots` read each node. Fails if they read one that no
    /// elementwise program can compute.
    fn elementwise_nodes(&self, roots: &[(usize, u8)]) -> Result<Vec<bool>, ProgramError> {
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
        Ok(reached)
    }

    /// The nodes `reached` marks, as the optimizer's. Operands come before the
    /// nodes that read them.
    fn lower_nodes(&self, reached: &[bool]) -> Result<Lowered<T>, ProgramError> {
        let uniforms = self.uniforms.len();
        let mut lowered = Lowered {
            nodes: Vec::new(),
            position: vec![usize::MAX; self.nodes.len()],
            loads: Vec::new(),
            constants: self.uniforms.clone(),
        };
        for id in (0..self.nodes.len()).filter(|&id| reached[id]) {
            let at = |operand: usize| lowered.position[operand];
            let node = match self.nodes[id] {
                Node::Load(slot, remap) => lowered.load(self.program_slot(slot), remap)?,
                Node::Const(value) => {
                    optimizer::Node::Const(placeholder(value, &mut lowered.constants, uniforms))
                }
                Node::Uniform(index) => {
                    optimizer::Node::Const(optimizer::Scalar::Named(index as u32))
                }
                Node::Binary(op, a, b) => optimizer::Node::Binary(bin(op), at(a), at(b)),
                Node::Unary(op, a) => optimizer::Node::Unary(optimizer::Function(op as u16), at(a)),
                Node::Cmp(op, a, b) => optimizer::Node::Cmp(cmp(op), at(a), at(b)),
                Node::MatMul(..) | Node::Dot(..) | Node::View(..) => {
                    unreachable!("refused by `elementwise_nodes`")
                }
            };
            lowered.position[id] = lowered.nodes.len();
            lowered.nodes.push(node);
        }
        if lowered.loads.len() > MAX_LOADS {
            return Err(ProgramError::TooManyLoads(lowered.loads.len()));
        }
        Ok(lowered)
    }
}

/// A builder's nodes in the optimizer's terms.
struct Lowered<T> {
    nodes: Vec<optimizer::Node>,
    /// Where each of the builder's nodes is in `nodes`.
    position: Vec<usize>,
    /// Each distinct slot and remap. The optimizer sees the index here as a
    /// remap code.
    loads: Vec<(u8, Remap)>,
    /// The named constants. Uniforms come first, each its own name whatever
    /// its value.
    constants: Vec<T>,
}

impl<T> Lowered<T> {
    fn load(&mut self, slot: u8, remap: Remap) -> Result<optimizer::Node, ProgramError> {
        let load = (slot, remap);
        let known = self.loads.iter().position(|&known| known == load);
        let code = known.unwrap_or_else(|| {
            self.loads.push(load);
            self.loads.len() - 1
        });
        let remap = u8::try_from(code).map_err(|_| ProgramError::TooManyLoads(code))?;
        Ok(optimizer::Node::Load { slot, remap })
    }
}
