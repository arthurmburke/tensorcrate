//! Rectangles of tensors, and where each load of a program reads.

use std::ops::Range;

use super::operand::{Element, Fresh, Fusable, Source};
use super::program::DType;
use crate::tensors::layout::{Dims, MAX_RANK};
use crate::tensors::{Backend, Host, Matrix, Vector};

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
        crate::tensors::layout::reshape_strides(&self.dims, &self.strides, dims)
    }
}

/// A rectangle of a [`Matrix`], read in place — a block of rows and columns,
/// a single row or column, or the whole matrix transposed — without copying
/// it.
///
/// A view is an input to a [`Program`](super::Program) like any tensor, read through its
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
pub(super) fn bounds(range: impl std::ops::RangeBounds<usize>, len: usize) -> Range<usize> {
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

/// A fresh result of a [`Program`](super::Program), of the shape of its space.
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
    pub fn into_tensor<T: Element>(self) -> crate::tensors::Tensor<T, B> {
        let shape = self.shape;
        crate::tensors::Tensor::from_vector(&shape, self.into_vector())
    }
}
