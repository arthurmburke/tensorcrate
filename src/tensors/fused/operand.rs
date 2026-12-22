//! What a program reads and writes.

use std::any::TypeId;

use half::{bf16, f16};

use super::interpret::{Slice, SliceMut};
use super::program::DType;
use super::view::{MatrixView, View};
use crate::numbers::Real;
use crate::tensors::{Backend, Matrix, Vector};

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

    pub(super) fn dtype(&self) -> DType {
        match self.data {
            SourceData::F32(_) => DType::F32,
            SourceData::F16(_) => DType::F16,
            SourceData::Bf16(_) => DType::Bf16,
            SourceData::F64(_) => DType::F64,
        }
    }

    /// The storage, if it holds `T`s.
    pub(super) fn typed<T: 'static>(&self) -> Option<&B::Storage<T>> {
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
    pub(super) fn dtype(&self) -> DType {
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

    pub(super) fn as_source(&self) -> Source<'_, B> {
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
    pub(super) fn replace(&mut self, fresh: Fresh<B>) {
        match (&mut self.data, fresh) {
            (SinkData::F32(storage), Fresh::F32(value)) => **storage = value,
            (SinkData::F16(storage), Fresh::F16(value)) => **storage = value,
            (SinkData::Bf16(storage), Fresh::Bf16(value)) => **storage = value,
            (SinkData::F64(storage), Fresh::F64(value)) => **storage = value,
            _ => unreachable!("in-place types are checked against the program"),
        }
    }
}

/// A tensor a [`Program`](super::Program) can read: a [`Vector`], a [`Matrix`] — read in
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

/// A tensor a [`Program`](super::Program) can also update in place: a [`Vector`], a
/// [`Matrix`] or a [`Tensor`](crate::tensors::Tensor), which own their elements. A
/// view cannot be updated.
pub trait FusableMut<B: Backend>: Fusable<B> {
    #[doc(hidden)]
    fn sink(&mut self) -> Sink<'_, B>;
}

/// A tensor of elements `T` a [`Program`](super::Program) can read: a [`Vector`], a [`Matrix`]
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
