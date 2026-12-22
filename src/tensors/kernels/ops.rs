//! The operations a kernel can be asked for. Each enum is a `u16` shared with the
//! Metal shaders.

use std::cmp::Ordering;

use crate::numbers::Real;

/// An elementwise binary operation.
///
/// The representation is part of the Metal shader ABI. Keep existing
/// discriminants stable and only append new operations.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Rem = 4,
}

impl BinaryOp {
    /// The operator's spelling, for the shape-mismatch messages.
    pub fn name(self) -> &'static str {
        match self {
            BinaryOp::Add => "add",
            BinaryOp::Sub => "subtract",
            BinaryOp::Mul => "multiply",
            BinaryOp::Div => "divide",
            BinaryOp::Rem => "remainder",
        }
    }
}

impl From<BinaryOp> for u16 {
    fn from(op: BinaryOp) -> Self {
        op as u16
    }
}

impl TryFrom<u16> for BinaryOp {
    type Error = u16;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Add),
            1 => Ok(Self::Sub),
            2 => Ok(Self::Mul),
            3 => Ok(Self::Div),
            4 => Ok(Self::Rem),
            value => Err(value),
        }
    }
}

/// An elementwise comparison.
///
/// Like [`BinaryOp`], the representation is part of the Metal shader ABI: keep
/// existing discriminants stable and only append.
///
/// `Min` and `Max` are not differentiable where the operands tie, so a
/// convention is needed. This one splits the subgradient evenly, which is what
/// [`MaxShare`](Compare::MaxShare) computes — and it is the choice that keeps
/// `max(a, b)` and `max(b, a)` giving mirror-image gradients. Two consequences
/// worth knowing: `|x|` differentiates to `sign(x)` with `sign(0) = 0`, and
/// `relu` has slope `½` exactly at the kink rather than the `0` some frameworks
/// pick.
///
/// The last four are *predicates*: they answer with `1.0` or `0.0` rather than
/// with a value, which is how a tensor algebra with no boolean element type
/// writes a mask. A mask multiplies (to zero out entries) or adds (to bias an
/// index), so `select`, `count` and `first index where …` are all ordinary
/// arithmetic over one. They are locally constant, so their derivative is zero
/// wherever it exists and they are not meant to appear inside a differentiated
/// expression.
///
/// A predicate is `false` whenever either operand is NaN, since an unordered
/// comparison holds no way round — including `NaN ≤ NaN`.
///
/// `Min` and `Max` are IEEE `minNum`/`maxNum`, matching [`f32::min`] and
/// [`f32::max`]: a number beats a NaN, so a stray NaN operand does not
/// propagate. The one thing they do not pin down is the *sign* of a zero when
/// `−0.0` and `+0.0` tie — `fminnm` answers `−0.0` where `minps` answers `+0.0`,
/// and IEEE 754 permits both. The two zeros compare equal, so this is visible
/// only to a bit-level comparison.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Compare {
    /// The smaller of the two operands.
    Min = 0,
    /// The larger of the two operands.
    Max = 1,
    /// `∂max(a, b)/∂a`: one where `a` is larger, zero where it is smaller, and a
    /// half where they tie. The rule for `Min` is its complement, `1 − share`.
    MaxShare = 2,
    /// `1.0` where `a < b`.
    Less = 3,
    /// `1.0` where `a ≤ b`.
    LessEqual = 4,
    /// `1.0` where `a > b`.
    Greater = 5,
    /// `1.0` where `a ≥ b`.
    GreaterEqual = 6,
}

impl Compare {
    /// Every comparison, in discriminant order.
    pub const ALL: [Compare; 7] = [
        Compare::Min,
        Compare::Max,
        Compare::MaxShare,
        Compare::Less,
        Compare::LessEqual,
        Compare::Greater,
        Compare::GreaterEqual,
    ];

    /// Apply the comparison to a pair of values — the CPU counterpart of the
    /// `compare` shader, and the definition the GPU is tested against.
    pub fn value<T: Real>(self, a: T, b: T) -> T {
        let predicate = |holds: bool| if holds { T::one() } else { T::zero() };
        match self {
            Compare::Min => a.min(b),
            Compare::Max => a.max(b),
            Compare::MaxShare => match a.partial_cmp(&b) {
                Some(Ordering::Greater) => T::one(),
                Some(Ordering::Less) => T::zero(),
                _ => T::from_f64(0.5),
            },
            Compare::Less => predicate(a < b),
            Compare::LessEqual => predicate(a <= b),
            Compare::Greater => predicate(a > b),
            Compare::GreaterEqual => predicate(a >= b),
        }
    }
}

impl From<Compare> for u16 {
    fn from(op: Compare) -> Self {
        op as u16
    }
}

impl TryFrom<u16> for Compare {
    type Error = u16;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        Self::ALL.get(value as usize).copied().ok_or(value)
    }
}

/// A whole-tensor reduction: many values in, one out.
///
/// Like the other operation enums the representation is part of the Metal shader
/// ABI, so keep the discriminants stable and only append.
///
/// Each variant is an associative fold, which is what lets the GPU evaluate it
/// as a tree and the CPU keep several accumulators in flight. Floating-point
/// addition is *not* associative, so [`Sum`](Reduce::Sum) is order-dependent by
/// a rounding error or two: the backends agree to within tolerance, not to the
/// last bit. [`Min`](Reduce::Min) and [`Max`](Reduce::Max) are exact on every
/// path.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Reduce {
    Sum = 0,
    Min = 1,
    Max = 2,
}

impl Reduce {
    /// Every reduction, in discriminant order.
    pub const ALL: [Reduce; 3] = [Reduce::Sum, Reduce::Min, Reduce::Max];

    /// The value that leaves the fold unchanged, and therefore the answer for an
    /// empty tensor.
    pub fn identity<T: Real>(self) -> T {
        match self {
            Reduce::Sum => T::zero(),
            Reduce::Min => T::infinity(),
            Reduce::Max => T::neg_infinity(),
        }
    }

    /// Combine two partial results. `Min`/`Max` follow [`f32::min`]/[`f32::max`],
    /// so a NaN operand loses to a number rather than poisoning the fold.
    pub fn combine<T: Real>(self, a: T, b: T) -> T {
        match self {
            Reduce::Sum => a + b,
            Reduce::Min => a.min(b),
            Reduce::Max => a.max(b),
        }
    }

    /// Fold a slice left to right — the scalar definition the vector and GPU
    /// paths are tested against.
    ///
    /// `f16` and `bf16` fold in `f32` and round once, which is what every
    /// backend does for them: a 16-bit running total would stop growing at
    /// `2048` (or `256`) ones.
    pub fn fold<T: Real>(self, values: &[T]) -> T {
        if let Some(total) = crate::compact::fold(values, self) {
            return total;
        }
        values
            .iter()
            .fold(self.identity(), |total, &value| self.combine(total, value))
    }
}

impl From<Reduce> for u16 {
    fn from(op: Reduce) -> Self {
        op as u16
    }
}

impl TryFrom<u16> for Reduce {
    type Error = u16;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        Self::ALL.get(value as usize).copied().ok_or(value)
    }
}

/// Which way a sort runs.
///
/// Both directions order by the IEEE total order ([`f32::total_cmp`] for `f32`), under
/// which `−0.0` precedes `+0.0` and NaNs sit at the ends by sign rather than
/// comparing unordered. That is a stronger promise than the `<` of a comparison
/// kernel, and it is what lets the GPU sort agree with the CPU one on every
/// input rather than only on NaN-free ones.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SortOrder {
    Ascending = 0,
    Descending = 1,
}

impl SortOrder {
    /// Every direction, in discriminant order.
    pub const ALL: [SortOrder; 2] = [SortOrder::Ascending, SortOrder::Descending];

    /// The comparator this order sorts by, for handing to [`slice::sort_by`] —
    /// or to [`Vector::sort_by`](crate::tensors::Vector::sort_by).
    pub fn comparator<T: Real>(self) -> impl Fn(&T, &T) -> Ordering + Copy {
        move |left: &T, right: &T| match self {
            SortOrder::Ascending => left.total_order(right),
            SortOrder::Descending => right.total_order(left),
        }
    }
}

impl From<SortOrder> for u16 {
    fn from(op: SortOrder) -> Self {
        op as u16
    }
}

impl TryFrom<u16> for SortOrder {
    type Error = u16;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        Self::ALL.get(value as usize).copied().ok_or(value)
    }
}

/// The analytic functions, paired with their derivatives.
///
/// This is the operation enum for the GPU `unary`/`unary_dual` kernels and the
/// dispatch table for the CPU path, so both sides stay in step. The variants
/// mirror the functions `math!` accepts, and each derivative is written the same
/// way as the matching [`Dual`](crate::numbers::Dual) implementation.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Analytic {
    Sin = 0,
    Cos = 1,
    Tan = 2,
    Sec = 3,
    Csc = 4,
    Arcsin = 5,
    Arccos = 6,
    Arctan = 7,
    Exp = 8,
    Ln = 9,
    Sinh = 10,
    Cosh = 11,
    Tanh = 12,
    Sqrt = 13,
}

impl Analytic {
    /// Every function, in discriminant order.
    pub const ALL: [Analytic; 14] = [
        Analytic::Sin,
        Analytic::Cos,
        Analytic::Tan,
        Analytic::Sec,
        Analytic::Csc,
        Analytic::Arcsin,
        Analytic::Arccos,
        Analytic::Arctan,
        Analytic::Exp,
        Analytic::Ln,
        Analytic::Sinh,
        Analytic::Cosh,
        Analytic::Tanh,
        Analytic::Sqrt,
    ];

    /// `f(x)`.
    ///
    /// For `f32`, and for `f16` and `bf16`, which compute in it, the functions
    /// are the host's own vectorizable ones (`vmath`), so this is bit for bit
    /// what every host kernel, fused or not, computes.
    pub fn value<T: Real>(self, x: T) -> T {
        if let Some(y) = crate::vmath::compact_value(self, x) {
            return y;
        }
        match self {
            Analytic::Sin => x.sin(),
            Analytic::Cos => x.cos(),
            Analytic::Tan => x.tan(),
            Analytic::Sec => x.cos().recip(),
            Analytic::Csc => x.sin().recip(),
            Analytic::Arcsin => x.asin(),
            Analytic::Arccos => x.acos(),
            Analytic::Arctan => x.atan(),
            Analytic::Exp => x.exp(),
            Analytic::Ln => x.ln(),
            Analytic::Sinh => x.sinh(),
            Analytic::Cosh => x.cosh(),
            Analytic::Tanh => x.tanh(),
            Analytic::Sqrt => x.sqrt(),
        }
    }

    /// `f'(x)`.
    pub fn derivative<T: Real>(self, x: T) -> T {
        let one = T::one();
        match self {
            Analytic::Sin => Analytic::Cos.value(x),
            Analytic::Cos => -Analytic::Sin.value(x),
            Analytic::Tan => {
                let cos = Analytic::Cos.value(x);
                (cos * cos).recip()
            }
            Analytic::Sec => {
                let cos = Analytic::Cos.value(x);
                Analytic::Sin.value(x) / (cos * cos)
            }
            Analytic::Csc => {
                let sin = Analytic::Sin.value(x);
                -Analytic::Cos.value(x) / (sin * sin)
            }
            Analytic::Arcsin => (one - x * x).sqrt().recip(),
            Analytic::Arccos => -(one - x * x).sqrt().recip(),
            Analytic::Arctan => (one + x * x).recip(),
            Analytic::Exp => Analytic::Exp.value(x),
            Analytic::Ln => x.recip(),
            Analytic::Sinh => Analytic::Cosh.value(x),
            Analytic::Cosh => Analytic::Sinh.value(x),
            Analytic::Tanh => {
                let tanh = Analytic::Tanh.value(x);
                one - tanh * tanh
            }
            Analytic::Sqrt => ((one + one) * x.sqrt()).recip(),
        }
    }
}

impl From<Analytic> for u16 {
    fn from(op: Analytic) -> Self {
        op as u16
    }
}

impl TryFrom<u16> for Analytic {
    type Error = u16;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        Self::ALL.get(value as usize).copied().ok_or(value)
    }
}

/// An elementwise operation of two tensors, as a broadcast runs it: an
/// arithmetic operator, a comparison, or a power. Reach it through the tensor
/// operations — [`Tensor::elementwise`](super::Tensor::elementwise),
/// [`compare`](super::Tensor::compare), [`power`](super::Tensor::power) and
/// the rest — which check and broadcast the shapes first.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Pairwise {
    Arithmetic(BinaryOp),
    Compare(Compare),
    Power,
}

impl Pairwise {
    /// The operation's name, for the shape-mismatch messages.
    pub fn name(self) -> &'static str {
        match self {
            Pairwise::Arithmetic(op) => op.name(),
            Pairwise::Compare(Compare::Min) => "min",
            Pairwise::Compare(Compare::Max) => "max",
            Pairwise::Compare(_) => "compare",
            Pairwise::Power => "power",
        }
    }

    /// Apply the operation to a pair of values: the scalar definition every
    /// backend computes, element by element.
    pub fn value<T: Real>(self, a: T, b: T) -> T {
        match self {
            Pairwise::Arithmetic(BinaryOp::Add) => a + b,
            Pairwise::Arithmetic(BinaryOp::Sub) => a - b,
            Pairwise::Arithmetic(BinaryOp::Mul) => a * b,
            Pairwise::Arithmetic(BinaryOp::Div) => a / b,
            Pairwise::Arithmetic(BinaryOp::Rem) => a % b,
            Pairwise::Compare(op) => op.value(a, b),
            Pairwise::Power => a.power(b),
        }
    }
}

/// What an axis reduction computes for each slice it folds — see
/// [`Kernels::reduce_axes`]. The tensor methods
/// ([`Tensor::sum_axes`](super::Tensor::sum_axes) and the rest) are the way in.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AxisReduction {
    /// The [`Reduce`] fold of the slice.
    Fold(Reduce),
    /// Its sum divided by its length.
    Mean,
    /// `Σ(xᵢ − mean)² / divisor`, in two passes: the mean first, then the
    /// squared deviations from it.
    Variance { divisor: usize },
}

/// Which operand of a product is read transposed — see
/// [`Kernels::matmul_transposed_add`](crate::tensors::Kernels::matmul_transposed_add).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Transposed {
    /// `aᵀ·b`.
    Left,
    /// `a·bᵀ`.
    Right,
}

/// Which way a matrix reduction folds.
///
/// The name says what is *folded*, not what survives: [`Rows`](Axis::Rows)
/// folds each row and leaves one value per row. Reducing a `3×5` matrix along
/// `Rows` therefore gives three results and along
/// [`Columns`](Axis::Columns) five — the opposite of the convention that names
/// an axis by the index it keeps, and the one that makes `matrix.mean_axis(Rows)`
/// read as "the mean of each row".
///
/// Like the operation enums above, the representation is part of the Metal
/// shader ABI.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    /// Fold each row, giving one result per row.
    Rows = 0,
    /// Fold each column, giving one result per column.
    Columns = 1,
}

impl Axis {
    /// How many results a fold along this axis produces for a `rows × cols`
    /// matrix.
    pub fn extent(self, shape: (usize, usize)) -> usize {
        match self {
            Axis::Rows => shape.0,
            Axis::Columns => shape.1,
        }
    }

    /// How many elements each of those results folds together.
    pub fn depth(self, shape: (usize, usize)) -> usize {
        match self {
            Axis::Rows => shape.1,
            Axis::Columns => shape.0,
        }
    }
}

impl From<Axis> for u16 {
    fn from(axis: Axis) -> Self {
        axis as u16
    }
}

impl TryFrom<u16> for Axis {
    type Error = u16;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Rows),
            1 => Ok(Self::Columns),
            value => Err(value),
        }
    }
}

/// A distribution family, as an operation code.
///
/// The parameters travel separately, as a pair of the element type, because that
/// is the only shape a shader argument can take — see
/// [`Distribution`](crate::statistics::Distribution) for the typed form these
/// two are decomposed from.
///
/// The representation is part of the Metal shader ABI.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    /// The normal (Gaussian) distribution, parameterized by mean and standard
    /// deviation.
    Normal = 0,
    /// The inverse Gaussian (Wald) distribution, parameterized by mean and
    /// shape.
    InverseGaussian = 1,
}

impl From<Family> for u16 {
    fn from(family: Family) -> Self {
        family as u16
    }
}

impl TryFrom<u16> for Family {
    type Error = u16;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Normal),
            1 => Ok(Self::InverseGaussian),
            value => Err(value),
        }
    }
}

/// Which function of a distribution to evaluate.
///
/// The representation is part of the Metal shader ABI.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Statistic {
    /// The probability density function, `f(x)`.
    Pdf = 0,
    /// The cumulative distribution function, `F(x) = P(X ≤ x)`.
    Cdf = 1,
    /// The percent point function, `F⁻¹(p)` — the quantile at probability `p`,
    /// and the inverse of [`Cdf`](Statistic::Cdf).
    Ppf = 2,
}

impl From<Statistic> for u16 {
    fn from(statistic: Statistic) -> Self {
        statistic as u16
    }
}

impl TryFrom<u16> for Statistic {
    type Error = u16;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Pdf),
            1 => Ok(Self::Cdf),
            2 => Ok(Self::Ppf),
            value => Err(value),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;

    use super::{Analytic, Axis, BinaryOp, Family, Statistic};

    #[test]
    fn operation_enums_have_a_stable_u16_representation() {
        assert_eq!(size_of::<BinaryOp>(), size_of::<u16>());
        assert_eq!(size_of::<Analytic>(), size_of::<u16>());
        assert_eq!(size_of::<Axis>(), size_of::<u16>());
        assert_eq!(size_of::<Family>(), size_of::<u16>());
        assert_eq!(size_of::<Statistic>(), size_of::<u16>());

        for op in [
            BinaryOp::Add,
            BinaryOp::Sub,
            BinaryOp::Mul,
            BinaryOp::Div,
            BinaryOp::Rem,
        ] {
            assert_eq!(BinaryOp::try_from(u16::from(op)), Ok(op));
        }
        for op in Analytic::ALL {
            assert_eq!(Analytic::try_from(u16::from(op)), Ok(op));
        }
        for axis in [Axis::Rows, Axis::Columns] {
            assert_eq!(Axis::try_from(u16::from(axis)), Ok(axis));
        }
        for family in [Family::Normal, Family::InverseGaussian] {
            assert_eq!(Family::try_from(u16::from(family)), Ok(family));
        }
        for statistic in [Statistic::Pdf, Statistic::Cdf, Statistic::Ppf] {
            assert_eq!(Statistic::try_from(u16::from(statistic)), Ok(statistic));
        }
        assert_eq!(BinaryOp::try_from(u16::MAX), Err(u16::MAX));
        assert_eq!(Analytic::try_from(u16::MAX), Err(u16::MAX));
        assert_eq!(Axis::try_from(u16::MAX), Err(u16::MAX));
        assert_eq!(Family::try_from(u16::MAX), Err(u16::MAX));
        assert_eq!(Statistic::try_from(u16::MAX), Err(u16::MAX));
    }
}
