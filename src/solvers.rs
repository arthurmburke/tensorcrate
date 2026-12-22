//! Restarted GMRES with right preconditioning for real and complex systems.
//!
//! The convergence test always checks the true residual `b - A x`. Arnoldi
//! uses reorthogonalization and complex unitary rotations. Metal batches both
//! classical Gram-Schmidt passes and their norms into one read per Arnoldi step.
//! Krylov vectors stay on their backend. Metal reductions return small partial
//! sums to the CPU; Hessenberg matrices and convergence decisions run there.
//! ILU(0) setup executes on Host; its level-scheduled inverse can run on GPU.

use crate::errors::Error;
use crate::numbers::Field;
use crate::tensors::backend::{Region, Strided};
use crate::tensors::{
    Backend, CsrMatrix, DiagonalOperator, LinearOperator, Matrix, OperatorBackend, Triangle,
    TriangularFactors, TriangularOperator, Vector,
};

/// `Backend` uses batched CGS2 on Metal and MGS2 on Host. The reference option
/// retains sequential modified Gram-Schmidt for validation and benchmarking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Orthogonalization {
    #[default]
    Backend,
    ModifiedGramSchmidt,
}

#[derive(Clone, Copy, Debug)]
pub struct GmresOptions {
    pub restart: usize,
    pub max_iterations: usize,
    pub relative_tolerance: f64,
    pub absolute_tolerance: f64,
}

impl GmresOptions {
    fn validate(&self) -> Result<(), Error> {
        let valid = |tolerance: f64| tolerance.is_finite() && tolerance >= 0.0;
        if self.restart == 0 || !valid(self.relative_tolerance) || !valid(self.absolute_tolerance) {
            return Err(Error::InvalidArgument(
                "GMRES requires a positive restart and finite nonnegative tolerances".into(),
            ));
        }
        Ok(())
    }
}

impl Default for GmresOptions {
    fn default() -> Self {
        Self {
            restart: 30,
            max_iterations: 1000,
            relative_tolerance: 1e-8,
            absolute_tolerance: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    Converged,
    IterationLimit,
    Breakdown,
    NonFinite,
}

#[derive(Clone, Debug)]
pub struct SolveReport {
    pub reason: StopReason,
    pub iterations: usize,
    pub residual_norm: f64,
    /// True residual norms at initialization and after each solution update.
    pub residual_history: Vec<f64>,
}

/// Application of the inverse preconditioning approximation, `z = M^-1 r`.
pub trait Preconditioner<T: Field> {
    fn size(&self) -> usize;
    fn apply(&self, rhs: &[T], result: &mut [T]);
}

pub struct IdentityPreconditioner(pub usize);
impl<T: Field> Preconditioner<T> for IdentityPreconditioner {
    fn size(&self) -> usize {
        self.0
    }
    fn apply(&self, rhs: &[T], result: &mut [T]) {
        assert_eq!(rhs.len(), self.0);
        assert_eq!(result.len(), self.0);
        result.copy_from_slice(rhs);
    }
}

/// Inverse diagonal scaling. Missing, zero or nonfinite pivots are rejected.
pub struct Jacobi<T> {
    inverse: Vec<T>,
}
impl<T: Field> Jacobi<T> {
    pub fn new(matrix: &CsrMatrix<T>) -> Result<Self, Error> {
        if matrix.rows() != matrix.cols() {
            return Err(Error::shape("Jacobi requires a square matrix"));
        }
        let mut inverse = matrix.diagonal();
        for value in &mut inverse {
            check_pivot(*value)?;
            *value = T::one() / *value;
            if !value.magnitude().is_finite() {
                return Err(Error::InvalidArgument("Jacobi inverse overflows".into()));
            }
        }
        Ok(Self { inverse })
    }

    /// Upload the inverse diagonal once for use with `gmres_preconditioned_operator`.
    pub fn operator<B: Backend>(&self) -> DiagonalOperator<T, B> {
        DiagonalOperator::new(Vector::new(self.inverse.clone()).to_backend::<B>())
    }
}
impl<T: Field> Preconditioner<T> for Jacobi<T> {
    fn size(&self) -> usize {
        self.inverse.len()
    }
    fn apply(&self, rhs: &[T], result: &mut [T]) {
        assert_eq!(rhs.len(), self.size());
        assert_eq!(result.len(), self.size());
        for ((out, &rhs), &inverse) in result.iter_mut().zip(rhs).zip(&self.inverse) {
            *out = rhs * inverse;
        }
    }
}

/// ILU(0) with the original CSR pattern. No pivoting or fill is performed.
/// Setup rejects absent or zero pivots rather than silently perturbing them.
pub struct Ilu0<T> {
    offsets: Vec<u32>,
    columns: Vec<u32>,
    factors: Vec<T>,
    diagonal: Vec<usize>,
}

fn check_pivot<T: Field>(value: T) -> Result<(), Error> {
    if value.is_zero() {
        return Err(Error::Singular);
    }
    if !value.magnitude().is_finite() {
        return Err(Error::InvalidArgument(
            "nonfinite preconditioner pivot".into(),
        ));
    }
    Ok(())
}

impl<T: Field> Ilu0<T> {
    /// Transfer the factored inverse to a backend once. No CPU readbacks are
    /// required between triangular dependency levels during application.
    pub fn operator<B: Backend>(&self) -> Result<TriangularFactors<T, B>, Error> {
        let n = self.diagonal.len();
        let mut lower = Vec::new();
        let mut upper = Vec::new();
        for row in 0..n {
            lower.push((row, row, T::one()));
            for k in self.offsets[row] as usize..self.offsets[row + 1] as usize {
                let entry = (row, self.columns[k] as usize, self.factors[k]);
                if entry.1 < row {
                    lower.push(entry);
                } else {
                    upper.push(entry);
                }
            }
        }
        Ok(TriangularFactors::new(
            TriangularOperator::new(CsrMatrix::from_triplets(n, n, lower), Triangle::Lower, true)?,
            TriangularOperator::new(
                CsrMatrix::from_triplets(n, n, upper),
                Triangle::Upper,
                false,
            )?,
        )?
        .to_backend::<B>())
    }
    pub fn new(matrix: &CsrMatrix<T>) -> Result<Self, Error> {
        if matrix.rows() != matrix.cols() {
            return Err(Error::shape("ILU requires a square matrix"));
        }
        let offsets = matrix.row_offsets().to_vec();
        let columns = matrix.column_indices().to_vec();
        let mut factors = matrix.values().to_vec();
        let mut diagonal = Vec::with_capacity(matrix.rows());
        for row in 0..matrix.rows() {
            let start = offsets[row] as usize;
            let end = offsets[row + 1] as usize;
            let local = columns[start..end]
                .binary_search(&(row as u32))
                .map_err(|_| Error::Singular)?;
            diagonal.push(start + local);
        }
        for row in 0..matrix.rows() {
            let end = offsets[row + 1] as usize;
            for p in offsets[row] as usize..diagonal[row] {
                let lower_col = columns[p] as usize;
                check_pivot(factors[diagonal[lower_col]])?;
                let multiplier = factors[p] / factors[diagonal[lower_col]];
                factors[p] = multiplier;
                for q in diagonal[lower_col] + 1..offsets[lower_col + 1] as usize {
                    if let Ok(k) = columns[p + 1..end].binary_search(&columns[q]) {
                        let slot = p + 1 + k;
                        factors[slot] = factors[slot] - multiplier * factors[q];
                    }
                }
            }
            check_pivot(factors[diagonal[row]])?;
        }
        if factors.iter().any(|v| !v.magnitude().is_finite()) {
            return Err(Error::InvalidArgument("ILU factors overflow".into()));
        }
        Ok(Self {
            offsets,
            columns,
            factors,
            diagonal,
        })
    }
}

impl<T: Field> Preconditioner<T> for Ilu0<T> {
    fn size(&self) -> usize {
        self.diagonal.len()
    }
    fn apply(&self, rhs: &[T], result: &mut [T]) {
        assert_eq!(rhs.len(), self.size());
        assert_eq!(result.len(), self.size());
        result.copy_from_slice(rhs);
        for row in 0..self.size() {
            for k in self.offsets[row] as usize..self.diagonal[row] {
                result[row] = result[row] - self.factors[k] * result[self.columns[k] as usize];
            }
        }
        for row in (0..self.size()).rev() {
            for k in self.diagonal[row] + 1..self.offsets[row + 1] as usize {
                result[row] = result[row] - self.factors[k] * result[self.columns[k] as usize];
            }
            result[row] = result[row] / self.factors[self.diagonal[row]];
        }
    }
}

fn rotation<T: Field>(a: T, b: T) -> (f64, T) {
    let (aa, bb) = (a.magnitude(), b.magnitude());
    if bb == 0.0 {
        (1.0, T::zero())
    } else if aa == 0.0 {
        (0.0, b.conj() / T::from_real(bb))
    } else {
        let length = aa.hypot(bb);
        (
            aa / length,
            (a / T::from_real(aa)) * (b.conj() / T::from_real(length)),
        )
    }
}

fn rotate<T: Field>(a: T, b: T, c: f64, s: T) -> (T, T) {
    let c = T::from_real(c);
    (c * a + s * b, -s.conj() * a + c * b)
}

/// Solve `A x = b` starting from the supplied `x`. Iteration exhaustion and
/// breakdown are returned in the report, never reported as convergence.
pub fn gmres<T: Field, B: OperatorBackend<T>, O: LinearOperator<T, B> + ?Sized>(
    a: &O,
    b: &Vector<T, B>,
    x: &mut Vector<T, B>,
    options: GmresOptions,
) -> Result<SolveReport, Error> {
    gmres_with_orthogonalization(a, b, x, options, Orthogonalization::Backend)
}

/// Solve with an explicit Arnoldi strategy. `Backend` uses batched CGS2 on
/// Metal; `ModifiedGramSchmidt` retains the sequential reference path.
pub fn gmres_with_orthogonalization<
    T: Field,
    B: OperatorBackend<T>,
    O: LinearOperator<T, B> + ?Sized,
>(
    a: &O,
    b: &Vector<T, B>,
    x: &mut Vector<T, B>,
    options: GmresOptions,
    orthogonalization: Orthogonalization,
) -> Result<SolveReport, Error> {
    solve(a, b, x, options, orthogonalization, |input, output| {
        B::axpby(
            input.storage(),
            output.storage_mut(),
            input.len(),
            T::one(),
            T::zero(),
        )
    })
}

/// GMRES with right preconditioning. Only the operator and preconditioner
/// interfaces are required; the operator may be a nested block composition.
pub fn gmres_preconditioned<
    T: Field,
    O: LinearOperator<T> + ?Sized,
    P: Preconditioner<T> + ?Sized,
>(
    a: &O,
    b: &Vector<T>,
    x: &mut Vector<T>,
    preconditioner: &P,
    options: GmresOptions,
) -> Result<SolveReport, Error> {
    if preconditioner.size() != b.len() {
        return Err(Error::shape("GMRES preconditioner has incompatible size"));
    }
    solve(
        a,
        b,
        x,
        options,
        Orthogonalization::Backend,
        |input, output| preconditioner.apply(input.as_slice(), output.data_mut()),
    )
}

/// Solve using a backend-resident inverse preconditioning operator.
///
/// `inverse` applies `M^-1`, not `M`. For Metal this keeps all full-sized
/// Krylov vectors resident, including preconditioning and orthogonalization.
pub fn gmres_preconditioned_operator<
    T: Field,
    B: OperatorBackend<T>,
    O: LinearOperator<T, B> + ?Sized,
    P: LinearOperator<T, B> + ?Sized,
>(
    a: &O,
    b: &Vector<T, B>,
    x: &mut Vector<T, B>,
    inverse: &P,
    options: GmresOptions,
) -> Result<SolveReport, Error> {
    if inverse.shape() != (b.len(), b.len()) {
        return Err(Error::shape(
            "GMRES inverse preconditioner has incompatible shape",
        ));
    }
    solve(
        a,
        b,
        x,
        options,
        Orthogonalization::Backend,
        |input, output| inverse.apply(input, output),
    )
}

fn solve<T: Field, B: OperatorBackend<T>, O: LinearOperator<T, B> + ?Sized>(
    a: &O,
    b: &Vector<T, B>,
    x: &mut Vector<T, B>,
    options: GmresOptions,
    orthogonalization: Orthogonalization,
    precondition: impl Fn(&Vector<T, B>, &mut Vector<T, B>),
) -> Result<SolveReport, Error> {
    let n = b.len();
    if a.shape() != (n, n) || x.len() != n {
        return Err(Error::shape(
            "GMRES requires square compatible operator, vectors and preconditioner",
        ));
    }
    options.validate()?;
    let mut report = SolveReport {
        reason: StopReason::IterationLimit,
        iterations: 0,
        residual_norm: f64::INFINITY,
        residual_history: Vec::new(),
    };
    report.reason = iterate(
        a,
        b,
        x,
        options,
        orthogonalization,
        precondition,
        &mut report,
    );
    Ok(report)
}

/// Restart cycles until one of them, or the true residual, gives a reason to
/// stop.
fn iterate<T: Field, B: OperatorBackend<T>, O: LinearOperator<T, B> + ?Sized>(
    a: &O,
    b: &Vector<T, B>,
    x: &mut Vector<T, B>,
    options: GmresOptions,
    orthogonalization: Orthogonalization,
    precondition: impl Fn(&Vector<T, B>, &mut Vector<T, B>),
    report: &mut SolveReport,
) -> StopReason {
    let n = b.len();
    let rhs_norm = B::norm(b.storage(), n);
    if !rhs_norm.is_finite() || !B::norm(x.storage(), n).is_finite() {
        return StopReason::NonFinite;
    }
    let tolerance = options
        .absolute_tolerance
        .max(options.relative_tolerance * rhs_norm);
    let mut work = Vector::<T, B>::filled(n, T::zero());
    let mut input = Vector::<T, B>::filled(n, T::zero());
    let mut breakdown = false;
    loop {
        a.apply(x, &mut work);
        B::axpby(b.storage(), work.storage_mut(), n, T::one(), -T::one());
        let residual = B::norm(work.storage(), n);
        report.residual_norm = residual;
        report.residual_history.push(residual);
        if !residual.is_finite() || !tolerance.is_finite() {
            return StopReason::NonFinite;
        }
        if residual <= tolerance {
            return StopReason::Converged;
        }
        if breakdown {
            return StopReason::Breakdown;
        }
        if report.iterations == options.max_iterations {
            return StopReason::IterationLimit;
        }

        let steps = options
            .restart
            .min(options.max_iterations - report.iterations)
            .min(n);
        let batched = B::BATCHED_ARNOLDI && orthogonalization == Orthogonalization::Backend;
        let mut cycle = Cycle::new(&work, residual, steps, batched);
        for _ in 0..steps {
            precondition(cycle.direction(), &mut input);
            a.apply(&input, &mut work);
            let Some(estimate) = cycle.step(&input, &mut work) else {
                return StopReason::NonFinite;
            };
            report.iterations += 1;
            if cycle.breakdown || estimate <= tolerance {
                break;
            }
        }
        breakdown = cycle.breakdown;
        let Some(candidate) = cycle.solution(x) else {
            return StopReason::Breakdown;
        };
        if !B::norm(candidate.storage(), n).is_finite() {
            return StopReason::NonFinite;
        }
        *x = candidate;
    }
}

/// One restart cycle: an Arnoldi basis, and the least-squares problem over it
/// kept triangular by rotations.
struct Cycle<T: Field, B: OperatorBackend<T>> {
    /// The orthonormal basis, or only its last vector when `packed` holds it.
    basis: Vec<Vector<T, B>>,
    /// The basis as rows, for a backend that orthogonalizes against all of it
    /// at once.
    packed: Option<Matrix<T, B>>,
    /// Each basis vector, preconditioned.
    preconditioned: Vec<Vector<T, B>>,
    /// The Hessenberg matrix by columns, triangular once rotated.
    columns: Vec<Vec<T>>,
    rotations: Vec<(f64, T)>,
    /// The rotated right-hand side. Its last entry is the residual's norm.
    rhs: Vec<T>,
    /// Whether the last step left nothing outside the basis.
    breakdown: bool,
}

impl<T: Field, B: OperatorBackend<T>> Cycle<T, B> {
    /// A cycle of at most `steps` from `residual`, whose norm is `norm`.
    fn new(residual: &Vector<T, B>, norm: f64, steps: usize, batched: bool) -> Self {
        let mut basis = Vec::with_capacity(steps + 1);
        basis.push(normalized(residual, norm));
        Cycle {
            basis,
            packed: batched.then(|| Matrix::filled(steps + 1, residual.len(), T::zero())),
            preconditioned: Vec::with_capacity(steps),
            columns: Vec::with_capacity(steps),
            rotations: Vec::with_capacity(steps),
            rhs: vec![T::from_real(norm)],
            breakdown: false,
        }
    }

    /// The newest basis vector.
    fn direction(&self) -> &Vector<T, B> {
        self.basis
            .last()
            .expect("a cycle starts with one basis vector")
    }

    /// Extend the basis by `image`, the operator applied to `input`, the
    /// preconditioned [`direction`](Self::direction). Returns the estimated
    /// residual norm, or `None` if the arithmetic left the finite numbers.
    fn step(&mut self, input: &Vector<T, B>, image: &mut Vector<T, B>) -> Option<f64> {
        self.preconditioned.push(input.to_backend::<B>());
        let (mut column, before, after) = self.orthogonalize(image);
        if !before.is_finite() || !after.is_finite() {
            return None;
        }
        self.breakdown = after <= 10.0 * T::epsilon() * before;
        if !self.breakdown {
            let next = normalized(image, after);
            if self.packed.is_some() {
                self.basis.clear();
            }
            self.basis.push(next);
        }

        let last = column.len();
        column.push(T::from_real(after));
        for (i, &(c, s)) in self.rotations.iter().enumerate() {
            (column[i], column[i + 1]) = rotate(column[i], column[i + 1], c, s);
        }
        let (c, s) = rotation(column[last - 1], column[last]);
        (column[last - 1], column[last]) = rotate(column[last - 1], column[last], c, s);
        let (kept, estimate) = rotate(self.rhs[last - 1], T::zero(), c, s);
        self.rhs[last - 1] = kept;
        self.rhs.push(estimate);
        self.rotations.push((c, s));
        self.columns.push(column);
        Some(estimate.magnitude())
    }

    /// Remove the basis from `image`. Returns its coefficients, and the norm of
    /// `image` before and after.
    fn orthogonalize(&mut self, image: &mut Vector<T, B>) -> (Vec<T>, f64, f64) {
        let n = image.len();
        let step = self.columns.len();
        if let Some(packed) = &mut self.packed {
            let strided = |offset| Strided {
                offset,
                strides: &[1],
            };
            let newest = Region {
                source: self.basis[self.basis.len() - 1].storage(),
                shape: &[n],
                from: strided(0),
                to: strided(step * n),
            };
            B::strided_write(packed.storage_mut(), newest);
            return B::orthogonalize(packed.storage(), n, step + 1, image.storage_mut());
        }
        let before = B::norm(image.storage(), n);
        let mut coefficients = vec![T::zero(); step + 1];
        // A second pass removes what rounding left behind in the first.
        for _ in 0..2 {
            for (basis, coefficient) in self.basis.iter().zip(&mut coefficients) {
                let projection = B::inner(basis.storage(), image.storage(), n);
                *coefficient = *coefficient + projection;
                B::axpby(
                    basis.storage(),
                    image.storage_mut(),
                    n,
                    -projection,
                    T::one(),
                );
            }
        }
        (coefficients, before, B::norm(image.storage(), n))
    }

    /// `x` plus the correction that minimizes the residual over the basis, or
    /// `None` if the triangular system is singular.
    fn solution(self, x: &Vector<T, B>) -> Option<Vector<T, B>> {
        let count = self.columns.len();
        let mut coefficients = vec![T::zero(); count];
        for i in (0..count).rev() {
            let mut value = self.rhs[i];
            for (column, &coefficient) in self.columns.iter().zip(&coefficients).skip(i + 1) {
                value = value - column[i] * coefficient;
            }
            let diagonal = self.columns[i][i];
            if diagonal.is_zero() {
                return None;
            }
            coefficients[i] = value / diagonal;
        }
        let mut solution = x.to_backend::<B>();
        for (coefficient, z) in coefficients.into_iter().zip(&self.preconditioned) {
            B::axpby(
                z.storage(),
                solution.storage_mut(),
                x.len(),
                coefficient,
                T::one(),
            );
        }
        Some(solution)
    }
}

/// A copy of `vector` divided by `norm`.
fn normalized<T: Field, B: OperatorBackend<T>>(vector: &Vector<T, B>, norm: f64) -> Vector<T, B> {
    let mut unit = vector.to_backend::<B>();
    let scale = T::one() / T::from_real(norm);
    B::scale(unit.storage_mut(), 0, vector.len(), scale);
    unit
}
