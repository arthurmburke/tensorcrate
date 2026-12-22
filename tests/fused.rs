//! Fused elementwise programs.
//!
//! The contract is that fusion changes where intermediates live and nothing
//! else, so the oracle throughout is the unfused computation: on the host a
//! fused program must agree with it bit for bit, and on Metal — which builds
//! with fast math — within the tolerance the unfused kernels already have.

use half::{bf16, f16};
use tensorcrate::optim::{AdaGrad, Adam, Momentum, Parameter, RmsProp, Rule, Sgd};
use tensorcrate::tensors::fused::{
    self, Algebra, Builder, DType, Decl, Fusable, Instr, Mode, Program, ProgramError, Remap, Var,
};
use tensorcrate::tensors::{
    Analytic, Axis, BinaryOp, Compare, Host, Kernels, Matrix, Tensor, Vector,
};

#[cfg(all(feature = "metal", target_os = "macos"))]
use tensorcrate::tensors::Metal;

/// A small deterministic generator, so a failure reproduces.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn uniform(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * (self.next() as f32 / (1u64 << 31) as f32)
    }

    fn vector(&mut self, len: usize, low: f32, high: f32) -> Vec<f32> {
        (0..len).map(|_| self.uniform(low, high)).collect()
    }
}

fn assert_bits_eq(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: lengths differ");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.to_bits() == e.to_bits(),
            "{what}: element {i} is {a:?} ({:#010x}), expected {e:?} ({:#010x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

/// Lengths that straddle the SIMD lane width, the SIMD dispatch threshold and
/// the interpreter's 1024-element tiles.
const LENGTHS: [usize; 9] = [0, 1, 3, 15, 16, 17, 1023, 1025, 3001];

// ---- the optimizers, against their unfused definitions ----------------------

/// The update rules exactly as they were written before fusion, one kernel per
/// operation. The fused rules must reproduce these bit for bit on the host.
mod reference {
    use tensorcrate::optim::Parameter;

    pub fn sgd<P: Parameter<Elem = f32>>(rate: f32, p: &mut P, g: &P) {
        *p = p.subtract(&g.scale(rate));
    }

    pub fn momentum<P: Parameter<Elem = f32>>(
        rate: f32,
        mu: f32,
        nesterov: bool,
        velocity: &mut Option<P>,
        p: &mut P,
        g: &P,
    ) {
        let v = match velocity.take() {
            Some(previous) => previous.scale(mu).add(g),
            None => g.duplicate(),
        };
        let step = if nesterov {
            g.add(&v.scale(mu))
        } else {
            v.duplicate()
        };
        *p = p.subtract(&step.scale(rate));
        *velocity = Some(v);
    }

    pub fn adagrad<P: Parameter<Elem = f32>>(
        rate: f32,
        eps: f32,
        total: &mut Option<P>,
        p: &mut P,
        g: &P,
    ) {
        let squared = g.multiply(g);
        let t = match total.take() {
            Some(previous) => previous.add(&squared),
            None => squared,
        };
        let step = g.divide(&t.sqrt().shift(eps));
        *p = p.subtract(&step.scale(rate));
        *total = Some(t);
    }

    pub fn rmsprop<P: Parameter<Elem = f32>>(
        rate: f32,
        decay: f32,
        eps: f32,
        mean_square: &mut Option<P>,
        p: &mut P,
        g: &P,
    ) {
        let squared = g.multiply(g).scale(1.0 - decay);
        let ms = match mean_square.take() {
            Some(previous) => previous.scale(decay).add(&squared),
            None => squared,
        };
        let step = g.divide(&ms.sqrt().shift(eps));
        *p = p.subtract(&step.scale(rate));
        *mean_square = Some(ms);
    }

    pub struct Adam<P> {
        pub first: Option<P>,
        pub second: Option<P>,
        pub steps: u32,
    }

    pub fn adam<P: Parameter<Elem = f32>>(
        (rate, b1, b2, eps): (f32, f32, f32, f32),
        state: &mut Adam<P>,
        p: &mut P,
        g: &P,
    ) {
        state.steps += 1;
        let first = match state.first.take() {
            Some(previous) => previous.scale(b1).add(&g.scale(1.0 - b1)),
            None => g.scale(1.0 - b1),
        };
        let squared = g.multiply(g);
        let second = match state.second.take() {
            Some(previous) => previous.scale(b2).add(&squared.scale(1.0 - b2)),
            None => squared.scale(1.0 - b2),
        };
        let c1 = 1.0 - b1.powi(state.steps as i32);
        let c2 = 1.0 - b2.powi(state.steps as i32);
        let step = first
            .scale(c1.recip())
            .divide(&second.scale(c2.recip()).sqrt().shift(eps));
        *p = p.subtract(&step.scale(rate));
        state.first = Some(first);
        state.second = Some(second);
    }
}

/// Drive every rule and its reference side by side for several steps, with a
/// fresh gradient each step: under [`Algebra::Exact`] they must agree bit for
/// bit after each one, and under [`Algebra::Reassociate`] — which may regroup
/// the update's arithmetic — to within rounding.
fn rules_match_their_references<P: Parameter<Elem = f32>>(
    start: &P,
    gradients: &[P],
    bits: impl Fn(&P) -> Vec<f32>,
) {
    fused::with_algebra(Algebra::Exact, || {
        rules_agree(start, gradients, &|a: &P, b: &P, what: &str| {
            assert_bits_eq(&bits(a), &bits(b), what)
        })
    });
    fused::with_algebra(Algebra::Reassociate, || {
        rules_agree(start, gradients, &|a: &P, b: &P, what: &str| {
            for (i, (x, y)) in bits(a).iter().zip(bits(b)).enumerate() {
                assert!(
                    (x - y).abs() <= 1e-5 * (1.0 + y.abs()),
                    "{what}, reassociated: element {i} is {x}, expected {y}"
                );
            }
        })
    });
}

fn rules_agree<P: Parameter<Elem = f32>>(start: &P, gradients: &[P], same: &dyn Fn(&P, &P, &str)) {
    let (mut fused, mut unfused) = (start.duplicate(), start.duplicate());
    let mut rule = Sgd::new(0.05);
    for g in gradients {
        rule.update(&mut fused, g.as_gradient());
        reference::sgd(0.05, &mut unfused, g);
        same(&fused, &unfused, "sgd");
    }

    for nesterov in [false, true] {
        let (mut fused, mut unfused) = (start.duplicate(), start.duplicate());
        let mut rule = if nesterov {
            Momentum::nesterov(0.05, 0.9)
        } else {
            Momentum::new(0.05, 0.9)
        };
        let mut velocity = None;
        for g in gradients {
            rule.update(&mut fused, g.as_gradient());
            reference::momentum(0.05, 0.9, nesterov, &mut velocity, &mut unfused, g);
            same(&fused, &unfused, "momentum");
        }
    }

    let (mut fused, mut unfused) = (start.duplicate(), start.duplicate());
    let mut rule = AdaGrad::new(0.1);
    let mut total = None;
    for g in gradients {
        rule.update(&mut fused, g.as_gradient());
        reference::adagrad(0.1, 1e-8, &mut total, &mut unfused, g);
        same(&fused, &unfused, "adagrad");
    }

    let (mut fused, mut unfused) = (start.duplicate(), start.duplicate());
    let mut rule = RmsProp::new(0.01);
    let mut mean_square = None;
    for g in gradients {
        rule.update(&mut fused, g.as_gradient());
        reference::rmsprop(0.01, 0.9, 1e-8, &mut mean_square, &mut unfused, g);
        same(&fused, &unfused, "rmsprop");
    }

    let (mut fused, mut unfused) = (start.duplicate(), start.duplicate());
    let mut rule = Adam::new(0.001);
    let mut state = reference::Adam {
        first: None,
        second: None,
        steps: 0,
    };
    for g in gradients {
        rule.update(&mut fused, g.as_gradient());
        reference::adam((0.001, 0.9, 0.999, 1e-8), &mut state, &mut unfused, g);
        same(&fused, &unfused, "adam");
    }

    // `reset` discards the moments, and the next step is a first step again.
    rule.reset();
    let mut fresh = start.duplicate();
    let mut state = reference::Adam {
        first: None,
        second: None,
        steps: 0,
    };
    let mut expected = start.duplicate();
    rule.update(&mut fresh, gradients[0].as_gradient());
    reference::adam(
        (0.001, 0.9, 0.999, 1e-8),
        &mut state,
        &mut expected,
        &gradients[0],
    );
    same(&fresh, &expected, "adam after reset");
}

#[test]
fn fused_rules_reproduce_the_unfused_updates_bit_for_bit_on_vectors() {
    let mut rng = Lcg(7);
    for len in LENGTHS {
        let start = Vector::new(rng.vector(len, -2.0, 2.0));
        let gradients: Vec<_> = (0..4)
            .map(|_| Vector::new(rng.vector(len, -5.0, 5.0)))
            .collect();
        rules_match_their_references(&start, &gradients, |v: &Vector<f32>| v.to_vec());
    }
}

#[test]
fn fused_rules_reproduce_the_unfused_updates_bit_for_bit_on_matrices() {
    let mut rng = Lcg(11);
    for (rows, cols) in [(1, 1), (3, 5), (37, 29), (64, 64)] {
        let start = Matrix::from_flat(rows, cols, rng.vector(rows * cols, -1.0, 1.0));
        let gradients: Vec<_> = (0..3)
            .map(|_| Matrix::from_flat(rows, cols, rng.vector(rows * cols, -3.0, 3.0)))
            .collect();
        rules_match_their_references(&start, &gradients, |m: &Matrix<f32>| m.as_slice().to_vec());
    }
}

#[test]
fn fused_rules_reproduce_the_unfused_updates_bit_for_bit_on_scalars() {
    let gradients = [0.5f32, -1.25, 3.0, 1e-3];
    rules_match_their_references(&0.75f32, &gradients, |x: &f32| vec![*x]);
}

// ---- arbitrary programs, fused against unfused --------------------------------

const UNARIES: [Analytic; 6] = [
    Analytic::Sqrt,
    Analytic::Exp,
    Analytic::Sin,
    Analytic::Tanh,
    Analytic::Ln,
    Analytic::Arctan,
];

const BINARIES: [BinaryOp; 5] = [
    BinaryOp::Add,
    BinaryOp::Sub,
    BinaryOp::Mul,
    BinaryOp::Div,
    BinaryOp::Rem,
];

/// A random program over `inputs` `f32` vectors of `len` with `outputs` outputs.
fn random_program(
    rng: &mut Lcg,
    len: usize,
    inputs: usize,
    outputs: usize,
    metal: bool,
) -> Program {
    loop {
        let mut b = Builder::new();
        let mut values: Vec<Var> = (0..inputs)
            .map(|_| b.input(Decl::vector(DType::F32, len)))
            .collect();
        for _ in 0..rng.below(24) + 2 {
            let pick = |rng: &mut Lcg, values: &[Var]| values[rng.below(values.len())];
            let value = match rng.below(10) {
                0 => b.constant(rng.uniform(-2.0, 2.0)),
                1 | 2 => {
                    let op = UNARIES[rng.below(UNARIES.len())];
                    let a = pick(rng, &values);
                    b.unary(op, a)
                }
                3 => {
                    let op = Compare::ALL[rng.below(Compare::ALL.len())];
                    let (x, y) = (pick(rng, &values), pick(rng, &values));
                    b.compare(op, x, y)
                }
                _ => {
                    let ops = if metal { &BINARIES[..4] } else { &BINARIES[..] };
                    let op = ops[rng.below(ops.len())];
                    let (x, y) = (pick(rng, &values), pick(rng, &values));
                    b.binary(op, x, y)
                }
            };
            values.push(value);
        }
        // Store the most recent values, which usually depend on the most.
        for k in 0..outputs {
            let value = values[values.len() - 1 - k.min(values.len() - 1)];
            b.output(value, DType::F32);
        }
        if let Ok(program) = b.build() {
            return program;
        }
    }
}

fn run_on<B: Kernels>(program: &Program, inputs: &[Vector<f32>]) -> Vec<Vec<f32>> {
    let inputs: Vec<Vector<f32, B>> = inputs.iter().map(|v| v.to_backend::<B>()).collect();
    let refs: Vec<&dyn Fusable<B>> = inputs.iter().map(|v| v as &dyn Fusable<B>).collect();
    program
        .run(&refs, &mut [])
        .into_iter()
        .map(|output| output.into_vector::<f32>().to_vec())
        .collect()
}

#[test]
fn random_programs_agree_with_their_unfused_evaluation_bit_for_bit() {
    let mut rng = Lcg(2026);
    for case in 0..120 {
        let inputs = rng.below(4) + 1;
        let outputs = rng.below(3) + 1;
        let len = LENGTHS[case % LENGTHS.len()];
        let program = random_program(&mut rng, len, inputs, outputs, false);
        let values: Vec<Vector<f32>> = (0..inputs)
            .map(|_| Vector::new(rng.vector(len, -3.0, 3.0)))
            .collect();

        let fused = run_on::<Host>(&program, &values);
        let unfused = fused::with_mode(Mode::Unfused, || run_on::<Host>(&program, &values));
        for (k, (f, u)) in fused.iter().zip(&unfused).enumerate() {
            assert_bits_eq(
                f,
                u,
                &format!("case {case}, output {k}, len {len}\n{program}"),
            );
        }
    }
}

#[test]
fn remapped_loads_read_transposed_and_broadcast_operands() {
    // out[r][c] = a[r][c] + bᵀ[r][c] · row[c] − col[r], over a 3×4 space.
    let mut b = Builder::<f32>::new();
    let a = b.input(Decl::matrix(DType::F32, (3, 4)));
    let t = b.input(Decl::matrix(DType::F32, (4, 3)));
    let t = b.transpose(t, 0, 1);
    let row = b.input(Decl::vector(DType::F32, 4));
    let col = b.input(Decl::matrix(DType::F32, (3, 1)));
    let product = b.mul(t, row);
    let sum = b.add(a, product);
    let out = b.sub(sum, col);
    b.output(out, DType::F32);
    let program = b.build().unwrap();

    let a = Matrix::from_flat(3, 4, (0..12).map(|i| i as f32).collect::<Vec<_>>());
    let bt = Matrix::from_flat(4, 3, (0..12).map(|i| 0.5 * i as f32).collect::<Vec<_>>());
    let row = Vector::new([1.0f32, 2.0, 3.0, 4.0]);
    let col = Vector::new([10.0f32, 20.0, 30.0]);

    let expected: Vec<f32> = (0..3)
        .flat_map(|r| {
            let (a, bt, row, col) = (&a, &bt, &row, &col);
            (0..4)
                .map(move |c| a.as_slice()[r * 4 + c] + bt.as_slice()[c * 3 + r] * row[c] - col[r])
        })
        .collect();

    let inputs: [&dyn Fusable<Host>; 4] = [&a, &bt, &row, &col];
    let fused = program.run(&inputs, &mut []).remove(0).into_matrix::<f32>();
    assert_eq!(fused.shape(), (3, 4));
    assert_bits_eq(fused.as_slice(), &expected, "remapped");

    let unfused = fused::with_mode(Mode::Unfused, || {
        program.run(&inputs, &mut []).remove(0).into_matrix::<f32>()
    });
    assert_bits_eq(unfused.as_slice(), &expected, "remapped, unfused");
}

#[test]
fn remaps_survive_tile_boundaries() {
    // A tall space, so tiles start mid-row, with every remap in one program.
    let mut rng = Lcg(5);
    let (rows, cols) = (300, 7);
    let mut b = Builder::<f32>::new();
    let t = b.input(Decl::matrix(DType::F32, (cols, rows)));
    let t = b.transpose(t, 0, 1);
    let row = b.input(Decl::vector(DType::F32, cols));
    let col = b.input(Decl::matrix(DType::F32, (rows, 1)));
    let x = b.mul(t, row);
    let y = b.add(x, col);
    b.output(y, DType::F32);
    let program = b.build().unwrap();

    let t = Matrix::from_flat(cols, rows, rng.vector(rows * cols, -1.0, 1.0));
    let row = Vector::new(rng.vector(cols, -1.0, 1.0));
    let col = Vector::new(rng.vector(rows, -1.0, 1.0));
    let inputs: [&dyn Fusable<Host>; 3] = [&t, &row, &col];
    let fused = program.run(&inputs, &mut []).remove(0).into_vector::<f32>();
    let unfused = fused::with_mode(Mode::Unfused, || {
        program.run(&inputs, &mut []).remove(0).into_vector::<f32>()
    });
    assert_bits_eq(fused.as_slice(), unfused.as_slice(), "tall remap");
}

/// Run `f` on this thread's host kernels limited to `threads` threads.
fn on_threads<R>(threads: usize, f: impl FnOnce() -> R) -> R {
    tensorcrate::set_host_threads(threads);
    let result = f();
    tensorcrate::set_host_threads(0);
    result
}

#[test]
fn programs_split_across_threads_match_one_thread_bit_for_bit() {
    // Long enough that every program here is split, with rows that tiles and
    // thread ranges start in the middle of.
    let mut rng = Lcg(77);
    let (rows, cols) = (997, 601);
    let len = rows * cols;
    let mut b = Builder::<f32>::new();
    let a = b.input(Decl::matrix(DType::F32, (rows, cols)));
    let t = b.input(Decl::matrix(DType::F32, (cols, rows)));
    let t = b.transpose(t, 0, 1);
    let row = b.input(Decl::vector(DType::F32, cols));
    let col = b.input(Decl::matrix(DType::F32, (rows, 1)));
    let half = b.input(Decl::matrix(DType::F16, (rows, cols)));
    let x = b.update(Decl::matrix(DType::F32, (rows, cols)));
    let product = b.mul(t, row);
    let sum = b.add(a, product);
    let shifted = b.sub(sum, col);
    let squashed = b.unary(Analytic::Tanh, shifted);
    let with_half = b.add(squashed, half);
    let new_x = b.add(x, with_half);
    b.set(0, new_x);
    b.output(shifted, DType::F32);
    b.output(with_half, DType::F16);
    let program = b.build().unwrap();

    let a = Matrix::from_flat(rows, cols, rng.vector(len, -2.0, 2.0));
    let t = Matrix::from_flat(cols, rows, rng.vector(len, -2.0, 2.0));
    let row = Vector::new(rng.vector(cols, -1.0, 1.0));
    let col = Vector::new(rng.vector(rows, -1.0, 1.0));
    let half: Vector<f16> = Vector::new(
        rng.vector(len, -1.0, 1.0)
            .into_iter()
            .map(f16::from_f32)
            .collect::<Vec<_>>(),
    );
    let start = Matrix::from_flat(rows, cols, rng.vector(len, -1.0, 1.0));
    let run = |threads: usize, mode: Mode| {
        on_threads(threads, || {
            fused::with_mode(mode, || {
                let mut x = start.clone();
                let inputs: [&dyn Fusable<Host>; 5] = [&a, &t, &row, &col, &half];
                let mut outputs = program.run(&inputs, &mut [&mut x]);
                let narrow = outputs.pop().unwrap().into_vector::<f16>();
                let wide = outputs.pop().unwrap().into_vector::<f32>();
                let narrow: Vec<f32> = narrow.as_slice().iter().map(|h| h.to_f32()).collect();
                (x.as_slice().to_vec(), wide.to_vec(), narrow)
            })
        })
    };
    let one = run(1, Mode::Fused);
    let many = run(0, Mode::Fused);
    let unfused = run(0, Mode::Unfused);
    for (what, expected) in [("one thread", &one), ("unfused", &unfused)] {
        assert_bits_eq(&many.0, &expected.0, &format!("updated, against {what}"));
        assert_bits_eq(&many.1, &expected.1, &format!("f32 output, against {what}"));
        assert_bits_eq(&many.2, &expected.2, &format!("f16 output, against {what}"));
    }
}

#[test]
fn long_random_programs_agree_with_their_unfused_evaluation_bit_for_bit() {
    let mut rng = Lcg(31);
    for case in 0..12 {
        let inputs = rng.below(3) + 1;
        let outputs = rng.below(3) + 1;
        let len = 300_001 + case * 4099;
        let program = random_program(&mut rng, len, inputs, outputs, false);
        let values: Vec<Vector<f32>> = (0..inputs)
            .map(|_| Vector::new(rng.vector(len, -3.0, 3.0)))
            .collect();
        let fused = run_on::<Host>(&program, &values);
        let one = on_threads(1, || run_on::<Host>(&program, &values));
        let unfused = fused::with_mode(Mode::Unfused, || run_on::<Host>(&program, &values));
        for (k, ((f, o), u)) in fused.iter().zip(&one).zip(&unfused).enumerate() {
            let what = format!("case {case}, output {k}, len {len}\n{program}");
            assert_bits_eq(f, o, &format!("{what}\nagainst one thread"));
            assert_bits_eq(f, u, &format!("{what}\nagainst unfused"));
        }
    }
}

/// Each shape of program the host runs as one direct kernel, over vectors of
/// `len`: a function of the input, an operation with a constant on either side,
/// and an operation on two inputs in either order. With each, its input count.
fn single_operation_programs(len: usize) -> Vec<(Program, usize)> {
    let vector = Decl::vector(DType::F32, len);
    let mut programs: Vec<(Program, usize)> = Vec::new();
    for &op in &UNARIES {
        let mut b = Builder::<f32>::new();
        let x = b.input(vector.clone());
        let y = b.unary(op, x);
        b.output(y, DType::F32);
        programs.push((b.build().unwrap(), 1));
    }
    for constant_left in [false, true] {
        for &op in &BINARIES {
            let mut b = Builder::<f32>::new();
            let x = b.input(vector.clone());
            let c = b.constant(1.75);
            let y = if constant_left {
                b.binary(op, c, x)
            } else {
                b.binary(op, x, c)
            };
            b.output(y, DType::F32);
            programs.push((b.build().unwrap(), 1));
        }
        for op in Compare::ALL {
            let mut b = Builder::<f32>::new();
            let x = b.input(vector.clone());
            let c = b.constant(0.5);
            let y = if constant_left {
                b.compare(op, c, x)
            } else {
                b.compare(op, x, c)
            };
            b.output(y, DType::F32);
            programs.push((b.build().unwrap(), 1));
        }
        for &op in &BINARIES {
            let mut b = Builder::<f32>::new();
            let (x, y) = (b.input(vector.clone()), b.input(vector.clone()));
            let z = if constant_left {
                b.binary(op, y, x)
            } else {
                b.binary(op, x, y)
            };
            b.output(z, DType::F32);
            programs.push((b.build().unwrap(), 2));
        }
    }
    programs
}

#[test]
fn single_operation_programs_match_their_unfused_evaluation_bit_for_bit() {
    let mut rng = Lcg(404);
    for len in [0, 15, 17, 1025, 200_003] {
        for (program, inputs) in &single_operation_programs(len) {
            let values: Vec<Vector<f32>> = (0..*inputs)
                .map(|_| Vector::new(rng.vector(len, -3.0, 3.0)))
                .collect();
            let fused = run_on::<Host>(program, &values);
            let unfused = fused::with_mode(Mode::Unfused, || run_on::<Host>(program, &values));
            assert_bits_eq(&fused[0], &unfused[0], &format!("len {len}\n{program}"));
        }
    }
}

#[test]
fn in_place_tensors_are_read_then_overwritten() {
    // x ← x·2 + y and y ← x − y, both from the *old* x.
    let mut b = Builder::new();
    let x = b.update(Decl::vector(DType::F32, 2000));
    let y = b.update(Decl::vector(DType::F32, 2000));
    let doubled = b.scale(x, 2.0);
    let new_x = b.add(doubled, y);
    let new_y = b.sub(x, y);
    b.set(0, new_x);
    b.set(1, new_y);
    let program = b.build().unwrap();
    assert_eq!(program.updated(), 2);
    assert_eq!(program.fresh_outputs(), 0);

    let mut x = Vector::new((0..2000).map(|i| i as f32).collect::<Vec<_>>());
    let mut y = Vector::new(vec![1.0f32; 2000]);
    let (old_x, old_y) = (x.to_vec(), y.to_vec());
    let outputs = program.run(&[], &mut [&mut x, &mut y]);
    assert!(outputs.is_empty());
    for i in 0..2000 {
        assert_eq!(x[i], old_x[i] * 2.0 + old_y[i]);
        assert_eq!(y[i], old_x[i] - old_y[i]);
    }
}

#[test]
fn compact_types_widen_on_load_and_narrow_on_store() {
    let mut b = Builder::<f32>::new();
    let h = b.input(Decl::vector(DType::F16, 100));
    let bf = b.input(Decl::vector(DType::Bf16, 100));
    let sum = b.add(h, bf);
    b.output(sum, DType::F32);
    b.output(sum, DType::F16);
    b.output(sum, DType::Bf16);
    let program = b.build().unwrap();

    let mut rng = Lcg(3);
    let a: Vec<f16> = rng
        .vector(100, -50.0, 50.0)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let c: Vec<bf16> = rng
        .vector(100, -50.0, 50.0)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let av = Vector::new(a.clone());
    let cv = Vector::new(c.clone());
    let inputs: [&dyn Fusable<Host>; 2] = [&av, &cv];

    for mode in [Mode::Fused, Mode::Unfused] {
        let mut outputs = fused::with_mode(mode, || program.run(&inputs, &mut [])).into_iter();
        let wide = outputs.next().unwrap().into_vector::<f32>();
        let half = outputs.next().unwrap().into_vector::<f16>();
        let brain = outputs.next().unwrap().into_vector::<bf16>();
        for i in 0..100 {
            let exact = a[i].to_f32() + c[i].to_f32();
            assert_eq!(wide[i].to_bits(), exact.to_bits());
            assert_eq!(half[i].to_bits(), f16::from_f32(exact).to_bits());
            assert_eq!(brain[i].to_bits(), bf16::from_f32(exact).to_bits());
        }
    }
}

// ---- debugging ------------------------------------------------------------------

#[test]
fn a_program_disassembles() {
    let mut b = Builder::new();
    let x = b.input(Decl::vector(DType::F32, 4));
    let y = b.unary(Analytic::Sqrt, x);
    let z = b.shift(y, 1.0);
    b.output(z, DType::Bf16);
    let program = b.build().unwrap();
    assert_eq!(
        program.to_string(),
        "program(f32) -> (bf16) over [4], 0 in place, 2 registers\n\
         \x20   0: r0 = in0\n\
         \x20   1: r0 = Sqrt r0\n\
         \x20   2: r1 = 1.0\n\
         \x20   3: r0 = add r0, r1\n\
         \x20   4: out0 = r0\n"
    );
}

#[test]
fn a_trace_exposes_every_intermediate() {
    let mut b = Builder::new();
    let x = b.input(Decl::vector(DType::F32, 3));
    let y = b.mul(x, x);
    let z = b.shift(y, 1.0);
    b.output(z, DType::F32);
    let program = b.build().unwrap();

    let v = Vector::new([1.0f32, 2.0, 3.0]);
    let trace = program.trace::<Host>(&[&v]);
    assert_eq!(trace.len(), program.code().len());
    let values: Vec<Option<Vec<f32>>> = trace
        .into_iter()
        .map(|step| step.map(|m| m.as_slice().to_vec()))
        .collect();
    assert_eq!(
        values,
        [
            Some(vec![1.0, 2.0, 3.0]),
            Some(vec![1.0, 4.0, 9.0]),
            Some(vec![1.0, 1.0, 1.0]),
            Some(vec![2.0, 5.0, 10.0]),
            None,
        ]
    );
}

#[test]
fn turning_fusion_off_is_scoped_and_restored() {
    assert_eq!(fused::mode(), Mode::Fused);
    fused::with_mode(Mode::Unfused, || {
        assert_eq!(fused::mode(), Mode::Unfused);
        fused::with_mode(Mode::Fused, || assert_eq!(fused::mode(), Mode::Fused));
        assert_eq!(fused::mode(), Mode::Unfused);
    });
    assert_eq!(fused::mode(), Mode::Fused);

    // Restored on unwind, too.
    let _ = std::panic::catch_unwind(|| fused::with_mode(Mode::Unfused, || panic!("inside")));
    assert_eq!(fused::mode(), Mode::Fused);
}

// ---- validation -----------------------------------------------------------------

#[test]
fn malformed_programs_are_rejected() {
    use Instr::*;
    let f = DType::F32;
    let m = || Decl::matrix(f, (2, 2));
    let identity = Remap::identity(2);
    let check = |code: Vec<Instr>, inputs: Vec<Decl>, outputs: Vec<DType>, updated, err| {
        assert_eq!(
            Program::new(&[2, 2], code, inputs, outputs, updated),
            Err(err)
        );
    };
    let load = |input, remap| Load {
        dst: 0,
        input,
        remap,
    };

    check(
        vec![Store { src: 0, output: 0 }],
        vec![],
        vec![f],
        0,
        ProgramError::Undefined { at: 0, reg: 0 },
    );
    check(
        vec![load(1, identity), Store { src: 0, output: 0 }],
        vec![m()],
        vec![f],
        0,
        ProgramError::BadInput { at: 0 },
    );
    check(
        vec![Const {
            dst: 16,
            value: 1.0,
        }],
        vec![],
        vec![f],
        0,
        ProgramError::BadRegister { at: 0 },
    );
    check(
        vec![Const { dst: 0, value: 1.0 }],
        vec![],
        vec![f],
        0,
        ProgramError::OutputNotStoredOnce { output: 0 },
    );
    check(
        vec![
            Const { dst: 0, value: 1.0 },
            Store { src: 0, output: 0 },
            Store { src: 0, output: 0 },
        ],
        vec![],
        vec![f],
        0,
        ProgramError::OutputNotStoredOnce { output: 0 },
    );
    // A remap must walk the space's axes over the input's.
    check(
        vec![load(0, Remap::identity(1)), Store { src: 0, output: 0 }],
        vec![m()],
        vec![f],
        0,
        ProgramError::BadRemap { at: 0 },
    );
    check(
        vec![
            load(0, Remap::new(&[None, Some(0)])),
            Store { src: 0, output: 0 },
        ],
        vec![Decl::vector(f, 3)],
        vec![f],
        0,
        ProgramError::BadRemap { at: 0 },
    );
    // An axis it does not walk must have length one.
    check(
        vec![
            load(0, Remap::new(&[Some(0), None])),
            Store { src: 0, output: 0 },
        ],
        vec![m()],
        vec![f],
        0,
        ProgramError::BadRemap { at: 0 },
    );
    // An in-place tensor read through a remap would race other threads.
    check(
        vec![
            load(0, Remap::permute(&[1, 0])),
            Store { src: 0, output: 0 },
        ],
        vec![m()],
        vec![f],
        1,
        ProgramError::RemappedUpdate { at: 0 },
    );
    // ... and one read after its store would see the new value.
    check(
        vec![
            Const { dst: 0, value: 1.0 },
            Store { src: 0, output: 0 },
            Load {
                dst: 1,
                input: 0,
                remap: identity,
            },
        ],
        vec![m()],
        vec![f],
        1,
        ProgramError::LoadAfterStore { at: 2 },
    );
    // ... and it must have the space's shape.
    check(
        vec![Const { dst: 0, value: 1.0 }, Store { src: 0, output: 0 }],
        vec![Decl::vector(f, 2)],
        vec![f],
        1,
        ProgramError::ShapeMismatch { slot: 0 },
    );
    check(vec![], vec![], vec![], 0, ProgramError::NoOutputs);
    check(
        vec![Const { dst: 0, value: 1.0 }, Store { src: 0, output: 0 }],
        vec![Decl::matrix(DType::F16, (2, 2))],
        vec![f],
        1,
        ProgramError::UpdateTypeMismatch { slot: 0 },
    );
}

#[test]
fn a_hand_written_program_permutes_and_broadcasts() {
    use Instr::*;
    // y[i, j, k] = x[k, i, j] + bias[k], over a 2×3×4 space.
    let f = DType::F32;
    let code = vec![
        Load {
            dst: 0,
            input: 0,
            remap: Remap::permute(&[1, 2, 0]),
        },
        Load {
            dst: 1,
            input: 1,
            remap: Remap::new(&[None, None, Some(0)]),
        },
        Binary {
            dst: 0,
            op: BinaryOp::Add,
            a: 0,
            b: 1,
        },
        Store { src: 0, output: 0 },
    ];
    let program = Program::<f32>::new(
        &[2, 3, 4],
        code,
        vec![Decl::tensor(f, &[4, 2, 3]), Decl::vector(f, 4)],
        vec![f],
        0,
    )
    .unwrap();
    let x = Tensor::<f32>::from_vec(&[4, 2, 3], (0..24).map(|v| v as f32).collect::<Vec<_>>());
    let bias = Vector::new([100.0f32, 200.0, 300.0, 400.0]);
    for mode in [Mode::Fused, Mode::Unfused] {
        let y = fused::with_mode(mode, || program.run::<Host>(&[&x, &bias], &mut []))
            .remove(0)
            .into_tensor::<f32>();
        assert_eq!(y.shape(), [2, 3, 4]);
        for (i, j, k) in indices(2, 3, 4) {
            let want = x.get(&[k, i, j]).unwrap() + bias[k];
            assert_eq!(y.get(&[i, j, k]), Some(want), "{mode:?} at {i} {j} {k}");
        }
    }
}

/// Every index of a `a × b × c` space, in row-major order.
fn indices(a: usize, b: usize, c: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    (0..a).flat_map(move |i| (0..b).flat_map(move |j| (0..c).map(move |k| (i, j, k))))
}

#[test]
fn the_builder_reuses_registers_once_values_die() {
    // A forty-step chain only ever has two values live.
    let mut b = Builder::new();
    let mut x = b.input(Decl::vector(DType::F32, 4));
    for _ in 0..40 {
        x = b.shift(x, 1.0);
    }
    b.output(x, DType::F32);
    let program = b.build().unwrap();
    assert!(program.registers() <= 2, "{program}");

    // Seventeen shared values, summed in one order and multiplied in the
    // other: whichever chain runs first, every value is still owed to the
    // other one, so all seventeen are live at once and cannot fit.
    let build = |algebra: Algebra| {
        let mut b = Builder::<f32>::new();
        let vector = Decl::vector(DType::F32, 4);
        let inputs: Vec<Var> = (0..16).map(|_| b.input(vector.clone())).collect();
        let mut values: Vec<Var> = inputs.iter().map(|&x| b.unary(Analytic::Sqrt, x)).collect();
        let both = b.mul(inputs[0], inputs[1]);
        values.push(b.unary(Analytic::Sqrt, both));
        let mut sum = values[0];
        for &value in &values[1..] {
            sum = b.add(sum, value);
        }
        let mut product = values[16];
        for &value in values[..16].iter().rev() {
            product = b.mul(product, value);
        }
        b.output(sum, DType::F32);
        b.output(product, DType::F32);
        b.build_with(&fused::CostModel::BALANCED, algebra)
    };
    assert_eq!(build(Algebra::Exact), Err(ProgramError::TooManyRegisters));
    // Reassociating puts both chains in one canonical order, so each value can
    // be added and multiplied in as soon as it is computed.
    let program = build(Algebra::Reassociate).expect("reassociated, it fits");
    assert!(program.registers() <= fused::REGISTERS, "{program}");
}

#[test]
#[should_panic(expected = "needs 4")]
fn a_short_input_is_caught_before_running() {
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::matrix(DType::F32, (2, 2)));
    b.output(x, DType::F32);
    let program = b.build().unwrap();
    let short = Vector::new([1.0f32; 3]);
    program.run::<Host>(&[&short], &mut []);
}

// ---- shapes, permutations and broadcasts ------------------------------------------

#[test]
fn a_var_knows_its_shape() {
    let mut b = Builder::<f32>::new();
    let matrix = b.input(Decl::matrix(DType::F32, (3, 4)));
    let row = b.input(Decl::vector(DType::F32, 4));
    let column = b.input(Decl::matrix(DType::F32, (3, 1)));
    let transposed = b.input(Decl::matrix(DType::F16, (4, 3)));
    let transposed = b.transpose(transposed, 0, 1);
    let two = b.constant(2.0);

    assert!(matches!(matrix, Var::Matrix(_)));
    assert_eq!(matrix.shape(), [3, 4]);
    assert_eq!(matrix.dtype(), DType::F32);
    assert_eq!(row.shape(), [4]);
    assert_eq!(column.shape(), [3, 1]);
    assert_eq!(transposed.shape(), [3, 4]);
    assert_eq!(transposed.dtype(), DType::F16);
    assert!(matches!(two, Var::Scalar(_)));
    assert_eq!(two.shape(), Vec::<usize>::new());

    // NumPy broadcasting: a scalar against anything, a row down a matrix, and
    // a column against a row.
    assert_eq!(b.scale(row, 3.0).shape(), [4]);
    assert_eq!(b.add(matrix, row).shape(), [3, 4]);
    assert_eq!(b.mul(column, row).shape(), [3, 4]);
    assert_eq!(b.unary(Analytic::Exp, transposed).shape(), [3, 4]);
    assert_eq!(b.broadcast_to(row, &[2, 3, 4]).shape(), [2, 3, 4]);
    // Computed values are in the program's own type.
    assert_eq!(b.add(matrix, transposed).dtype(), DType::F32);
}

#[test]
fn a_tensor_var_keeps_its_axes() {
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::tensor(DType::F32, &[2, 3, 4]));
    let bias = b.input(Decl::vector(DType::F32, 4));
    assert!(matches!(x, Var::Tensor(_)));
    assert_eq!(x.shape(), [2, 3, 4]);
    let y = b.add(x, bias);
    assert!(matches!(y, Var::Tensor(_)));
    assert_eq!(y.shape(), [2, 3, 4]);
    let moved = b.permute(y, &[2, 0, 1]);
    assert_eq!(moved.shape(), [4, 2, 3]);
    b.output(moved, DType::F32);
    assert_eq!(b.build().unwrap().space(), [4, 2, 3]);
}

#[test]
#[should_panic(expected = "do not broadcast together")]
fn shapes_that_do_not_broadcast_are_refused_when_combined() {
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::tensor(DType::F32, &[2, 3, 4]));
    let y = b.input(Decl::tensor(DType::F32, &[3, 2, 4]));
    b.add(x, y);
}

#[test]
#[should_panic(expected = "is not a permutation")]
fn a_permutation_must_name_every_axis_once() {
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::tensor(DType::F32, &[2, 3, 4]));
    b.permute(x, &[0, 0, 1]);
}

#[test]
fn the_space_is_what_the_stored_values_broadcast_to() {
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::matrix(DType::F32, (3, 4)));
    let row = b.input(Decl::vector(DType::F32, 4));
    let y = b.add(x, row);
    b.output(y, DType::F32);
    // A value smaller than the space is repeated over it.
    b.output(row, DType::F32);
    let program = b.build().unwrap();
    assert_eq!(program.space(), [3, 4]);

    let x = Matrix::from_flat(3, 4, (0..12).map(|v| v as f32).collect::<Vec<_>>());
    let row = Vector::new([1.0f32, 2.0, 3.0, 4.0]);
    for mode in [Mode::Fused, Mode::Unfused] {
        let mut out = fused::with_mode(mode, || program.run::<Host>(&[&x, &row], &mut []));
        let repeated = out.pop().unwrap().into_matrix::<f32>();
        let sum = out.pop().unwrap().into_matrix::<f32>();
        for r in 0..3 {
            for c in 0..4 {
                assert_eq!(sum[(r, c)], x[(r, c)] + row[c]);
                assert_eq!(repeated[(r, c)], row[c]);
            }
        }
    }
}

#[test]
#[should_panic(expected = "needs 12")]
fn an_input_of_the_wrong_size_is_refused() {
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::matrix(DType::F32, (3, 4)));
    b.output(x, DType::F32);
    let program = b.build().unwrap();
    let m = Matrix::from_flat(4, 4, vec![0.0f32; 16]);
    program.run::<Host>(&[&m], &mut []);
}

#[test]
fn a_row_or_column_view_reads_as_a_vector() {
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::vector(DType::F32, 3));
    let y = b.shift(x, 1.0);
    b.output(y, DType::F32);
    let program = b.build().unwrap();
    let m = Matrix::from_rows([[0.0f32, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]);
    let row = program.run::<Host>(&[&m.row_view(1)], &mut []).remove(0);
    assert_eq!(row.into_vector::<f32>().to_vec(), [4.0, 5.0, 6.0]);
    let column = program.run::<Host>(&[&m.column_view(2)], &mut []).remove(0);
    assert_eq!(column.into_vector::<f32>().to_vec(), [3.0, 6.0, 9.0]);
}

/// `relu(xᵀ⁽³¹⁰²⁾ · w + v)`: a four-axis input read through a permutation that
/// keeps no axis next to its neighbour, a smaller tensor broadcast over the
/// axes it lacks, and a vector made a column by permuting its broadcast.
fn permuted_program() -> Program {
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::tensor(DType::F32, &[2, 3, 4, 5]));
    let w = b.input(Decl::tensor(DType::F32, &[3, 1, 4]));
    let v = b.input(Decl::vector(DType::F32, 5));
    // [5, 3, 2, 4]
    let x = b.permute(x, &[3, 1, 0, 2]);
    let xw = b.mul(x, w);
    // v along the first axis: broadcast to [4, 2, 3, 5], then moved first.
    let v = b.broadcast_to(v, &[4, 2, 3, 5]);
    let v = b.permute(v, &[3, 2, 1, 0]);
    let sum = b.add(xw, v);
    let zero = b.constant(0.0);
    let y = b.compare(Compare::Max, sum, zero);
    b.output(y, DType::F32);
    b.build().unwrap()
}

type Operands4 = (Tensor<f32>, Tensor<f32>, Vector<f32>);

fn permuted_operands(rng: &mut Lcg) -> Operands4 {
    (
        Tensor::from_vec(&[2, 3, 4, 5], rng.vector(120, -1.0, 1.0)),
        Tensor::from_vec(&[3, 1, 4], rng.vector(12, -1.0, 1.0)),
        Vector::new(rng.vector(5, -1.0, 1.0)),
    )
}

/// `permuted_program`'s result at `[i, j, k, l]`, element by element.
fn permuted_expected((x, w, v): &Operands4) -> Vec<f32> {
    let mut out = Vec::new();
    for i in 0..5 {
        for j in 0..3 {
            for k in 0..2 {
                for l in 0..4 {
                    let xw = x.get(&[k, j, l, i]).unwrap() * w.get(&[j, 0, l]).unwrap();
                    out.push((xw + v[i]).max(0.0));
                }
            }
        }
    }
    out
}

#[test]
fn permutations_and_broadcasts_of_any_rank_read_in_place() {
    let program = permuted_program();
    assert_eq!(program.space(), [5, 3, 2, 4]);
    let operands = permuted_operands(&mut Lcg(17));
    let (x, w, v) = &operands;
    let want = permuted_expected(&operands);
    let run = |mode| {
        fused::with_mode(mode, || program.run::<Host>(&[x, w, v], &mut []))
            .remove(0)
            .into_tensor::<f32>()
    };
    let fused = run(Mode::Fused);
    assert_eq!(fused.shape(), [5, 3, 2, 4]);
    assert_bits_eq(&fused.to_vec(), &want, "fused");
    assert_bits_eq(&run(Mode::Unfused).to_vec(), &want, "unfused");
    let one = on_threads(1, || run(Mode::Fused));
    assert_bits_eq(&one.to_vec(), &want, "one thread");
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_permutations_and_broadcasts_of_any_rank_match_the_host() {
    let program = permuted_program();
    let operands = permuted_operands(&mut Lcg(18));
    let want = permuted_expected(&operands);
    let (x, w, v) = (
        operands.0.to_backend::<Metal>(),
        operands.1.to_backend::<Metal>(),
        operands.2.to_backend::<Metal>(),
    );
    for codegen in [false, true] {
        tensorcrate::metal::set_fused_codegen(codegen);
        // Interpreted, then compiled once the program has been seen.
        for round in 0..3 {
            let got = program
                .run::<Metal>(&[&x, &w, &v], &mut [])
                .remove(0)
                .into_vector::<f32>()
                .to_backend::<Host>();
            assert_close(
                got.as_slice(),
                &want,
                &format!("codegen {codegen}, round {round}"),
            );
        }
    }
    tensorcrate::metal::set_fused_codegen(true);
}

#[test]
fn a_permuted_view_is_read_in_place() {
    // The same program, fed a view that is itself a permutation: the two
    // compose.
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::tensor(DType::F32, &[4, 2, 3]));
    let x = b.permute(x, &[1, 2, 0]);
    let y = b.shift(x, 0.5);
    b.output(y, DType::F32);
    let program = b.build().unwrap();
    let base = Tensor::<f32>::from_vec(&[2, 3, 4], (0..24).map(|v| v as f32).collect::<Vec<_>>());
    // A view of shape [4, 2, 3]: element [l, i, j] is base[i, j, l].
    let view = base.permute(&[2, 0, 1]);
    let y = program
        .run::<Host>(&[&view], &mut [])
        .remove(0)
        .into_tensor::<f32>();
    assert_eq!(y.shape(), [2, 3, 4]);
    for (i, j, l) in indices(2, 3, 4) {
        assert_eq!(y.get(&[i, j, l]), Some(base.get(&[i, j, l]).unwrap() + 0.5));
    }
}

#[test]
fn a_rule_follows_its_parameters_to_a_new_shape() {
    use tensorcrate::optim::Sgd;
    let mut rule = Sgd::new(0.5f32);
    let mut small = Vector::new([1.0f32, 2.0]);
    rule.update(&mut small, &Vector::new([2.0, 2.0]));
    assert_eq!(small.to_vec(), [0.0, 1.0]);
    let mut large = Vector::new([1.0f32, 2.0, 3.0]);
    rule.update(&mut large, &Vector::new([2.0, 2.0, 2.0]));
    assert_eq!(large.to_vec(), [0.0, 1.0, 2.0]);
}

// ---- work counts ------------------------------------------------------------------

#[cfg(feature = "counters")]
#[test]
fn an_adam_step_is_one_kernel_with_no_allocations() {
    use tensorcrate::counters;

    let mut rng = Lcg(1);
    let n = 4096;
    let gradient = Vector::new(rng.vector(n, -1.0, 1.0));
    let mut parameters = Vector::new(rng.vector(n, -1.0, 1.0));
    let mut rule = Adam::new(0.01);

    // The first step allocates the two moments.
    let ((), first) = counters::measure(|| rule.update(&mut parameters, &gradient));
    assert_eq!((first.kernels, first.allocations), (1, 2));

    // Every later one reads p, g, m, v and writes p, m, v in place: 7n floats.
    let ((), steady) = counters::measure(|| rule.update(&mut parameters, &gradient));
    assert_eq!(steady.kernels, 1);
    assert_eq!(steady.allocations, 0);
    assert_eq!(steady.bytes, 7 * n as u64 * 4);

    // Unfused, the step as written is fourteen kernels moving 33n floats. The
    // rule builds its programs when it is created, so that is when the algebra
    // is chosen.
    let mut exact = fused::with_algebra(Algebra::Exact, || Adam::new(0.01));
    exact.update(&mut parameters, &gradient);
    let ((), unfused) = counters::measure(|| {
        fused::with_mode(Mode::Unfused, || exact.update(&mut parameters, &gradient))
    });
    assert_eq!(unfused.kernels, 14);
    assert_eq!(unfused.bytes, 33 * n as u64 * 4);

    // Reassociated, the bias correction and the rate fold into one constant,
    // which saves a whole pass even before fusion.
    let ((), regrouped) = counters::measure(|| {
        fused::with_mode(Mode::Unfused, || rule.update(&mut parameters, &gradient))
    });
    assert!(regrouped.kernels < 14, "{regrouped:?}");
    assert!(regrouped.bytes < 33 * n as u64 * 4, "{regrouped:?}");
}

// ---- Metal against the host -----------------------------------------------------------

#[cfg(all(feature = "metal", target_os = "macos"))]
fn close(a: f32, e: f32) -> bool {
    if a.is_nan() || e.is_nan() {
        return a.is_nan() && e.is_nan();
    }
    if a.is_infinite() || e.is_infinite() {
        return a == e;
    }
    (a - e).abs() <= 1e-5 * (1.0 + e.abs())
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn assert_close(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(close(a, e), "{what}: element {i} is {a}, expected {e}");
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_programs_agree_with_the_host_within_tolerance() {
    let mut rng = Lcg(99);
    for case in 0..60 {
        let inputs = rng.below(4) + 1;
        let outputs = rng.below(3) + 1;
        // Keep the analytic functions on their well-conditioned domains so the
        // comparison measures fusion, not the GPU's transcendental accuracy.
        let len = LENGTHS[case % LENGTHS.len()];
        let program = random_program(&mut rng, len, inputs, outputs, true);
        let values: Vec<Vector<f32>> = (0..inputs)
            .map(|_| Vector::new(rng.vector(len, 0.5, 1.5)))
            .collect();
        let host = run_on::<Host>(&program, &values);
        let metal = run_on::<Metal>(&program, &values);
        let unfused = fused::with_mode(Mode::Unfused, || run_on::<Metal>(&program, &values));
        for (k, ((m, u), h)) in metal.iter().zip(&unfused).zip(&host).enumerate() {
            for (i, ((&m, &u), &h)) in m.iter().zip(u).zip(h).enumerate() {
                // Fast-math shaders already differ from the host in places —
                // `tanh` of a large argument is NaN on the GPU, for one. Where
                // the unfused kernels do, fusion is held to *them*.
                let oracle = if close(u, h) { h } else { u };
                assert!(
                    close(m, oracle),
                    "case {case}, output {k}, element {i}: fused Metal {m}, unfused Metal {u}, \
                     host {h}\n{program}"
                );
            }
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_adam_tracks_the_host_oracle() {
    let mut rng = Lcg(42);
    let n = 5000;
    let start = rng.vector(n, -1.0, 1.0);
    let gradients: Vec<Vec<f32>> = (0..5).map(|_| rng.vector(n, -2.0, 2.0)).collect();

    let mut host = Vector::new(start.clone());
    let mut metal = Vector::new(start).to_backend::<Metal>();
    let (mut host_rule, mut metal_rule) = (Adam::new(0.01), Adam::new(0.01));
    for g in &gradients {
        host_rule.update(&mut host, &Vector::new(g.clone()));
        metal_rule.update(&mut metal, &Vector::new(g.clone()).to_backend::<Metal>());
    }
    assert_close(&metal.to_vec(), &host.to_vec(), "adam");
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_remaps_in_place_updates_and_compact_types() {
    let mut rng = Lcg(8);
    let (rows, cols) = (33, 70);

    let mut b = Builder::<f32>::new();
    let t = b.input(Decl::matrix(DType::F32, (cols, rows)));
    let t = b.transpose(t, 0, 1);
    let row = b.input(Decl::vector(DType::Bf16, cols));
    let col = b.input(Decl::matrix(DType::F16, (rows, 1)));
    let acc = b.update(Decl::matrix(DType::F32, (rows, cols)));
    let x = b.mul(t, row);
    let y = b.add(x, col);
    let z = b.add(acc, y);
    b.set(0, z);
    b.output(y, DType::F16);
    b.output(y, DType::Bf16);
    let program = b.build().unwrap();

    let t = Matrix::from_flat(cols, rows, rng.vector(rows * cols, -1.0, 1.0));
    let row: Vec<bf16> = rng
        .vector(cols, -1.0, 1.0)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let col: Vec<f16> = rng
        .vector(rows, -1.0, 1.0)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let acc = Matrix::from_flat(rows, cols, rng.vector(rows * cols, -1.0, 1.0));

    // Host.
    let (row_h, col_h) = (Vector::new(row.clone()), Vector::new(col.clone()));
    let mut acc_h = acc.clone();
    let mut host = program
        .run::<Host>(&[&t, &row_h, &col_h], &mut [&mut acc_h])
        .into_iter();
    let host_half = host.next().unwrap().into_vector::<f16>();
    let host_brain = host.next().unwrap().into_vector::<bf16>();

    // Metal.
    let t_m = t.to_backend::<Metal>();
    let (row_m, col_m) = (row_h.to_backend::<Metal>(), col_h.to_backend::<Metal>());
    let mut acc_m = acc.to_backend::<Metal>();
    let mut metal = program
        .run::<Metal>(&[&t_m, &row_m, &col_m], &mut [&mut acc_m])
        .into_iter();
    let metal_half = metal.next().unwrap().into_vector::<f16>();
    let metal_brain = metal.next().unwrap().into_vector::<bf16>();

    assert_close(acc_m.as_slice(), acc_h.as_slice(), "in place");
    let widen16 = |v: &[f16]| v.iter().map(|x| x.to_f32()).collect::<Vec<_>>();
    let widenb = |v: &[bf16]| v.iter().map(|x| x.to_f32()).collect::<Vec<_>>();
    // Narrowing can turn a last-bit difference into a one-step difference in
    // the compact type, so compare at the compact type's own precision.
    for (m, h) in widen16(metal_half.as_slice())
        .iter()
        .zip(widen16(host_half.as_slice()))
    {
        assert!(
            (m - h).abs() <= 1e-3 * (1.0 + h.abs()),
            "f16: {m} against {h}"
        );
    }
    for (m, h) in widenb(metal_brain.as_slice())
        .iter()
        .zip(widenb(host_brain.as_slice()))
    {
        assert!(
            (m - h).abs() <= 8e-3 * (1.0 + h.abs()),
            "bf16: {m} against {h}"
        );
    }
}

// ---- matrix products with an epilogue ---------------------------------------------

/// Three epilogues: a dense layer (`relu(xw + bias)`), a gated one that keeps
/// the product too (`[p, tanh(0.5·p + c)·g]`), and one that reads a whole
/// second matrix (`exp(−p²)·m`), for a product of `m × n`.
fn epilogues((m, n): (usize, usize)) -> Vec<Program> {
    let product = Decl::matrix(DType::F32, (m, n));
    let mut layer = Builder::new();
    let p = layer.input(product.clone());
    let bias = layer.input(Decl::vector(DType::F32, n));
    let shifted = layer.add(p, bias);
    let zero = layer.constant(0.0);
    let relu = layer.compare(Compare::Max, shifted, zero);
    layer.output(relu, DType::F32);

    let mut gated = Builder::new();
    let p = gated.input(product.clone());
    let c = gated.input(Decl::matrix(DType::F32, (m, 1)));
    let g = gated.input(Decl::matrix(DType::F32, (n, m)));
    let g = gated.transpose(g, 0, 1);
    let half = gated.scale(p, 0.5);
    let shifted = gated.add(half, c);
    let squashed = gated.unary(Analytic::Tanh, shifted);
    let out = gated.mul(squashed, g);
    gated.output(p, DType::F32);
    gated.output(out, DType::F32);

    let mut bump = Builder::new();
    let p = bump.input(product.clone());
    let second = bump.input(product);
    let square = bump.mul(p, p);
    let negated = bump.scale(square, -1.0);
    let e = bump.unary(Analytic::Exp, negated);
    let out = bump.mul(e, second);
    bump.output(out, DType::F32);

    vec![
        layer.build().unwrap(),
        gated.build().unwrap(),
        bump.build().unwrap(),
    ]
}

/// Shapes `(m, k, n)` on and off the 16- and 64-wide tile edges.
const PRODUCTS: [(usize, usize, usize); 7] = [
    (1, 1, 1),
    (3, 5, 2),
    (16, 16, 16),
    (17, 33, 15),
    (64, 64, 64),
    (65, 130, 67),
    (128, 7, 200),
];

/// The product's operands, and an input of each declared shape besides it.
fn epilogue_operands(
    rng: &mut Lcg,
    (m, k, n): (usize, usize, usize),
    program: &Program,
) -> (Matrix<f32>, Matrix<f32>, Vec<Vector<f32>>) {
    let a = Matrix::from_flat(m, k, rng.vector(m * k, -1.0, 1.0));
    let b = Matrix::from_flat(k, n, rng.vector(k * n, -1.0, 1.0));
    let inputs = (1..program.given_inputs())
        .map(|slot| {
            let len = program.input_shape(slot).iter().product();
            Vector::new(rng.vector(len, -1.0, 1.0))
        })
        .collect();
    (a, b, inputs)
}

fn run_matmul_on<B: Kernels>(
    program: &Program,
    a: &Matrix<f32>,
    b: &Matrix<f32>,
    inputs: &[Vector<f32>],
) -> Vec<Vec<f32>> {
    let inputs: Vec<Vector<f32, B>> = inputs.iter().map(|v| v.to_backend::<B>()).collect();
    let refs: Vec<&dyn Fusable<B>> = inputs.iter().map(|v| v as &dyn Fusable<B>).collect();
    program
        .run_matmul(&a.to_backend::<B>(), &b.to_backend::<B>(), &refs)
        .into_iter()
        .map(|output| output.into_vector::<f32>().to_vec())
        .collect()
}

#[test]
fn a_matmul_epilogue_is_the_product_then_the_program_bit_for_bit() {
    let mut rng = Lcg(31);
    for shape in PRODUCTS {
        for program in epilogues((shape.0, shape.2)) {
            let (a, b, inputs) = epilogue_operands(&mut rng, shape, &program);
            let fused = run_matmul_on::<Host>(&program, &a, &b, &inputs);
            let unfused = fused::with_mode(Mode::Unfused, || {
                run_matmul_on::<Host>(&program, &a, &b, &inputs)
            });
            // And by hand: the product materialized, then the program over it.
            let product = Vector::new(a.matmul(&b).data().to_vec());
            let mut operands = vec![product];
            operands.extend(inputs.iter().cloned());
            let by_hand = run_on::<Host>(&program, &operands);
            for (k, ((f, u), h)) in fused.iter().zip(&unfused).zip(&by_hand).enumerate() {
                assert_bits_eq(f, u, &format!("{shape:?} output {k} against unfused"));
                assert_bits_eq(f, h, &format!("{shape:?} output {k} against by hand"));
            }
        }
    }
}

#[cfg(feature = "counters")]
#[test]
fn a_matmul_epilogue_is_one_kernel_that_never_writes_the_product() {
    use tensorcrate::counters;
    let (m, k, n) = (32, 48, 64);
    let program = epilogues((m, n)).remove(0);
    let (a, b, inputs) = epilogue_operands(&mut Lcg(5), (m, k, n), &program);
    counters::reset();
    run_matmul_on::<Host>(&program, &a, &b, &inputs);
    let counts = counters::snapshot();
    assert_eq!(counts.kernels, 1);
    assert_eq!(counts.allocations, 1);
    // Both operands and the bias row read, the result written.
    assert_eq!(counts.bytes as usize, (m * k + k * n + n * m + m * n) * 4);
}

#[test]
#[should_panic(expected = "the product is read through")]
fn a_matmul_epilogue_reads_the_product_unremapped() {
    let mut b = Builder::new();
    let p = b.input(Decl::matrix(DType::F32, (2, 2)));
    let p = b.transpose(p, 0, 1);
    b.output(p, DType::F32);
    let program = b.build().unwrap();
    let square = Matrix::from_flat(2, 2, vec![1.0f32; 4]);
    program.run_matmul(&square, &square, &[]);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_matmul_epilogues_agree_with_the_host_on_both_product_kernels() {
    let mut rng = Lcg(77);
    // On TensorOps, both the interpreted epilogue and — once a program has run
    // twice — its compiled kernel.
    for (tensorops, codegen) in [(true, false), (true, true), (false, true)] {
        tensorcrate::metal::set_tensorops(tensorops);
        tensorcrate::metal::set_fused_codegen(codegen);
        for (m, k, n) in PRODUCTS {
            for program in epilogues((m, n)) {
                let (a, b, inputs) = epilogue_operands(&mut rng, (m, k, n), &program);
                let host = run_matmul_on::<Host>(&program, &a, &b, &inputs);
                for _ in 0..2 {
                    run_matmul_on::<Metal>(&program, &a, &b, &inputs);
                }
                let metal = run_matmul_on::<Metal>(&program, &a, &b, &inputs);
                let unfused = fused::with_mode(Mode::Unfused, || {
                    run_matmul_on::<Metal>(&program, &a, &b, &inputs)
                });
                // A sum of k products in a different order: scale the tolerance
                // with k.
                let tolerance = 1e-6 * (k as f32).sqrt() * 4.0;
                for (out, ((m_out, u_out), h_out)) in
                    metal.iter().zip(&unfused).zip(&host).enumerate()
                {
                    for (i, ((&x, &u), &h)) in m_out.iter().zip(u_out).zip(h_out).enumerate() {
                        assert!(
                            (x - u).abs() <= tolerance * (1.0 + u.abs())
                                && (x - h).abs() <= tolerance * (1.0 + h.abs()),
                            "tensorops {tensorops}, codegen {codegen}, {m}×{k}×{n}, output {out}, \
                             element {i}: fused {x}, unfused {u}, host {h}\n{program}"
                        );
                    }
                }
            }
        }
    }
    tensorcrate::metal::set_tensorops(true);
    tensorcrate::metal::set_fused_codegen(true);
}

// ---- uniforms ---------------------------------------------------------------------

/// `exp(x · (u − 1)) · u + c`: one uniform read directly, and folded with
/// constants into another constant.
fn uniform_program(u: f32, len: usize) -> (Program, Program) {
    let build = |uniform: bool| {
        let mut b = Builder::<f32>::new();
        let x = b.input(Decl::vector(DType::F32, len));
        let u = if uniform { b.uniform(u) } else { b.constant(u) };
        let one = b.constant(1.0);
        let less = b.sub(u, one);
        let scaled = b.mul(x, less);
        let grown = b.unary(Analytic::Exp, scaled);
        let weighted = b.mul(grown, u);
        let shifted = b.shift(weighted, 0.25);
        b.output(shifted, DType::F32);
        fused::with_algebra(Algebra::Exact, || b.build().unwrap())
    };
    (build(true), build(false))
}

#[test]
fn a_uniform_set_after_building_matches_a_program_built_with_it() {
    let x = Vector::new(Lcg(3).vector(100, -1.0, 1.0));
    let (mut program, _) = uniform_program(0.5, 100);
    assert_eq!(program.uniforms(), [0.5]);
    for value in [0.5f32, 2.0, -3.25, 1.0, 0.0] {
        program.set_uniform(0, value);
        assert_eq!(program.uniforms(), [value]);
        let (_, constant) = uniform_program(value, 100);
        let got = program.run_vectors(&[&x]).remove(0);
        let want = constant.run_vectors(&[&x]).remove(0);
        assert_bits_eq(got.as_slice(), want.as_slice(), &format!("uniform {value}"));
    }
}

#[test]
#[should_panic(expected = "uniform 1 out of 1")]
fn setting_a_missing_uniform_panics() {
    let (mut program, _) = uniform_program(0.5, 4);
    program.set_uniform(1, 2.0);
}

#[test]
fn adam_coefficients_set_after_creation_take_effect() {
    let mut rng = Lcg(5);
    let gradients: Vec<_> = (0..3)
        .map(|_| Vector::new(rng.vector(64, -1.0, 1.0)))
        .collect();
    let start = Vector::new(rng.vector(64, -1.0, 1.0));

    let mut direct = Adam::new(0.01);
    direct.first_decay = 0.8;
    let mut changed = Adam::new(0.5);
    changed.rate = 0.01;
    changed.first_decay = 0.8;
    let (mut a, mut b) = (start.clone(), start.clone());
    for g in &gradients {
        direct.update(&mut a, g);
        changed.update(&mut b, g);
        assert_bits_eq(
            a.as_slice(),
            b.as_slice(),
            "coefficients changed after creation",
        );
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn a_uniform_set_after_building_reaches_the_gpu() {
    let host = Vector::new(Lcg(9).vector(4096, -1.0, 1.0));
    let x = host.to_backend::<Metal>();
    if !x.is_device_resident() {
        return;
    }
    let (mut program, _) = uniform_program(0.5, 4096);
    // Several runs per value, so the specialized kernel is compiled and reused
    // across values.
    for value in [0.5f32, 2.0, -3.25] {
        program.set_uniform(0, value);
        let want = program.run_vectors(&[&host]).remove(0);
        for _ in 0..3 {
            let got = program.run_vectors(&[&x]).remove(0).to_backend::<Host>();
            for (i, (&a, &e)) in got.as_slice().iter().zip(want.as_slice()).enumerate() {
                assert!(close(a, e), "uniform {value}, element {i}: {a} vs {e}");
            }
        }
    }
}

// ---- sums of a program's output ----------------------------------------------------

/// `exp(x − row) · col`, a program over a broadcast row and column.
fn exp_program((rows, cols): (usize, usize)) -> Program {
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::matrix(DType::F32, (rows, cols)));
    let row = b.input(Decl::vector(DType::F32, cols));
    let col = b.input(Decl::matrix(DType::F32, (rows, 1)));
    let shifted = b.sub(x, row);
    let e = b.unary(Analytic::Exp, shifted);
    let y = b.mul(e, col);
    b.output(y, DType::F32);
    b.build().unwrap()
}

fn sum_operands(
    rng: &mut Lcg,
    (rows, cols): (usize, usize),
) -> (Matrix<f32>, Vector<f32>, Vector<f32>) {
    (
        Matrix::from_flat(rows, cols, rng.vector(rows * cols, -2.0, 2.0)),
        Vector::new(rng.vector(cols, -1.0, 1.0)),
        Vector::new(rng.vector(rows, 0.5, 1.5)),
    )
}

const SUM_SHAPES: [(usize, usize); 6] =
    [(1, 1), (3, 70), (70, 3), (33, 65), (257, 1000), (2000, 31)];

#[test]
fn host_sums_of_a_program_are_its_output_summed_bit_for_bit() {
    use tensorcrate::tensors::Axis;
    let mut rng = Lcg(91);
    for shape in SUM_SHAPES {
        let program = exp_program(shape);
        let (x, row, col) = sum_operands(&mut rng, shape);
        let inputs: [&dyn Fusable<Host>; 3] = [&x, &row, &col];
        let output = program.run(&inputs, &mut []).remove(0).into_matrix::<f32>();
        for axis in [Axis::Rows, Axis::Columns] {
            let want = match axis {
                Axis::Rows => Host::matvec(&output, &Vector::filled(shape.1, 1.0)),
                Axis::Columns => Host::vecmat(&Vector::filled(shape.0, 1.0), &output),
            };
            let fused = program.run_sum(&inputs, axis);
            let unfused = fused::with_mode(Mode::Unfused, || program.run_sum(&inputs, axis));
            assert_bits_eq(
                fused.as_slice(),
                want.as_slice(),
                &format!("{shape:?} {axis:?}, fused"),
            );
            assert_bits_eq(
                unfused.as_slice(),
                want.as_slice(),
                &format!("{shape:?} {axis:?}, unfused"),
            );
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_sums_of_a_program_match_the_host() {
    use tensorcrate::tensors::Axis;
    let mut rng = Lcg(92);
    for shape in SUM_SHAPES {
        let program = exp_program(shape);
        let (x, row, col) = sum_operands(&mut rng, shape);
        let host_inputs: [&dyn Fusable<Host>; 3] = [&x, &row, &col];
        let (gx, grow, gcol) = (
            x.to_backend::<Metal>(),
            row.to_backend::<Metal>(),
            col.to_backend::<Metal>(),
        );
        let inputs: [&dyn Fusable<Metal>; 3] = [&gx, &grow, &gcol];
        for axis in [Axis::Rows, Axis::Columns] {
            let want = program.run_sum(&host_inputs, axis);
            // Interpreted, then compiled once the program has been seen.
            for round in 0..3 {
                let got = program.run_sum(&inputs, axis).to_backend::<Host>();
                let terms = match axis {
                    Axis::Rows => shape.1,
                    Axis::Columns => shape.0,
                } as f32;
                for (i, (&g, &w)) in got.as_slice().iter().zip(want.as_slice()).enumerate() {
                    assert!(
                        (g - w).abs() <= 1e-5 * terms.sqrt() * (1.0 + w.abs()),
                        "{shape:?} {axis:?}, round {round}, sum {i}: {g} on Metal, {w} on the host"
                    );
                }
            }
        }
    }
}

/// Unfused, a broadcast is built as a tensor of its own; every element must be
/// the broadcast value exactly, a negative zero included, for counts with
/// every pattern of bits.
fn broadcasts_copy_exactly_on<B: Kernels>() {
    for (rows, cols) in [
        (1, 1),
        (2, 3),
        (3, 2),
        (5, 7),
        (8, 9),
        (13, 64),
        (65, 1),
        (1, 65),
    ] {
        let mut b = Builder::<f32>::new();
        let row = b.input(Decl::vector(DType::F32, cols));
        let col = b.input(Decl::matrix(DType::F32, (rows, 1)));
        let x = b.input(Decl::matrix(DType::F32, (rows, cols)));
        let shifted = b.add(x, row);
        b.output(shifted, DType::F32);
        b.output(col, DType::F32);
        let program = b
            .build_with(&fused::CostModel::BALANCED, Algebra::Exact)
            .unwrap();
        let row: Vec<f32> = (0..cols)
            .map(|c| if c % 2 == 0 { -0.0 } else { c as f32 })
            .collect();
        let col: Vec<f32> = (0..rows)
            .map(|r| if r % 3 == 0 { -0.0 } else { -(r as f32) })
            .collect();
        let zeros = vec![-0.0f32; rows * cols];
        let (rv, cv) = (
            Vector::new(row.clone()).to_backend::<B>(),
            Vector::new(col.clone()).to_backend::<B>(),
        );
        let xv = Matrix::from_flat(rows, cols, zeros).to_backend::<B>();
        let inputs: [&dyn Fusable<B>; 3] = [&rv, &cv, &xv];
        let mut out = fused::with_mode(Mode::Unfused, || program.run(&inputs, &mut []));
        let columns = out.pop().unwrap().into_matrix::<f32>().to_backend::<Host>();
        let rows_added = out.pop().unwrap().into_matrix::<f32>().to_backend::<Host>();
        for (r, &col_value) in col.iter().enumerate() {
            for (c, &row_value) in row.iter().enumerate() {
                let (got, want) = (rows_added.as_slice()[r * cols + c], -0.0f32 + row_value);
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{rows}×{cols} row broadcast at ({r}, {c})"
                );
                let got = columns.as_slice()[r * cols + c];
                assert_eq!(
                    got.to_bits(),
                    col_value.to_bits(),
                    "{rows}×{cols} column broadcast at ({r}, {c})"
                );
            }
        }
    }
}

#[test]
fn unfused_broadcasts_copy_exactly() {
    broadcasts_copy_exactly_on::<Host>();
    #[cfg(all(feature = "metal", target_os = "macos"))]
    broadcasts_copy_exactly_on::<Metal>();
}

// ---- row statistics -----------------------------------------------------------------

/// A layer norm over an `f32` input and an `f16` one, updating an accumulator
/// in place: `acc += γ·(x − mean)/√(dev/n + ε) + mean(h)`.
fn normalize_program((rows, cols): (usize, usize)) -> Program {
    use tensorcrate::tensors::fused::RowStatistic;
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::matrix(DType::F32, (rows, cols)));
    let gamma = b.input(Decl::vector(DType::F32, cols));
    let h = b.input(Decl::matrix(DType::F16, (rows, cols)));
    let acc = b.update(Decl::matrix(DType::F32, (rows, cols)));
    let mean = b.row_statistic(x, RowStatistic::Mean);
    let deviations = b.row_statistic(x, RowStatistic::Deviations);
    let other = b.row_statistic(h, RowStatistic::Mean);
    let variance = b.scale(deviations, 1.0 / cols as f32);
    let stabilized = b.shift(variance, 1e-5);
    let deviation = b.unary(Analytic::Sqrt, stabilized);
    let centered = b.sub(x, mean);
    let normalized = b.div(centered, deviation);
    let scaled = b.mul(normalized, gamma);
    let shifted = b.add(scaled, other);
    let next = b.add(acc, shifted);
    b.set(0, next);
    b.output(normalized, DType::F32);
    // Exact, so that the arithmetic is as written and can be checked by hand.
    b.build_with(&fused::CostModel::BALANCED, Algebra::Exact)
        .unwrap()
}

const STATISTIC_SHAPES: [(usize, usize); 6] =
    [(1, 1), (3, 5), (9, 31), (17, 64), (40, 1000), (300, 7)];

type Normalized = (Vec<f32>, Vec<f32>);

fn run_normalize<B: Kernels>(
    program: &Program,
    x: &Matrix<f32>,
    gamma: &Vector<f32>,
    h: &Matrix<f16>,
    start: &Matrix<f32>,
) -> Normalized {
    let (x, gamma, h) = (
        x.to_backend::<B>(),
        gamma.to_backend::<B>(),
        h.to_backend::<B>(),
    );
    let mut acc = start.to_backend::<B>();
    let inputs: [&dyn Fusable<B>; 3] = [&x, &gamma, &h];
    let fresh = program.run(&inputs, &mut [&mut acc]).remove(0);
    (
        acc.to_backend::<Host>().as_slice().to_vec(),
        fresh
            .into_matrix::<f32>()
            .to_backend::<Host>()
            .as_slice()
            .to_vec(),
    )
}

fn statistic_operands(
    rng: &mut Lcg,
    (rows, cols): (usize, usize),
) -> (Matrix<f32>, Vector<f32>, Matrix<f16>, Matrix<f32>) {
    let h: Vec<f16> = rng
        .vector(rows * cols, -1.0, 1.0)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    (
        Matrix::from_flat(rows, cols, rng.vector(rows * cols, -3.0, 3.0)),
        Vector::new(rng.vector(cols, 0.5, 1.5)),
        Matrix::from_flat(rows, cols, h),
        Matrix::from_flat(rows, cols, rng.vector(rows * cols, -1.0, 1.0)),
    )
}

#[test]
fn row_statistics_are_the_axis_moments_bit_for_bit_on_the_host() {
    let mut rng = Lcg(5150);
    for shape in STATISTIC_SHAPES {
        let program = normalize_program(shape);
        assert_eq!(program.given_inputs(), 3);
        let (x, gamma, h, start) = statistic_operands(&mut rng, shape);
        let fused = run_normalize::<Host>(&program, &x, &gamma, &h, &start);
        let unfused = fused::with_mode(Mode::Unfused, || {
            run_normalize::<Host>(&program, &x, &gamma, &h, &start)
        });
        assert_bits_eq(&fused.0, &unfused.0, &format!("{shape:?}, updated"));
        assert_bits_eq(&fused.1, &unfused.1, &format!("{shape:?}, output"));

        // And by hand: the moments, read as column broadcasts.
        let (mean, deviations) = Host::matrix_axis_moments(&x, tensorcrate::tensors::Axis::Rows);
        let wide = Matrix::<f32>::from_flat(
            shape.0,
            shape.1,
            h.as_slice().iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
        );
        let (other, _) = Host::matrix_axis_moments(&wide, tensorcrate::tensors::Axis::Rows);
        let n = shape.1 as f32;
        for r in 0..shape.0 {
            for c in 0..shape.1 {
                let i = r * shape.1 + c;
                let deviation = (deviations[r] * (1.0 / n) + 1e-5).sqrt();
                let normalized = (x.as_slice()[i] - mean[r]) / deviation;
                assert_eq!(
                    fused.1[i].to_bits(),
                    normalized.to_bits(),
                    "{shape:?} at {i}"
                );
                let want = start.as_slice()[i] + (normalized * gamma[c] + other[r]);
                assert_eq!(
                    fused.0[i].to_bits(),
                    want.to_bits(),
                    "{shape:?} updated at {i}"
                );
            }
        }
    }
}

#[test]
fn a_trace_computes_the_row_statistics_too() {
    let shape = (4, 6);
    let program = normalize_program(shape);
    let (x, gamma, h, start) = statistic_operands(&mut Lcg(8), shape);
    let inputs: [&dyn Fusable<Host>; 4] = [&x, &gamma, &h, &start];
    let trace = program.trace(&inputs);
    assert_eq!(trace.len(), program.code().len());
}

#[test]
#[should_panic(expected = "a row statistic is of a value `input` returned")]
fn a_row_statistic_is_of_an_input() {
    use tensorcrate::tensors::fused::RowStatistic;
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::vector(DType::F32, 4));
    let y = b.scale(x, 2.0);
    b.row_statistic(y, RowStatistic::Mean);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_row_statistics_match_the_host() {
    let mut rng = Lcg(5151);
    for codegen in [false, true] {
        tensorcrate::metal::set_fused_codegen(codegen);
        for shape in STATISTIC_SHAPES {
            let program = normalize_program(shape);
            let (x, gamma, h, start) = statistic_operands(&mut rng, shape);
            let want = run_normalize::<Host>(&program, &x, &gamma, &h, &start);
            // Interpreted, then compiled once the program has been seen.
            for round in 0..3 {
                let got = run_normalize::<Metal>(&program, &x, &gamma, &h, &start);
                for (what, got, want) in [("updated", &got.0, &want.0), ("output", &got.1, &want.1)]
                {
                    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                        assert!(
                            (g - w).abs() <= 1e-4 * (1.0 + w.abs()),
                            "codegen {codegen}, {shape:?}, round {round}, {what} {i}: {g} on Metal, {w} on the host"
                        );
                    }
                }
            }
        }
    }
    tensorcrate::metal::set_fused_codegen(true);
}

// ---- views ------------------------------------------------------------------------

/// `a + bᵀ·w − c + r·s + h`: a block, a view read transposed, a transposed
/// view, a column broadcast across rows from a matrix's column, a row broadcast
/// from a matrix's row, a row broadcast from a column, and an `f16` block.
fn view_program((rows, cols): (usize, usize)) -> Program {
    let mut b = Builder::<f32>::new();
    let block = Decl::matrix(DType::F32, (rows, cols));
    let a = b.input(block.clone());
    let bt = b.input(Decl::matrix(DType::F32, (cols, rows)));
    let bt = b.transpose(bt, 0, 1);
    let w = b.input(block);
    let c = b.input(Decl::matrix(DType::F32, (rows, 1)));
    let r = b.input(Decl::vector(DType::F32, cols));
    let s = b.input(Decl::vector(DType::F32, cols));
    let h = b.input(Decl::matrix(DType::F16, (rows, cols)));
    let bw = b.mul(bt, w);
    let sum = b.add(a, bw);
    let less = b.sub(sum, c);
    let rs = b.mul(r, s);
    let more = b.add(less, rs);
    let y = b.add(more, h);
    b.output(y, DType::F32);
    b.build_with(&fused::CostModel::BALANCED, Algebra::Exact)
        .unwrap()
}

/// Matrices larger than the views taken of them, so every view starts at an
/// offset and steps over elements it does not read.
struct ViewParents {
    big: Matrix<f32>,
    tall: Matrix<f32>,
    halves: Matrix<f16>,
}

fn view_parents(rng: &mut Lcg, (rows, cols): (usize, usize)) -> ViewParents {
    let (big_rows, big_cols) = (rows + cols + 6, rows + cols + 5);
    let halves: Vec<f16> = rng
        .vector((rows + 2) * (cols + 3), -1.0, 1.0)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    ViewParents {
        big: Matrix::from_flat(
            big_rows,
            big_cols,
            rng.vector(big_rows * big_cols, -2.0, 2.0),
        ),
        tall: Matrix::from_flat(rows + cols, 4, rng.vector((rows + cols) * 4, -1.0, 1.0)),
        halves: Matrix::from_flat(rows + 2, cols + 3, halves),
    }
}

/// Run `view_program` on views of the parents, or (`copied`) on copies of
/// those views.
fn run_views<B: Kernels>(p: &ViewParents, (rows, cols): (usize, usize), copied: bool) -> Vec<f32> {
    let (big, tall, halves) = (
        p.big.to_backend::<B>(),
        p.tall.to_backend::<B>(),
        p.halves.to_backend::<B>(),
    );
    let program = view_program((rows, cols));
    let a = big.view(1..1 + rows, 2..2 + cols);
    // Read transposed: stored cols × rows.
    let bt = big.view(3..3 + cols, 1..1 + rows);
    // A transposed view, read in order.
    let w = big.view(2..2 + cols, 4..4 + rows).t();
    let c = big.view(0..rows, 0..1);
    let r = big.row_view(5).view(.., 3..3 + cols);
    let s = tall.column_view(2).view(0..cols, ..);
    let h = halves.view(2..2 + rows, 1..1 + cols);
    let run = |inputs: &[&dyn Fusable<B>]| {
        program
            .run(inputs, &mut [])
            .remove(0)
            .into_matrix::<f32>()
            .to_backend::<Host>()
            .as_slice()
            .to_vec()
    };
    if copied {
        let (a, bt, w, c, r, s, h) = (
            a.to_matrix(),
            bt.to_matrix(),
            w.to_matrix(),
            c.to_matrix(),
            r.to_matrix(),
            s.to_matrix(),
            h.to_matrix(),
        );
        run(&[&a, &bt, &w, &c, &r, &s, &h])
    } else {
        run(&[&a, &bt, &w, &c, &r, &s, &h])
    }
}

const VIEW_SHAPES: [(usize, usize); 5] = [(1, 1), (3, 5), (17, 33), (64, 7), (700, 600)];

#[test]
fn views_read_in_place_match_their_copies_bit_for_bit() {
    let mut rng = Lcg(2027);
    for shape in VIEW_SHAPES {
        let parents = view_parents(&mut rng, shape);
        let viewed = run_views::<Host>(&parents, shape, false);
        let copied = run_views::<Host>(&parents, shape, true);
        let unfused = fused::with_mode(Mode::Unfused, || run_views::<Host>(&parents, shape, false));
        let one = on_threads(1, || run_views::<Host>(&parents, shape, false));
        assert_bits_eq(&viewed, &copied, &format!("{shape:?}, against copies"));
        assert_bits_eq(&viewed, &unfused, &format!("{shape:?}, against unfused"));
        assert_bits_eq(&viewed, &one, &format!("{shape:?}, against one thread"));

        // And element by element, from the parents.
        let (rows, cols) = shape;
        let at = |m: &Matrix<f32>, r: usize, c: usize| m.as_slice()[r * m.cols() + c];
        for i in (0..rows).step_by(rows.div_ceil(7)) {
            for j in (0..cols).step_by(cols.div_ceil(7)) {
                let (big, tall) = (&parents.big, &parents.tall);
                let want = at(big, 1 + i, 2 + j) + at(big, 3 + j, 1 + i) * at(big, 2 + j, 4 + i)
                    - at(big, i, 0)
                    + at(big, 5, 3 + j) * at(tall, j, 2)
                    + parents.halves.as_slice()[(2 + i) * (cols + 3) + 1 + j].to_f32();
                let got = viewed[i * cols + j];
                assert_eq!(got.to_bits(), want.to_bits(), "{shape:?} at ({i}, {j})");
            }
        }
    }
}

#[test]
#[should_panic(expected = "a view of shape [2, 3], which cannot be read as [3, 2]")]
fn a_view_of_the_wrong_shape_is_refused() {
    let m = Matrix::from_flat(4, 4, vec![0.0f32; 16]);
    let program = program_adding_one((3, 2));
    // 2×3 holds six elements, as a 3×2 space needs, but is not 3×2.
    let _ = program.run(&[&m.view(0..2, 0..3)], &mut []);
}

fn program_adding_one(shape: (usize, usize)) -> Program {
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::matrix(DType::F32, shape));
    let y = b.shift(x, 1.0);
    b.output(y, DType::F32);
    b.build().unwrap()
}

#[test]
#[should_panic(expected = "reaches past an extent of 4")]
fn a_view_past_the_matrix_is_refused() {
    let m = Matrix::from_flat(4, 4, vec![0.0f32; 16]);
    let _ = m.view(1..5, ..);
}

#[test]
fn views_feed_sums_epilogues_and_row_statistics() {
    use tensorcrate::tensors::Axis;
    use tensorcrate::tensors::fused::RowStatistic;
    let mut rng = Lcg(31337);
    let big = Matrix::from_flat(40, 50, rng.vector(2000, -1.0, 1.0));
    let (block, copy) = (big.view(3..23, 5..35), big.view(3..23, 5..35).to_matrix());

    let sum = program_adding_one((20, 30));
    for axis in [Axis::Rows, Axis::Columns] {
        let viewed = sum.run_sum(&[&block], axis);
        let copied = sum.run_sum(&[&copy], axis);
        assert_bits_eq(
            viewed.as_slice(),
            copied.as_slice(),
            &format!("sum {axis:?}"),
        );
    }

    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::matrix(DType::F32, (20, 30)));
    let mean = b.row_statistic(x, RowStatistic::Mean);
    let deviations = b.row_statistic(x, RowStatistic::Deviations);
    let centered = b.sub(x, mean);
    let y = b.mul(centered, deviations);
    b.output(y, DType::F32);
    let norm = b.build().unwrap();
    let viewed = norm.run(&[&block], &mut []).remove(0).into_vector::<f32>();
    let copied = norm.run(&[&copy], &mut []).remove(0).into_vector::<f32>();
    assert_bits_eq(viewed.as_slice(), copied.as_slice(), "row statistics");

    // An epilogue's bias, one row of a matrix.
    let x = Matrix::from_flat(9, 12, rng.vector(108, -1.0, 1.0));
    let w = Matrix::from_flat(12, 30, rng.vector(360, -1.0, 1.0));
    let mut b = Builder::<f32>::new();
    let product = b.input(Decl::matrix(DType::F32, (9, 30)));
    let bias = b.input(Decl::vector(DType::F32, 30));
    let y = b.add(product, bias);
    b.output(y, DType::F32);
    let dense = b.build().unwrap();
    let row = big.row_view(7).view(.., 10..40);
    let viewed = dense
        .run_matmul(&x, &w, &[&row])
        .remove(0)
        .into_vector::<f32>();
    let copied = dense
        .run_matmul(&x, &w, &[&row.to_matrix()])
        .remove(0)
        .into_vector::<f32>();
    assert_bits_eq(viewed.as_slice(), copied.as_slice(), "epilogue bias");
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_views_match_the_host() {
    let mut rng = Lcg(2028);
    for codegen in [false, true] {
        tensorcrate::metal::set_fused_codegen(codegen);
        for shape in VIEW_SHAPES {
            let parents = view_parents(&mut rng, shape);
            let want = run_views::<Host>(&parents, shape, false);
            for round in 0..3 {
                let got = run_views::<Metal>(&parents, shape, false);
                assert_close(
                    &got,
                    &want,
                    &format!("codegen {codegen}, {shape:?}, round {round}"),
                );
            }
            let unfused =
                fused::with_mode(Mode::Unfused, || run_views::<Metal>(&parents, shape, false));
            assert_close(&unfused, &want, &format!("unfused, {shape:?}"));
        }
    }
    tensorcrate::metal::set_fused_codegen(true);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_views_feed_sums_epilogues_and_row_statistics() {
    use tensorcrate::tensors::Axis;
    use tensorcrate::tensors::fused::RowStatistic;
    let mut rng = Lcg(31338);
    let host = Matrix::from_flat(40, 50, rng.vector(2000, -1.0, 1.0));
    let big = host.to_backend::<Metal>();
    let shape = (20, 30);
    let sum = program_adding_one(shape);
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::matrix(DType::F32, shape));
    let mean = b.row_statistic(x, RowStatistic::Mean);
    let centered = b.sub(x, mean);
    b.output(centered, DType::F32);
    let norm = b.build().unwrap();
    for round in 0..3 {
        let block = big.view(3..23, 5..35);
        let host_block = host.view(3..23, 5..35);
        for axis in [Axis::Rows, Axis::Columns] {
            let got = sum.run_sum(&[&block], axis).to_backend::<Host>();
            let want = sum.run_sum(&[&host_block], axis);
            assert_close(
                got.as_slice(),
                want.as_slice(),
                &format!("sum {axis:?}, round {round}"),
            );
        }
        let got = norm
            .run(&[&block], &mut [])
            .remove(0)
            .into_vector::<f32>()
            .to_backend::<Host>();
        let want = norm
            .run(&[&host_block], &mut [])
            .remove(0)
            .into_vector::<f32>();
        assert_close(
            got.as_slice(),
            want.as_slice(),
            &format!("row statistics, round {round}"),
        );
    }
}

// ---- the host's blocked, banded and split paths ------------------------------

/// `run` on one thread and on all of them.
fn on_any_threads<R>(mut run: impl FnMut() -> R) -> [R; 2] {
    tensorcrate::set_host_threads(1);
    let one = run();
    tensorcrate::set_host_threads(0);
    [one, run()]
}

#[test]
fn transposed_and_stepped_operands_read_exactly_at_every_size() {
    let mut rng = Lcg(71);
    for (rows, cols) in [
        (1, 9),
        (8, 8),
        (9, 17),
        (23, 7),
        (40, 129),
        (300, 211),
        (17, 2100),
    ] {
        let mut b = Builder::<f32>::new();
        let x = b.input(Decl::matrix(DType::F32, (cols, rows)));
        let y = b.input(Decl::matrix(DType::F32, (rows, cols)));
        let xt = b.transpose(x, 0, 1);
        let sum = b.add(xt, y);
        b.output(sum, DType::F32);
        let program = b.build().unwrap();

        let x = Matrix::from_flat(cols, rows, rng.vector(rows * cols, -1.0, 1.0));
        let y = Matrix::from_flat(rows, cols, rng.vector(rows * cols, -1.0, 1.0));
        let want: Vec<f32> = (0..rows * cols)
            .map(|i| x[(i % cols, i / cols)] + y[(i / cols, i % cols)])
            .collect();
        for got in on_any_threads(|| program.run::<Host>(&[&x, &y], &mut []).remove(0)) {
            let got = got.into_matrix::<f32>();
            assert_bits_eq(got.data(), &want, &format!("{rows}×{cols}"));
        }
    }
}

#[test]
fn a_transposed_compact_operand_widens_exactly() {
    let (rows, cols) = (37, 150);
    let mut b = Builder::<f32>::new();
    let x = b.input(Decl::matrix(DType::F16, (cols, rows)));
    let xt = b.transpose(x, 0, 1);
    let doubled = b.scale(xt, 2.0);
    b.output(doubled, DType::F32);
    let program = b.build().unwrap();
    let values = Lcg(72).vector(rows * cols, -4.0, 4.0);
    let values: Vec<f16> = values.into_iter().map(f16::from_f32).collect();
    let x = Matrix::from_flat(cols, rows, values);
    let got = program.run::<Host>(&[&x], &mut []).remove(0);
    let got = got.into_matrix::<f32>();
    for row in 0..rows {
        for col in 0..cols {
            assert_eq!(got[(row, col)], 2.0 * x[(col, row)].to_f32());
        }
    }
}

#[test]
fn fused_sums_match_the_summed_output_bit_for_bit() {
    let mut rng = Lcg(73);
    for (rows, cols) in [
        (1, 1),
        (30, 17),
        (31, 17),
        (700, 65),
        (3, 40_000),
        (90_000, 5),
        (900, 611),
    ] {
        let mut b = Builder::<f32>::new();
        let x = b.input(Decl::matrix(DType::F32, (rows, cols)));
        let e = b.unary(Analytic::Exp, x);
        let shifted = b.shift(e, 0.25);
        b.output(shifted, DType::F32);
        let program = b.build().unwrap();
        let x = Matrix::from_flat(rows, cols, rng.vector(rows * cols, -1.0, 1.0));
        for axis in [Axis::Rows, Axis::Columns] {
            let want = fused::with_mode(Mode::Unfused, || program.run_sum::<Host>(&[&x], axis));
            for got in on_any_threads(|| program.run_sum::<Host>(&[&x], axis)) {
                let what = format!("{rows}×{cols} {axis:?}");
                assert_bits_eq(got.data(), want.data(), &what);
            }
        }
    }
}

#[test]
fn a_product_and_its_row_statistics_do_not_depend_on_the_threads() {
    let mut rng = Lcg(74);
    let (rows, inner, cols) = (131, 300, 517);
    let a = Matrix::from_flat(rows, inner, rng.vector(rows * inner, -1.0, 1.0));
    let b = Matrix::from_flat(inner, cols, rng.vector(inner * cols, -1.0, 1.0));
    let [one, all] = on_any_threads(|| a.matmul(&b));
    assert_bits_eq(all.data(), one.data(), "product");
    let mut sum = 0.0;
    for p in 0..inner {
        sum += f64::from(a[(130, p)]) * f64::from(b[(p, 516)]);
    }
    assert!((f64::from(one[(130, 516)]) - sum).abs() < 1e-4);
    let wide = Matrix::from_flat(500, 400, rng.vector(200_000, -1.0, 1.0));
    let [one, all] = on_any_threads(|| wide.moments_axis(Axis::Rows));
    assert_bits_eq(all.means.data(), one.means.data(), "means");
    assert_bits_eq(
        all.sum_squared_deviations.data(),
        one.sum_squared_deviations.data(),
        "deviations",
    );
}
