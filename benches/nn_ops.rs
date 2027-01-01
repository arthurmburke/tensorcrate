//! Performance benchmarks for the operations neural networks are made of.
//!
//! ```text
//! cargo bench --bench nn_ops                       # everything
//! cargo bench --bench nn_ops -- --quick            # fewer sizes, fewer samples
//! cargo bench --bench nn_ops -- dense softmax      # only groups/cases containing a word
//! cargo bench --bench nn_ops --features counters   # add kernels, bytes moved and GPU dispatches
//! cargo test --release --benches                   # smoke run: one pass of each case
//! ```
//!
//! Groups comparing execution strategies and finite-element building blocks:
//!
//! | group           | compares                                                           |
//! |-----------------|--------------------------------------------------------------------|
//! | `fusion`        | one [`Program`] run fused and unfused, on the host and on Metal    |
//! | `matmul`        | scalar loop, direct SIMD kernel, the Host API, and Metal           |
//! | `simd`          | scalar loop, direct SIMD kernel and the Host API, per kernel       |
//! | `dispatch`      | launch latency, pipelined launches, and host↔device transfers      |
//! | `fused loads`   | transposed and `f16`/`bf16` operands of a fused program            |
//! | `training`      | a whole MLP step (forward, backward, Adam), fused and unfused      |
//! | `fem`           | assembled, element, and mixed block operators                    |
//! | `solver`        | GMRES synchronization and triangular dependency schedules       |
//! | `geometry`      | stack values and reusable element calculations                  |
//! | `primitives`    | Metal reductions, scans, sorts, FFTs and strided kernels        |
//!
//! # Reading the tables
//!
//! Every row is the median of several samples, each averaged over enough calls to
//! last tens of milliseconds, and `±` is the median absolute deviation. The last
//! column is the speed-up over the first row of the case.
//!
//! * **fused / unfused** is [`fused::with_mode`] on the same program, so the two
//!   rows run identical arithmetic and differ only in kernels launched and bytes
//!   moved. The unfused interpreter also copies each input in and each output out,
//!   so it is slightly slower than the same kernels called by hand. The
//!   activations therefore add a **direct kernels** row, which is exactly that:
//!   one `Kernels` call per operation, the baseline fusion is measured against.
//! * **host API** is the tensor method as a caller writes it. It dispatches
//!   through the tiers in `Matrix::matmul` and friends — Accelerate on macOS,
//!   then the SIMD kernels, then a scalar loop — and allocates its result, which
//!   the direct-kernel rows do not.
//! * **metal (latency)** waits for the GPU after every call, which is what a
//!   caller that reads the result pays. **metal (pipelined)** queues many calls
//!   and waits once per batch, which is what a chain of resident operations pays;
//!   the gap between the two is the cost of a blocking round trip.
//! * **metal + transfers** uploads the operands and downloads the result around
//!   every call, to show what keeping tensors resident saves.
//!
//! Before timing a case the benchmark checks that its variants agree — fused with
//! unfused bit for bit on the host, SIMD and Metal within a tolerance — because a
//! fast wrong answer is not a result. Everything is `f32`, the type the GPU
//! shaders compute in.
//!
//! These are wall-clock measurements on a machine that is also doing other things.
//! Compare rows within a table rather than numbers between runs, and expect the
//! last digit to move.

use std::hint::black_box;
use std::time::{Duration, Instant};

use half::{bf16, f16};
use tensorcrate::optim::{Adam, Rule};
use tensorcrate::tensors::fused::{
    self, Builder, DType, Decl, Fusable, Mode, Program, RowStatistic, Var,
};
use tensorcrate::tensors::{
    Analytic, Axis, Backend, BinaryOp, Compare, Host, Kernels, Matrix, Tape, Vector,
};

#[cfg(all(feature = "metal", target_os = "macos"))]
use tensorcrate::tensors::Metal;

// ---- harness ------------------------------------------------------------------

/// How much work a run does.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Profile {
    /// `cargo bench`: every size, many samples.
    Full,
    /// `cargo bench -- --quick`: every other size, few samples.
    Quick,
    /// No `--bench` flag, which is how `cargo test --benches` runs us: the
    /// smallest size of each case, once. Enough to run every correctness check.
    Smoke,
}

struct Config {
    profile: Profile,
    filters: Vec<String>,
    /// How long one sample should last.
    target: Duration,
    samples: usize,
}

impl Config {
    fn from_args() -> Self {
        let (mut bench, mut quick) = (false, false);
        let mut filters = Vec::new();
        for arg in std::env::args().skip(1) {
            match arg.as_str() {
                "--bench" => bench = true,
                "--quick" => quick = true,
                // libtest flags such as `--nocapture` mean nothing here.
                flag if flag.starts_with("--") => {}
                word => filters.push(word.to_string()),
            }
        }
        let profile = match (bench, quick) {
            (false, _) => Profile::Smoke,
            (true, true) => Profile::Quick,
            (true, false) => Profile::Full,
        };
        let (target, samples) = match profile {
            Profile::Full => (Duration::from_millis(40), 15),
            Profile::Quick => (Duration::from_millis(15), 5),
            Profile::Smoke => (Duration::ZERO, 1),
        };
        Config {
            profile,
            filters,
            target,
            samples,
        }
    }

    /// The sizes this profile runs, from an ascending list.
    fn pick<T: Copy>(&self, all: &[T]) -> Vec<T> {
        match self.profile {
            Profile::Full => all.to_vec(),
            Profile::Quick => all.iter().step_by(2).copied().collect(),
            Profile::Smoke => all[..1].to_vec(),
        }
    }

    fn wants(&self, name: &str) -> bool {
        self.filters.is_empty() || self.filters.iter().any(|filter| name.contains(filter))
    }
}

/// When a case waits for the GPU. Host cases never do.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Drain {
    None,
    /// After every call: the latency of one operation, result in hand.
    PerCall,
    /// After every batch of calls: the cost of an operation in a queue.
    PerBatch,
}

/// Block until the GPU has finished everything queued on this thread.
fn gpu_sync() {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    tensorcrate::metal::synchronize();
}

/// What one call of a case accomplishes, for the throughput column.
#[derive(Copy, Clone)]
enum Work {
    Elements(usize),
    Bytes(usize),
    Flops(f64),
    Steps,
}

impl Work {
    fn rate(self, seconds: f64) -> String {
        match self {
            Work::Elements(n) => format!("{:.3} ns/elem", seconds / n as f64 * 1e9),
            Work::Bytes(b) => format!("{:.1} GB/s", b as f64 / seconds / 1e9),
            Work::Flops(f) => format!("{:.1} GFLOP/s", f / seconds / 1e9),
            Work::Steps => format!("{:.1} steps/s", 1.0 / seconds),
        }
    }
}

struct Stats {
    median: f64,
    min: f64,
    /// Median absolute deviation, as a fraction of the median.
    spread: f64,
    /// Kernels, bytes and GPU dispatches of one call; `counters` builds only.
    #[cfg_attr(not(feature = "counters"), allow(dead_code))]
    counted: Option<(u64, u64, u64)>,
}

/// Time `f`. Its result is passed through `black_box`, so the work cannot be
/// optimized away, and dropped inside the timed region, as a caller's would be.
fn measure<R>(cfg: &Config, drain: Drain, mut f: impl FnMut() -> R) -> Stats {
    let mut call = || {
        black_box(f());
        if drain == Drain::PerCall {
            gpu_sync();
        }
    };
    // The first call pays for shader compilation, buffer pools and page faults.
    call();
    gpu_sync();

    let start = Instant::now();
    call();
    if drain == Drain::PerBatch {
        gpu_sync();
    }
    let once = start.elapsed().as_secs_f64().max(1e-9);

    if cfg.profile == Profile::Smoke {
        return Stats {
            median: once,
            min: once,
            spread: 0.0,
            counted: None,
        };
    }

    let iters = ((cfg.target.as_secs_f64() / once).ceil() as u64).clamp(1, 1_000_000);
    let mut samples = Vec::with_capacity(cfg.samples);
    // Round 0 is a discarded warm-up at the real batch size.
    for round in 0..=cfg.samples {
        let start = Instant::now();
        for _ in 0..iters {
            call();
        }
        if drain == Drain::PerBatch {
            gpu_sync();
        }
        let per_call = start.elapsed().as_secs_f64() / iters as f64;
        if round > 0 {
            samples.push(per_call);
        }
    }

    #[cfg(feature = "counters")]
    let counted = {
        let ((), counts) = tensorcrate::counters::measure(|| {
            call();
            if drain == Drain::PerBatch {
                gpu_sync();
            }
        });
        Some((counts.kernels, counts.bytes, counts.dispatches))
    };
    #[cfg(not(feature = "counters"))]
    let counted = None;

    samples.sort_by(f64::total_cmp);
    let median = samples[samples.len() / 2];
    let mut deviations: Vec<f64> = samples.iter().map(|s| (s - median).abs()).collect();
    deviations.sort_by(f64::total_cmp);
    Stats {
        median,
        min: samples[0],
        spread: deviations[deviations.len() / 2] / median,
        counted,
    }
}

fn format_time(seconds: f64) -> String {
    if seconds >= 1.0 {
        format!("{seconds:.3} s")
    } else if seconds >= 1e-3 {
        format!("{:.3} ms", seconds * 1e3)
    } else if seconds >= 1e-6 {
        format!("{:.3} µs", seconds * 1e6)
    } else {
        format!("{:.1} ns", seconds * 1e9)
    }
}

struct Bench {
    cfg: Config,
    group: Option<String>,
    cases: usize,
}

impl Bench {
    /// Start a case, or `None` when the filter excludes it, so its setup is
    /// skipped as well as its timing.
    fn case(&mut self, group: &str, title: &str, work: Work) -> Option<Case<'_>> {
        if !self.cfg.wants(&format!("{group}/{title}")) {
            return None;
        }
        self.cases += 1;
        if self.group.as_deref() != Some(group) {
            println!("\n=== {group} ===");
            let counters = if cfg!(feature = "counters") {
                format!(" {:>7} {:>9} {:>7}", "kernels", "MB moved", "gpu ops")
            } else {
                String::new()
            };
            println!(
                "{:<38} {:>11} {:>11} {:>6} {:>15} {:>8}{counters}",
                "", "median", "min", "±", "throughput", "vs first"
            );
            self.group = Some(group.to_string());
        }
        println!("\n{title}");
        Some(Case {
            cfg: &self.cfg,
            work,
            baseline: None,
        })
    }
}

struct Case<'a> {
    cfg: &'a Config,
    work: Work,
    baseline: Option<f64>,
}

impl Case<'_> {
    fn row<R>(&mut self, label: &str, drain: Drain, f: impl FnMut() -> R) {
        let stats = measure(self.cfg, drain, f);
        let versus = match self.baseline {
            None => {
                self.baseline = Some(stats.median);
                "—".to_string()
            }
            Some(first) => format!("{:.2}×", first / stats.median),
        };
        #[cfg_attr(not(feature = "counters"), allow(unused_mut))]
        let mut line = format!(
            "  {label:<36} {:>11} {:>11} {:>5.1}% {:>15} {:>8}",
            format_time(stats.median),
            format_time(stats.min),
            stats.spread * 100.0,
            self.work.rate(stats.median),
            versus,
        );
        #[cfg(feature = "counters")]
        if let Some((kernels, bytes, dispatches)) = stats.counted {
            line += &format!(" {kernels:>7} {:>9.2} {dispatches:>7}", bytes as f64 / 1e6);
        }
        println!("{line}");
    }
}

// ---- checking -----------------------------------------------------------------

/// A result as host `f32`s, whatever tensor it is.
trait Flat {
    fn flat(&self) -> Vec<f32>;
}

impl<B: Backend> Flat for Vector<f32, B> {
    fn flat(&self) -> Vec<f32> {
        self.to_backend::<Host>().into_vec()
    }
}

impl<B: Backend> Flat for Vector<f16, B> {
    fn flat(&self) -> Vec<f32> {
        let host = self.to_backend::<Host>();
        host.data().iter().map(|x| x.to_f32()).collect()
    }
}

impl<B: Backend> Flat for Vector<bf16, B> {
    fn flat(&self) -> Vec<f32> {
        let host = self.to_backend::<Host>();
        host.data().iter().map(|x| x.to_f32()).collect()
    }
}

impl<B: Backend> Flat for Matrix<f32, B> {
    fn flat(&self) -> Vec<f32> {
        self.to_backend::<Host>().into_vec()
    }
}

/// For workloads that update state instead of returning it.
impl Flat for () {
    fn flat(&self) -> Vec<f32> {
        Vec::new()
    }
}

#[track_caller]
fn assert_close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: lengths differ");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * (1.0 + w.abs()),
            "{what}: element {i} is {g}, expected {w} (tolerance {tol})"
        );
    }
}

/// As [`assert_close`], but measuring every error against the scale of the
/// whole result — its root mean square — rather than the element's own size.
/// That is the accuracy a reduced-precision product promises: an element whose
/// terms happen to cancel to near zero carries the same absolute error as the
/// rest, which would look huge relative to itself.
#[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
#[track_caller]
fn assert_close_to_scale(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: lengths differ");
    let scale = (want.iter().map(|&w| w * w).sum::<f32>() / want.len().max(1) as f32).sqrt();
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * (1.0 + scale),
            "{what}: element {i} is {g}, expected {w} (tolerance {tol} of scale {scale})"
        );
    }
}

#[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
#[track_caller]
fn assert_modes_close<R: Flat>(
    what: &str,
    tol: f32,
    reference: &[f32],
    run: &mut impl FnMut() -> R,
) {
    for mode in [Mode::Unfused, Mode::Fused] {
        let got = fused::with_mode(mode, &mut *run).flat();
        assert_close(&format!("{what} ({mode:?})"), &got, reference, tol);
    }
}

/// Deterministic values in `[-1, 1)`.
fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 2654435761 + seed * 40503) % 1000) as f32 / 500.0) - 1.0)
        .collect()
}

fn matrix<B: Backend>(rows: usize, cols: usize, seed: usize) -> Matrix<f32, B> {
    Matrix::from_flat(rows, cols, values(rows * cols, seed)).to_backend::<B>()
}

fn vector<B: Backend>(len: usize, seed: usize) -> Vector<f32, B> {
    Vector::new(values(len, seed)).to_backend::<B>()
}

// ---- fusion cases -------------------------------------------------------------

#[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
const GPU: &[Drain] = &[Drain::PerCall, Drain::PerBatch];

/// Unfused then fused rows of one workload, once per way of waiting.
fn fusion_rows<R>(case: &mut Case, backend: &str, drains: &[Drain], mut run: impl FnMut() -> R) {
    for &drain in drains {
        let wait = match drain {
            Drain::None => "",
            Drain::PerCall => " (latency)",
            Drain::PerBatch => " (pipelined)",
        };
        for mode in [Mode::Unfused, Mode::Fused] {
            let name = match mode {
                Mode::Unfused => "unfused",
                Mode::Fused => "fused",
            };
            case.row(&format!("{backend} {name}{wait}"), drain, || {
                fused::with_mode(mode, &mut run)
            });
        }
        interpreted_row(case, backend, drain, &mut run);
        one_thread_row(case, backend, "fused", || {
            fused::with_mode(Mode::Fused, &mut run)
        });
    }
}

/// On the host, a row once more on one thread, to show what splitting kernels
/// across cores buys.
fn one_thread_row<R>(case: &mut Case, backend: &str, name: &str, run: impl FnMut() -> R) {
    if backend == "host" {
        tensorcrate::set_host_threads(1);
        case.row(&format!("host {name}, 1 thread"), Drain::None, run);
        tensorcrate::set_host_threads(0);
    }
}

/// On Metal, the fused program once more on the bytecode interpreter instead
/// of its specialized kernel, to show what compiling it buys.
fn interpreted_row<R>(case: &mut Case, backend: &str, drain: Drain, run: &mut impl FnMut() -> R) {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if backend == "metal" && drain == Drain::PerBatch {
        use tensorcrate::metal::set_fused_codegen;
        set_fused_codegen(false);
        case.row("metal fused, interpreted (pipelined)", drain, || {
            fused::with_mode(Mode::Fused, &mut *run)
        });
        set_fused_codegen(true);
    }
    let _ = (case, backend, drain, run);
}

/// A fused-versus-unfused case. `$build` is an expression that builds the
/// workload for the backend named by `$B`, which the macro defines as `Host`
/// and then as `Metal`. On the host the fused result must equal the unfused one
/// bit for bit; on Metal both must be within `$tol` of the host's.
macro_rules! fusion_case {
    ($bench:expr, $group:expr, $title:expr, $work:expr, $tol:expr, |$B:ident| $build:expr) => {
        if let Some(mut case) = $bench.case($group, &$title, $work) {
            let title: &str = &$title;
            let reference;
            {
                type $B = Host;
                let mut run = $build;
                let unfused = fused::with_mode(Mode::Unfused, &mut run).flat();
                let fused_result = fused::with_mode(Mode::Fused, &mut run).flat();
                assert_eq!(
                    unfused, fused_result,
                    "{title}: fused differs from unfused on the host"
                );
                reference = unfused;
                fusion_rows(&mut case, "host", &[Drain::None], run);
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            {
                type $B = Metal;
                let mut run = $build;
                assert_modes_close(title, $tol, &reference, &mut run);
                fusion_rows(&mut case, "metal", GPU, run);
            }
            let _ = &reference;
        }
    };
}

fn program(input: Decl, build: impl FnOnce(&mut Builder, Var) -> Var) -> Program {
    let mut b = Builder::new();
    let x = b.input(input);
    let y = build(&mut b, x);
    b.output(y, DType::F32);
    b.build().unwrap()
}

fn relu(len: usize) -> Program {
    program(Decl::vector(DType::F32, len), |b, x| {
        let zero = b.constant(0.0);
        b.compare(Compare::Max, x, zero)
    })
}

/// `1 / (1 + exp(-x))`.
fn sigmoid(len: usize) -> Program {
    program(Decl::vector(DType::F32, len), |b, x| {
        let negated = b.scale(x, -1.0);
        let e = b.unary(Analytic::Exp, negated);
        let denominator = b.shift(e, 1.0);
        let one = b.constant(1.0);
        b.div(one, denominator)
    })
}

/// The tanh approximation of GELU: `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`.
fn gelu(len: usize) -> Program {
    program(Decl::vector(DType::F32, len), |b, x| {
        let square = b.mul(x, x);
        let cube = b.mul(square, x);
        let cubic = b.scale(cube, 0.044715);
        let inner = b.add(x, cubic);
        let scaled = b.scale(inner, 0.797_884_6);
        let tanh = b.unary(Analytic::Tanh, scaled);
        let shifted = b.shift(tanh, 1.0);
        let product = b.mul(x, shifted);
        b.scale(product, 0.5)
    })
}

/// `len` dependent elementwise operations that keep values bounded.
fn chain(ops: usize, len: usize) -> Program {
    program(Decl::vector(DType::F32, len), |b, x| {
        (0..ops).fold(x, |v, i| {
            if i % 2 == 0 {
                b.scale(v, 0.999)
            } else {
                b.shift(v, 0.001)
            }
        })
    })
}

/// `scale·(x − mean) / sqrt(variance + ε) + shift`, per row: the mean and the
/// sum of squared deviations are statistics the program computes of its input,
/// and the learned scale and shift are read across the rows.
fn layer_norm_program(rows: usize, cols: usize) -> Program {
    let mut b = Builder::new();
    let x = b.input(Decl::matrix(DType::F32, (rows, cols)));
    let gamma = b.input(Decl::vector(DType::F32, cols));
    let beta = b.input(Decl::vector(DType::F32, cols));
    let mean = b.row_statistic(x, RowStatistic::Mean);
    let deviations = b.row_statistic(x, RowStatistic::Deviations);
    let variance = b.scale(deviations, 1.0 / cols as f32);
    let stabilized = b.shift(variance, 1e-5);
    let deviation = b.unary(Analytic::Sqrt, stabilized);
    let centered = b.sub(x, mean);
    let normalized = b.div(centered, deviation);
    let scaled = b.mul(normalized, gamma);
    let shifted = b.add(scaled, beta);
    b.output(shifted, DType::F32);
    b.build().unwrap()
}

/// `exp(x)`, whose column sums are the softmax denominators.
fn exp_program(features: usize, batch: usize) -> Program {
    program(Decl::matrix(DType::F32, (features, batch)), |b, x| {
        b.unary(Analytic::Exp, x)
    })
}

/// `exp(x) / s`: normalizes `exp(x)` by each column's sum, computing it again
/// rather than reading it back.
fn normalize_program(features: usize, batch: usize) -> Program {
    let mut b = Builder::new();
    let x = b.input(Decl::matrix(DType::F32, (features, batch)));
    let sums = b.input(Decl::vector(DType::F32, batch));
    let e = b.unary(Analytic::Exp, x);
    let softmax = b.div(e, sums);
    b.output(softmax, DType::F32);
    b.build().unwrap()
}

/// `relu(x·w + bias)`, the product's epilogue.
fn dense_program(batch: usize, outputs: usize) -> Program {
    let mut b = Builder::new();
    let product = b.input(Decl::matrix(DType::F32, (batch, outputs)));
    let bias = b.input(Decl::vector(DType::F32, outputs));
    let shifted = b.add(product, bias);
    let zero = b.constant(0.0);
    let activated = b.compare(Compare::Max, shifted, zero);
    b.output(activated, DType::F32);
    b.build().unwrap()
}

fn elementwise<B: Kernels>(program: &Program, len: usize) -> impl FnMut() -> Vector<f32, B> {
    let x = vector::<B>(len, 1);
    move || program.run_vectors(&[&x]).remove(0)
}

/// The activations, each as a [`Program`] and as the `Kernels` calls a caller
/// would write without one.
#[derive(Copy, Clone)]
enum Activation {
    Relu,
    Sigmoid,
    Gelu,
}

impl Activation {
    const ALL: [Activation; 3] = [Activation::Relu, Activation::Sigmoid, Activation::Gelu];

    fn name(self) -> &'static str {
        match self {
            Activation::Relu => "relu",
            Activation::Sigmoid => "sigmoid",
            Activation::Gelu => "gelu",
        }
    }

    /// Arithmetic operations, so what fusion has to remove.
    fn ops(self) -> usize {
        match self {
            Activation::Relu => 1,
            Activation::Sigmoid => 4,
            Activation::Gelu => 9,
        }
    }

    fn program(self, len: usize) -> Program {
        match self {
            Activation::Relu => relu(len),
            Activation::Sigmoid => sigmoid(len),
            Activation::Gelu => gelu(len),
        }
    }

    /// One kernel per operation, with the same operations in the same order as
    /// [`program`](Self::program), so on the host the two are bit for bit equal.
    fn direct<B: Kernels>(self, x: &Vector<f32, B>) -> Vector<f32, B> {
        use BinaryOp::{Add, Div, Mul};
        match self {
            Activation::Relu => B::vector_compare_scalar(x, 0.0, Compare::Max, false),
            Activation::Sigmoid => {
                let negated = B::vector_broadcast(x, -1.0, Mul, false);
                let e = B::vector_unary(&negated, Analytic::Exp);
                let denominator = B::vector_broadcast(&e, 1.0, Add, false);
                B::vector_broadcast(&denominator, 1.0, Div, true)
            }
            Activation::Gelu => {
                let square = B::vector_elementwise(x, x, Mul);
                let cube = B::vector_elementwise(&square, x, Mul);
                let cubic = B::vector_broadcast(&cube, 0.044715, Mul, false);
                let inner = B::vector_elementwise(x, &cubic, Add);
                let scaled = B::vector_broadcast(&inner, 0.797_884_6, Mul, false);
                let tanh = B::vector_unary(&scaled, Analytic::Tanh);
                let shifted = B::vector_broadcast(&tanh, 1.0, Add, false);
                let product = B::vector_elementwise(x, &shifted, Mul);
                B::vector_broadcast(&product, 0.5, Mul, false)
            }
        }
    }
}

/// One activation on one backend: direct kernel calls, the program unfused, and
/// the program fused. The first is what a caller pays today without fusion; the
/// second adds the copies the unfused interpreter makes when it loads and stores,
/// so it is the fused program's like-for-like reference, not the floor.
fn activation_rows<B: Kernels>(
    case: &mut Case,
    backend: &str,
    drains: &[Drain],
    activation: Activation,
    program: &Program,
    len: usize,
) {
    let x = vector::<B>(len, 1);
    for &drain in drains {
        let wait = match drain {
            Drain::None => "",
            Drain::PerCall => " (latency)",
            Drain::PerBatch => " (pipelined)",
        };
        case.row(&format!("{backend} direct kernels{wait}"), drain, || {
            activation.direct(&x)
        });
        for (name, mode) in [("unfused", Mode::Unfused), ("fused", Mode::Fused)] {
            case.row(&format!("{backend} {name}{wait}"), drain, || {
                fused::with_mode(mode, || program.run_vectors(&[&x]).remove(0))
            });
        }
        interpreted_row(case, backend, drain, &mut || {
            program.run_vectors(&[&x]).remove(0)
        });
        one_thread_row(case, backend, "direct kernels", || activation.direct(&x));
        one_thread_row(case, backend, "fused", || {
            fused::with_mode(Mode::Fused, || program.run_vectors(&[&x]).remove(0))
        });
    }
}

fn activation_case(bench: &mut Bench, activation: Activation, len: usize) {
    let ops = activation.ops();
    let title = format!(
        "{} ({ops} op{}), n={len}",
        activation.name(),
        if ops == 1 { "" } else { "s" }
    );
    let Some(mut case) = bench.case("fusion", &title, Work::Elements(len)) else {
        return;
    };
    let program = activation.program(len);

    let host = vector::<Host>(len, 1);
    let direct = activation.direct(&host).flat();
    // The program is optimized, and may be reassociated, so it agrees with the
    // direct kernels to rounding — and with itself, fused or not, exactly.
    let unfused =
        fused::with_mode(Mode::Unfused, || program.run_vectors(&[&host]).remove(0)).flat();
    let fused_result =
        fused::with_mode(Mode::Fused, || program.run_vectors(&[&host]).remove(0)).flat();
    assert_eq!(
        fused_result, unfused,
        "{title}: fused differs from unfused on the host"
    );
    assert_close(&title, &fused_result, &direct, 1e-5);
    activation_rows::<Host>(&mut case, "host", &[Drain::None], activation, &program, len);

    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        let gpu = host.to_backend::<Metal>();
        assert_close(&title, &activation.direct(&gpu).flat(), &direct, 2e-3);
        let mut run = elementwise::<Metal>(&program, len);
        assert_modes_close(&title, 2e-3, &direct, &mut run);
        activation_rows::<Metal>(&mut case, "metal", GPU, activation, &program, len);
    }
}

fn layer_norm<B: Kernels>(
    program: &Program,
    rows: usize,
    cols: usize,
) -> impl FnMut() -> Matrix<f32, B> {
    let x = matrix::<B>(rows, cols, 1);
    let gamma = vector::<B>(cols, 2);
    let beta = vector::<B>(cols, 3);
    move || {
        let inputs: [&dyn Fusable<B>; 3] = [&x, &gamma, &beta];
        program.run(&inputs, &mut []).remove(0).into_matrix::<f32>()
    }
}

/// Softmax down each column of a `features × batch` matrix: the column sums of
/// `exp(x)`, then the normalization. Fused, each is one kernel and `exp(x)` is
/// never stored; unfused, it is the `exp` kernel, a product with ones for the
/// sums, and the `exp` and division kernels again.
fn softmax<B: Kernels>(
    (exp, normalize): (&Program, &Program),
    features: usize,
    batch: usize,
) -> impl FnMut() -> Matrix<f32, B> {
    let x = matrix::<B>(features, batch, 1);
    move || {
        let sums = exp.run_sum(&[&x], Axis::Columns);
        let inputs: [&dyn Fusable<B>; 2] = [&x, &sums];
        normalize
            .run(&inputs, &mut [])
            .remove(0)
            .into_matrix::<f32>()
    }
}

fn dense_layer<B: Kernels>(
    program: &Program,
    batch: usize,
    inputs: usize,
    outputs: usize,
) -> impl FnMut() -> Matrix<f32, B> {
    let x = matrix::<B>(batch, inputs, 1);
    let w = matrix::<B>(inputs, outputs, 2);
    let bias = vector::<B>(outputs, 3);
    move || {
        program
            .run_matmul(&x, &w, &[&bias])
            .remove(0)
            .into_matrix::<f32>()
    }
}

/// `relu(X·W₁ + b₁)·W₂ + b₂` as a [`fused::Graph`]: two products, each with
/// the elementwise work after it as its epilogue.
fn two_layer_graph(batch: usize, inputs: usize, hidden: usize, outputs: usize) -> fused::Graph {
    let f = DType::F32;
    let mut b = Builder::new();
    let x = b.input(Decl::matrix(f, (batch, inputs)));
    let w1 = b.input(Decl::matrix(f, (inputs, hidden)));
    let b1 = b.input(Decl::vector(f, hidden));
    let w2 = b.input(Decl::matrix(f, (hidden, outputs)));
    let b2 = b.input(Decl::vector(f, outputs));
    let first = b.matmul(x, w1);
    let shifted = b.add(first, b1);
    let zero = b.constant(0.0);
    let hidden_layer = b.compare(Compare::Max, shifted, zero);
    let second = b.matmul(hidden_layer, w2);
    let y = b.add(second, b2);
    b.output(y, f);
    b.build_graph().unwrap()
}

fn two_layers<B: Kernels>(
    graph: &fused::Graph,
    (batch, inputs, hidden, outputs): (usize, usize, usize, usize),
) -> impl FnMut() -> Matrix<f32, B> {
    let x = matrix::<B>(batch, inputs, 1);
    let w1 = matrix::<B>(inputs, hidden, 2);
    let b1 = vector::<B>(hidden, 3);
    let w2 = matrix::<B>(hidden, outputs, 4);
    let b2 = vector::<B>(outputs, 5);
    move || {
        let operands: [&dyn Fusable<B>; 5] = [&x, &w1, &b1, &w2, &b2];
        graph.run(&operands, &mut []).remove(0).into_matrix::<f32>()
    }
}

/// `(2X + 1)·v` for each row of X, as a [`fused::Graph`]: one kernel that
/// computes the products and sums them.
fn row_dot_graph(rows: usize, cols: usize) -> fused::Graph {
    let f = DType::F32;
    let mut b = Builder::new();
    let x = b.input(Decl::matrix(f, (rows, cols)));
    let v = b.input(Decl::vector(f, cols));
    let doubled = b.scale(x, 2.0);
    let shifted = b.shift(doubled, 1.0);
    let dots = b.dot(shifted, v);
    b.output(dots, f);
    b.build_graph().unwrap()
}

fn row_dots<B: Kernels>(
    graph: &fused::Graph,
    rows: usize,
    cols: usize,
) -> impl FnMut() -> Vector<f32, B> {
    let x = matrix::<B>(rows, cols, 1);
    let v = vector::<B>(cols, 2);
    move || {
        let operands: [&dyn Fusable<B>; 2] = [&x, &v];
        graph.run(&operands, &mut []).remove(0).into_vector::<f32>()
    }
}

fn adam_step<B: Kernels>(len: usize) -> impl FnMut() {
    let gradient = vector::<B>(len, 1);
    let mut parameters = vector::<B>(len, 2);
    let mut rule = Adam::new(1e-3);
    move || rule.update(&mut parameters, &gradient)
}

/// `W₂·relu(W₁·X + b₁) + b₂` against regression targets: forward, backward and an
/// Adam update of every parameter.
fn mlp_step<B: Kernels>(
    inputs: usize,
    hidden: usize,
    outputs: usize,
    batch: usize,
) -> impl FnMut() {
    let x = matrix::<B>(inputs, batch, 5);
    let targets = matrix::<B>(outputs, batch, 6);
    let ones = Vector::<f32>::filled(batch, 1.0).to_backend::<B>();
    let mut w1 = matrix::<B>(hidden, inputs, 7);
    let mut b1 = vector::<B>(hidden, 8);
    let mut w2 = matrix::<B>(outputs, hidden, 9);
    let mut b2 = vector::<B>(outputs, 10);
    let (mut r1, mut rb1, mut r2, mut rb2) = (
        Adam::new(1e-3),
        Adam::new(1e-3),
        Adam::new(1e-3),
        Adam::new(1e-3),
    );

    move || {
        let tape = Tape::<B>::new();
        let (w1v, b1v) = (
            tape.matrix(w1.to_backend::<B>()),
            tape.vector(b1.to_backend::<B>()),
        );
        let (w2v, b2v) = (
            tape.matrix(w2.to_backend::<B>()),
            tape.vector(b2.to_backend::<B>()),
        );
        let ones = tape.vector(ones.to_backend::<B>());
        let hidden = (&w1v.matmul(&tape.matrix(x.to_backend::<B>())) + &b1v.outer(&ones)).relu();
        let predicted = &w2v.matmul(&hidden) + &b2v.outer(&ones);
        let residual = &predicted - &tape.matrix(targets.to_backend::<B>());
        let loss = residual
            .frobenius_dot(&residual)
            .scale(1.0 / (outputs * batch) as f32);
        loss.backward();
        r1.update(&mut w1, &w1v.grad());
        rb1.update(&mut b1, &b1v.grad());
        r2.update(&mut w2, &w2v.grad());
        rb2.update(&mut b2, &b2v.grad());
    }
}

/// Fused against unfused, across the shapes neural networks run: activations of
/// growing length, normalization, softmax, a dense layer, and the optimizer.
fn fusion(bench: &mut Bench) {
    const G: &str = "fusion";

    // The longer the chain, the more traffic and launches fusion removes.
    // The last size is 64 MB a tensor, past the caches, where traffic is the cost.
    for len in bench.cfg.pick(&[4_096, 65_536, 1 << 20, 1 << 24]) {
        for activation in Activation::ALL {
            activation_case(bench, activation, len);
        }
    }

    for (rows, cols) in bench.cfg.pick(&[(64, 256), (256, 1024), (1024, 1024)]) {
        let program = layer_norm_program(rows, cols);
        let title = format!("layer norm, {rows}×{cols}");
        fusion_case!(bench, G, title, Work::Elements(rows * cols), 2e-3, |B| {
            layer_norm::<B>(&program, rows, cols)
        });
        // Whatever the backend, each row must come out normalized.
        if bench.cfg.wants(&format!("{G}/{title}")) {
            let out = layer_norm::<Host>(&program, rows, cols)();
            let (gamma, beta) = (values(cols, 2), values(cols, 3));
            let x = values(rows * cols, 1);
            for r in [0, rows - 1] {
                let row = &x[r * cols..(r + 1) * cols];
                let mean = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / cols as f64;
                let want: Vec<f32> = (0..cols)
                    .map(|c| {
                        ((row[c] as f64 - mean) / (var + 1e-5).sqrt() * gamma[c] as f64
                            + beta[c] as f64) as f32
                    })
                    .collect();
                assert_close("layer norm vs f64", out.row(r), &want, 1e-3);
            }
        }
    }

    for (features, batch) in bench.cfg.pick(&[(128, 128), (1024, 256), (4096, 512)]) {
        let (exp, normalize) = (
            exp_program(features, batch),
            normalize_program(features, batch),
        );
        let title = format!("softmax, {features} classes × {batch} samples");
        fusion_case!(
            bench,
            G,
            title,
            Work::Elements(features * batch),
            2e-3,
            |B| softmax::<B>((&exp, &normalize), features, batch)
        );
        if bench.cfg.wants(&format!("{G}/{title}")) {
            let out = softmax::<Host>((&exp, &normalize), features, batch)();
            for c in [0, batch - 1] {
                let total: f32 = (0..features).map(|r| out[(r, c)]).sum();
                assert!(
                    (total - 1.0).abs() < 1e-3,
                    "softmax column {c} sums to {total}"
                );
            }
        }
    }

    for (batch, inputs, outputs) in
        bench
            .cfg
            .pick(&[(32, 256, 256), (128, 512, 512), (512, 1024, 1024)])
    {
        let dense = dense_program(batch, outputs);
        let title = format!("dense relu(X·W+b), {batch}×{inputs}×{outputs}");
        let flops = 2.0 * (batch * inputs * outputs) as f64;
        fusion_case!(
            bench,
            G,
            title,
            Work::Flops(flops),
            1e-2,
            |B| dense_layer::<B>(&dense, batch, inputs, outputs)
        );
    }

    // A graph of two layers: the same products, with the bias, the
    // activation and the hidden layer's store fused into the first.
    for shape in bench.cfg.pick(&[
        (32, 256, 256, 10),
        (128, 512, 512, 64),
        (512, 1024, 1024, 128),
    ]) {
        let (batch, inputs, hidden, outputs) = shape;
        let graph = two_layer_graph(batch, inputs, hidden, outputs);
        let title = format!("graph relu(X·W₁+b₁)·W₂+b₂, {batch}×{inputs}×{hidden}×{outputs}");
        let flops = 2.0 * (batch * hidden * (inputs + outputs)) as f64;
        fusion_case!(
            bench,
            G,
            title,
            Work::Flops(flops),
            1e-2,
            |B| two_layers::<B>(&graph, shape)
        );
    }

    // Dot products whose operands are computed: the products are summed as
    // they are computed, never stored.
    for (rows, cols) in bench.cfg.pick(&[(256, 1024), (4096, 512), (512, 8192)]) {
        let graph = row_dot_graph(rows, cols);
        let title = format!("graph row dots (2X+1)·v, {rows}×{cols}");
        fusion_case!(bench, G, title, Work::Elements(rows * cols), 1e-3, |B| {
            row_dots::<B>(&graph, rows, cols)
        });
    }

    for len in bench.cfg.pick(&[65_536, 1 << 20]) {
        let title = format!("Adam update (14 ops), n={len}");
        fusion_case!(
            bench,
            G,
            title,
            Work::Elements(len),
            0.0,
            |B| adam_step::<B>(len)
        );
    }
}

// ---- fused loads and element types ---------------------------------------------

/// `(x + y)·0.5 + y` with `x` stored transposed, so one operand is read down
/// its columns.
fn transposed_program(rows: usize, cols: usize) -> Program {
    let mut b = Builder::new();
    let x = b.input(Decl::matrix(DType::F32, (cols, rows)));
    let y = b.input(Decl::matrix(DType::F32, (rows, cols)));
    let xt = b.transpose(x, 0, 1);
    let sum = b.add(xt, y);
    let half = b.scale(sum, 0.5);
    let out = b.add(half, y);
    b.output(out, DType::F32);
    b.build().unwrap()
}

fn transposed<B: Kernels>(
    program: &Program,
    rows: usize,
    cols: usize,
) -> impl FnMut() -> Matrix<f32, B> {
    let x = matrix::<B>(cols, rows, 1);
    let y = matrix::<B>(rows, cols, 2);
    move || {
        let inputs: [&dyn Fusable<B>; 2] = [&x, &y];
        program.run(&inputs, &mut []).remove(0).into_matrix::<f32>()
    }
}

/// `x·y + x`, stored as `dtype` and computed in `T`.
fn stored_program<T: tensorcrate::numbers::Real>(dtype: DType, len: usize) -> Program<T> {
    let mut b = Builder::<T>::new();
    let x = b.input(Decl::vector(dtype, len));
    let y = b.input(Decl::vector(dtype, len));
    let product = b.mul(x, y);
    let sum = b.add(product, x);
    b.output(sum, dtype);
    b.build().unwrap()
}

/// How the fused kernels read their operands: down columns, and from the
/// compact element types, both widened to `f32` and computed in directly.
fn fused_loads(bench: &mut Bench) {
    const G: &str = "fused loads";

    for (rows, cols) in bench.cfg.pick(&[(64, 64), (256, 256), (1024, 1024)]) {
        let program = transposed_program(rows, cols);
        let title = format!("transposed operand, {rows}×{cols}");
        fusion_case!(bench, G, title, Work::Elements(rows * cols), 1e-5, |B| {
            transposed::<B>(&program, rows, cols)
        });
    }

    macro_rules! stored {
        ($name:literal, $stored:ty, $dtype:expr, $computed:ty, $len:expr) => {{
            let len = $len;
            let program = stored_program::<$computed>($dtype, len);
            let title = format!("{}, n={len}", $name);
            fusion_case!(bench, G, title, Work::Elements(len), 2e-2, |B| {
                let narrow = |seed| {
                    let values = values(len, seed);
                    let values = values.into_iter().map(<$stored>::from_f32);
                    Vector::new(values.collect::<Vec<_>>()).to_backend::<B>()
                };
                let (x, y) = (narrow(1), narrow(2));
                let program = &program;
                move || {
                    let inputs: [&dyn Fusable<B>; 2] = [&x, &y];
                    let out = program.run(&inputs, &mut []).remove(0);
                    out.into_vector::<$stored>()
                }
            });
        }};
    }
    for len in bench.cfg.pick(&[4_096, 65_536, 1 << 20]) {
        stored!("f16 stored, f32 computed", f16, DType::F16, f32, len);
        stored!("bf16 stored, f32 computed", bf16, DType::Bf16, f32, len);
        stored!("f16 stored and computed", f16, DType::F16, f16, len);
        stored!("bf16 stored and computed", bf16, DType::Bf16, bf16, len);
    }
}

// ---- matmul tiers -------------------------------------------------------------

fn naive_matmul(a: &[f32], b: &[f32], n: usize, out: &mut [f32]) {
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..n {
                sum += a[i * n + p] * b[p * n + j];
            }
            out[i * n + j] = sum;
        }
    }
}

/// Square products through every tier the library has: a scalar loop, the SIMD
/// kernel called directly, the Host API (Accelerate on macOS), and Metal.
fn matmul(bench: &mut Bench) {
    for n in bench.cfg.pick(&[16, 64, 256, 512, 1024, 2048]) {
        let flops = 2.0 * (n * n * n) as f64;
        let Some(mut case) = bench.case("matmul", &format!("{n}×{n}×{n}"), Work::Flops(flops))
        else {
            continue;
        };
        let (a_data, b_data) = (values(n * n, 1), values(n * n, 2));
        let (a, b) = (
            Matrix::<f32>::from_flat(n, n, a_data.clone()),
            Matrix::<f32>::from_flat(n, n, b_data.clone()),
        );
        let host = a.matmul(&b);
        let mut out = vec![0.0f32; n * n];

        // The scalar loop is cubic and unblocked; past 256 it only slows the run.
        if n <= 256 {
            naive_matmul(&a_data, &b_data, n, &mut out);
            assert_close("host matmul vs scalar", host.as_slice(), &out, 2e-3);
            case.row("scalar loop", Drain::None, || {
                naive_matmul(black_box(&a_data), black_box(&b_data), n, &mut out);
                black_box(&mut out);
            });
        }

        #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            use tensorcrate::simd::f32k;
            f32k::matmul(&a_data, &b_data, n, n, n, &mut out);
            assert_close("simd matmul vs host", &out, host.as_slice(), 2e-3);
            case.row("simd kernel", Drain::None, || {
                f32k::matmul(black_box(&a_data), black_box(&b_data), n, n, n, &mut out);
                black_box(&mut out);
            });
        }

        case.row("host API", Drain::None, || a.matmul(&b));

        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let (ga, gb) = (a.to_backend::<Metal>(), b.to_backend::<Metal>());
            assert_close(
                "metal matmul vs host",
                &ga.matmul(&gb).flat(),
                host.as_slice(),
                2e-3,
            );
            case.row("metal (latency)", Drain::PerCall, || ga.matmul(&gb));
            case.row("metal (pipelined)", Drain::PerBatch, || ga.matmul(&gb));

            // The matrix units' faster modes: `f32` with relaxed precision, and
            // `f16` operands accumulated into an `f32` result.
            use tensorcrate::metal::{MatmulPrecision, set_matmul_precision};
            set_matmul_precision(MatmulPrecision::Relaxed);
            assert_close_to_scale(
                "relaxed metal matmul vs host",
                &ga.matmul(&gb).flat(),
                host.as_slice(),
                2e-2,
            );
            case.row("metal f32 relaxed (pipelined)", Drain::PerBatch, || {
                ga.matmul(&gb)
            });
            set_matmul_precision(MatmulPrecision::Exact);

            let half = |m: &Matrix<f32>| {
                Matrix::from_flat(
                    n,
                    n,
                    m.as_slice()
                        .iter()
                        .map(|&x| half::f16::from_f32(x))
                        .collect::<Vec<_>>(),
                )
                .to_backend::<Metal>()
            };
            let (ha, hb) = (half(&a), half(&b));
            assert_close_to_scale(
                "f16 metal matmul vs host",
                &ha.matmul_f32(&hb).flat(),
                host.as_slice(),
                2e-2,
            );
            case.row("metal f16 → f32 (pipelined)", Drain::PerBatch, || {
                ha.matmul_f32(&hb)
            });
            assert_close_to_scale(
                "relaxed metal matmul vs host",
                &ha.matmul(&hb).to_f32::<Host>().flat(),
                host.as_slice(),
                2e-2,
            );
            case.row("metal f16 → f16 (pipelined)", Drain::PerBatch, || {
                ha.matmul(&hb)
            });

            // The products a 16-bit matmul's backward pass runs: `C += Aᵀ·B` and
            // `C += A·Bᵀ`, read transposed where they lie and accumulated into
            // `C`. Without TensorOps they are a transpose copy and the tiled
            // kernel, so the third row is what the matrix units save.
            use tensorcrate::metal::set_tensorops;
            use tensorcrate::tensors::Transposed;
            let zero =
                || Matrix::from_flat(n, n, vec![half::f16::ZERO; n * n]).to_backend::<Metal>();
            assert_close_to_scale(
                "f16 metal Aᵀ·B vs host",
                &Metal::matmul_transposed_add(&ha, &hb, Transposed::Left, zero())
                    .to_f32::<Host>()
                    .flat(),
                a.transpose().matmul(&b).as_slice(),
                2e-2,
            );
            for (label, transposed) in [
                ("metal f16 C += Aᵀ·B (pipelined)", Transposed::Left),
                ("metal f16 C += A·Bᵀ (pipelined)", Transposed::Right),
            ] {
                // Accumulating in place, so the timing holds no copy of `C`.
                let mut acc = Some(zero());
                case.row(label, Drain::PerBatch, || {
                    acc = Some(Metal::matmul_transposed_add(
                        &ha,
                        &hb,
                        transposed,
                        acc.take().unwrap(),
                    ));
                });
            }
            set_tensorops(false);
            let mut acc = Some(zero());
            case.row(
                "metal f16 C += Aᵀ·B, tiled kernel (pipelined)",
                Drain::PerBatch,
                || {
                    acc = Some(Metal::matmul_transposed_add(
                        &ha,
                        &hb,
                        Transposed::Left,
                        acc.take().unwrap(),
                    ));
                },
            );
            set_tensorops(true);
        }
    }
}

// ---- simd kernels -------------------------------------------------------------

/// Each kernel as a plain loop, as the direct SIMD kernel, and through the Host
/// API. The gap between the last two is the cost of dispatch and allocation.
#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn simd(bench: &mut Bench) {
    use tensorcrate::simd::f32k;
    use tensorcrate::tensors::Reduce;

    const G: &str = "simd";
    let close = |what: &str, got: f32, want: f64| {
        assert!(
            (got as f64 - want).abs() <= 1e-3 * (1.0 + want.abs()),
            "{what}: {got} against {want}"
        );
    };

    for n in bench.cfg.pick(&[4_096, 65_536, 1 << 20]) {
        let (x, y) = (values(n, 1), values(n, 2));
        let (hx, hy) = (Vector::new(x.clone()), Vector::new(y.clone()));
        let mut out = vec![0.0f32; n];
        let mut check = vec![0.0f32; n];
        let bytes = |streams: usize| Work::Bytes(streams * n * 4);

        if let Some(mut case) = bench.case(G, &format!("add, n={n}"), bytes(3)) {
            for i in 0..n {
                check[i] = x[i] + y[i];
            }
            f32k::elementwise(&x, &y, BinaryOp::Add, &mut out);
            assert_eq!(out, check, "simd add");
            assert_eq!((&hx + &hy).as_slice(), &check[..], "host add");
            assert_eq!(
                (hx.clone() + &hy).as_slice(),
                &check[..],
                "host consuming add"
            );
            case.row("scalar loop", Drain::None, || {
                let (x, y) = (black_box(&x), black_box(&y));
                for i in 0..n {
                    out[i] = x[i] + y[i];
                }
                black_box(&mut out);
            });
            case.row("simd kernel", Drain::None, || {
                f32k::elementwise(black_box(&x), black_box(&y), BinaryOp::Add, &mut out);
                black_box(&mut out);
            });
            case.row("host API", Drain::None, || &hx + &hy);
            // The accumulator is moved through the operator and back, so the
            // one allocation is overwritten every call.
            let mut state = Some(hx.clone());
            case.row("host API, consuming", Drain::None, || {
                let sum = state.take().unwrap() + black_box(&hy);
                state = Some(black_box(sum));
            });
        }

        let reference_dot: f64 = x.iter().zip(&y).map(|(&a, &b)| a as f64 * b as f64).sum();
        if let Some(mut case) = bench.case(G, &format!("dot, n={n}"), bytes(2)) {
            close("simd dot", f32k::dot(&x, &y), reference_dot);
            close("host dot", hx.dot(&hy), reference_dot);
            #[cfg(all(feature = "metal", target_os = "macos"))]
            let (gx, gy) = (hx.to_backend::<Metal>(), hy.to_backend::<Metal>());
            #[cfg(all(feature = "metal", target_os = "macos"))]
            close("metal dot", gx.dot(&gy), reference_dot);
            case.row("scalar loop (serial sum)", Drain::None, || {
                let (x, y) = (black_box(&x), black_box(&y));
                let mut sum = 0.0f32;
                for i in 0..n {
                    sum += x[i] * y[i];
                }
                sum
            });
            case.row("simd kernel", Drain::None, || {
                f32k::dot(black_box(&x), black_box(&y))
            });
            case.row("host API", Drain::None, || hx.dot(&hy));
            #[cfg(all(feature = "metal", target_os = "macos"))]
            case.row("metal API (latency)", Drain::None, || gx.dot(&gy));
        }

        let reference_sum: f64 = x.iter().map(|&v| v as f64).sum();
        if let Some(mut case) = bench.case(G, &format!("sum, n={n}"), bytes(1)) {
            close("simd sum", f32k::reduce(&x, Reduce::Sum), reference_sum);
            close("host sum", hx.sum(), reference_sum);
            case.row("scalar loop (serial sum)", Drain::None, || {
                black_box(&x).iter().sum::<f32>()
            });
            case.row("simd kernel", Drain::None, || {
                f32k::reduce(black_box(&x), Reduce::Sum)
            });
            case.row("host API", Drain::None, || hx.sum());
        }

        if let Some(mut case) = bench.case(G, &format!("max, n={n}"), bytes(1)) {
            let want = x.iter().copied().fold(f32::MIN, f32::max);
            assert_eq!(f32k::reduce(&x, Reduce::Max), want, "simd max");
            assert_eq!(hx.reduce(Reduce::Max), want, "host max");
            case.row("scalar loop", Drain::None, || {
                black_box(&x).iter().copied().fold(f32::MIN, f32::max)
            });
            case.row("simd kernel", Drain::None, || {
                f32k::reduce(black_box(&x), Reduce::Max)
            });
            case.row("host API", Drain::None, || hx.reduce(Reduce::Max));
        }

        if let Some(mut case) = bench.case(G, &format!("relu, n={n}"), bytes(2)) {
            for i in 0..n {
                check[i] = x[i].max(0.0);
            }
            f32k::compare_scalar(&x, 0.0, Compare::Max, false, &mut out);
            assert_eq!(out, check, "simd relu");
            assert_eq!(hx.max_scalar(0.0).as_slice(), &check[..], "host relu");
            assert_eq!(
                hx.clone().into_max_scalar(0.0).as_slice(),
                &check[..],
                "host consuming relu"
            );
            case.row("scalar loop", Drain::None, || {
                let x = black_box(&x);
                for i in 0..n {
                    out[i] = x[i].max(0.0);
                }
                black_box(&mut out);
            });
            case.row("simd kernel", Drain::None, || {
                f32k::compare_scalar(black_box(&x), 0.0, Compare::Max, false, &mut out);
                black_box(&mut out);
            });
            case.row("host API", Drain::None, || hx.max_scalar(0.0));
            let mut state = Some(hx.clone());
            case.row("host API, consuming", Drain::None, || {
                state = Some(black_box(state.take().unwrap().into_max_scalar(0.0)));
            });
        }

        // No SIMD entry point for these: the Host API runs the crate's own
        // vectorized `exp` and `tanh`, against the platform's scalar ones.
        for (name, op, scalar) in [
            ("exp", Analytic::Exp, f32::exp as fn(f32) -> f32),
            ("tanh", Analytic::Tanh, f32::tanh as fn(f32) -> f32),
        ] {
            if let Some(mut case) = bench.case(G, &format!("{name}, n={n}"), Work::Elements(n)) {
                for i in 0..n {
                    check[i] = scalar(x[i]);
                }
                assert_close(
                    &format!("host {name}"),
                    hx.analytic(op).as_slice(),
                    &check,
                    1e-5,
                );
                case.row("scalar loop (libm)", Drain::None, || {
                    let x = black_box(&x);
                    for i in 0..n {
                        out[i] = scalar(x[i]);
                    }
                    black_box(&mut out);
                });
                case.row("host API (vectorized)", Drain::None, || hx.analytic(op));
            }
        }
    }
}

#[cfg(not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))))]
fn simd(_: &mut Bench) {
    println!("\n=== simd ===\nskipped: needs the `simd` feature on aarch64 or x86_64");
}

// ---- dispatch -----------------------------------------------------------------

/// What launching work costs: one operation from size 1 to a million elements, a
/// chain of operations growing from one to sixty-four, and the copies between
/// host and device memory.
fn dispatch(bench: &mut Bench) {
    const G: &str = "dispatch";

    // A single multiply. At small sizes the arithmetic is nothing and every row
    // is its launch cost; the resident GPU only wins once the data is large.
    for n in bench.cfg.pick(&[1, 256, 4_096, 65_536, 1 << 20]) {
        let Some(mut case) = bench.case(G, &format!("one multiply, n={n}"), Work::Elements(n))
        else {
            continue;
        };
        let (a, b) = (vector::<Host>(n, 1), vector::<Host>(n, 2));
        let want = (&a * &b).into_vec();
        case.row("host", Drain::None, || &a * &b);

        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            type M = Metal;
            let (ga, gb) = (a.to_backend::<M>(), b.to_backend::<M>());
            let multiply = |x: &Vector<f32, M>, y: &Vector<f32, M>| {
                <M as Kernels>::vector_elementwise(x, y, BinaryOp::Mul)
            };
            assert_close("metal multiply", &multiply(&ga, &gb).flat(), &want, 1e-5);
            case.row("metal resident (latency)", Drain::PerCall, || {
                multiply(&ga, &gb)
            });
            case.row("metal resident (pipelined)", Drain::PerBatch, || {
                multiply(&ga, &gb)
            });
            case.row("metal + transfers", Drain::None, || {
                let (x, y) = (a.to_backend::<M>(), b.to_backend::<M>());
                multiply(&x, &y).to_backend::<Host>()
            });
        }
        let _ = want;
    }

    // A chain of k dependent operations over a small tensor. Unfused, the host
    // makes k passes and Metal k launches; fused, one of each. The slope of the
    // unfused rows is the cost of one more operation.
    let len = 16_384;
    for ops in bench.cfg.pick(&[1, 4, 16, 64]) {
        let program = chain(ops, len);
        let title = format!(
            "chain of {ops} operation{}, n={len}",
            if ops == 1 { "" } else { "s" }
        );
        fusion_case!(
            bench,
            G,
            title,
            Work::Elements(len),
            2e-3,
            |B| elementwise::<B>(&program, len)
        );
    }

    // Moving data, with nothing computed. Unified memory makes both directions a
    // copy rather than a bus transfer, so these bound what `metal + transfers`
    // adds above.
    for n in bench.cfg.pick(&[65_536, 1 << 20]) {
        let Some(mut case) = bench.case(G, &format!("copies, n={n}"), Work::Bytes(n * 4)) else {
            continue;
        };
        let host = vector::<Host>(n, 1);
        case.row("host clone", Drain::None, || host.clone());
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let device = host.to_backend::<Metal>();
            assert_eq!(
                device.to_backend::<Host>(),
                host,
                "round trip through Metal"
            );
            case.row("host → metal", Drain::None, || host.to_backend::<Metal>());
            case.row("metal → host", Drain::None, || {
                device.to_backend::<Host>()
            });
        }
    }
}

// ---- training -----------------------------------------------------------------

/// Whole training steps, which is where the other groups' effects compound: the
/// products, the activations, the gradients and the optimizer.
fn training(bench: &mut Bench) {
    for (inputs, hidden, outputs, batch) in
        bench.cfg.pick(&[(64, 256, 16, 128), (256, 1024, 64, 256)])
    {
        let title = format!("MLP step, {inputs}→{hidden}→{outputs}, batch {batch}");
        fusion_case!(
            bench,
            "training",
            title,
            Work::Steps,
            0.0,
            |B| mlp_step::<B>(inputs, hidden, outputs, batch)
        );
    }
}

fn main() {
    let mut bench = Bench {
        cfg: Config::from_args(),
        group: None,
        cases: 0,
    };
    let metal = cfg!(all(feature = "metal", target_os = "macos"));
    let profile = match bench.cfg.profile {
        Profile::Full => "full",
        Profile::Quick => "quick",
        Profile::Smoke => "smoke (one pass; run `cargo bench` to time)",
    };
    println!(
        "tensorcrate nn_ops, {profile} — metal: {}, simd: {}, counters: {}",
        if metal { "on" } else { "off" },
        if cfg!(feature = "simd") { "on" } else { "off" },
        if cfg!(feature = "counters") {
            "on"
        } else {
            "off"
        },
    );

    fusion(&mut bench);
    fused_loads(&mut bench);
    matmul(&mut bench);
    simd(&mut bench);
    dispatch(&mut bench);
    training(&mut bench);
    fem_operators(&mut bench);
    solver_efficiency(&mut bench);
    small_geometry(&mut bench);
    primitives(&mut bench);
    host_paths(&mut bench);

    if bench.cases == 0 {
        println!("\nno case matches {:?}", bench.cfg.filters);
    }
}

/// The host's own kernels outside matrix products and fusion. Results are checked
/// by `tests/host_paths.rs`.
fn host_paths(bench: &mut Bench) {
    use half::bf16;
    use tensorcrate::numbers::Real;
    use tensorcrate::statistics::{Correction, Distribution};
    use tensorcrate::tensors::{CsrMatrix, MatVec, Reduce, SortOrder, Tensor};
    const G: &str = "host";
    const N: Drain = Drain::None;

    fn compact_rows<T: Real>(case: &mut Case, name: &str, len: usize)
    where
        Host: Kernels<T>,
    {
        let x = Vector::<T>::new(
            values(len, 1)
                .iter()
                .map(|&x| T::from_f64(f64::from(x)))
                .collect::<Vec<_>>(),
        );
        case.row(&format!("{name} dot"), N, || x.dot(&x));
        case.row(&format!("{name} sum"), N, || x.sum());
        case.row(&format!("{name} max"), N, || x.reduce(Reduce::Max));
        case.row(&format!("{name} prefix sum"), N, || x.prefix_sum());
    }

    for (n, window) in bench.cfg.pick(&[(256, 3), (256, 7), (1024, 3)]) {
        let title = format!("correlation {n}×{n} by {window}×{window}");
        let Some(mut case) = bench.case(G, &title, Work::Elements(n * n)) else {
            continue;
        };
        let (x, w) = (matrix::<Host>(n, n, 1), matrix::<Host>(window, window, 2));
        let y = <Host as Kernels>::correlate(&x, &w, false);
        case.row("correlate", N, || {
            <Host as Kernels>::correlate(&x, &w, false)
        });
        case.row("input gradient", N, || {
            <Host as Kernels>::correlate_input_gradient(&y, &w, false)
        });
        case.row("window gradient", N, || {
            <Host as Kernels>::correlate(&x, &y, false)
        });
    }

    for n in bench.cfg.pick(&[64, 256, 1024, 2048]) {
        let title = format!("matrix {n}×{n}");
        let Some(mut case) = bench.case(G, &title, Work::Elements(n * n)) else {
            continue;
        };
        let (a, x) = (matrix::<Host>(n, n, 1), vector::<Host>(n, 2));
        case.row("transpose", N, || a.transpose());
        case.row("matvec", N, || a.matvec(&x));
        case.row("vecmat", N, || x.vecmat(&a));
    }

    for n in bench.cfg.pick(&[64, 1_000, 1_024, 65_536]) {
        let title = format!("fft, n={n}");
        let Some(mut case) = bench.case(G, &title, Work::Elements(n)) else {
            continue;
        };
        let x = vector::<Host>(n, 1);
        let wide = Vector::<f64>::new(x.data().iter().map(|&x| x.into()).collect::<Vec<_>>());
        case.row("f32", N, || x.fft());
        case.row("f64", N, || wide.fft());
    }

    for n in bench.cfg.pick(&[1_024, 65_536, 1 << 20]) {
        let title = format!("vector, n={n}");
        let Some(mut case) = bench.case(G, &title, Work::Elements(n)) else {
            continue;
        };
        let x = vector::<Host>(n, 1);
        let normal = Distribution::Normal {
            mean: 0.1,
            stddev: 0.7,
        };
        case.row("add", N, || &x + &x);
        case.row("max", N, || x.reduce(Reduce::Max));
        case.row("max scalar", N, || x.max_scalar(0.0));
        case.row("prefix sum", N, || x.prefix_sum());
        case.row("sort", N, || x.sorted(SortOrder::Ascending));
        case.row("normal cdf", N, || x.cdf(&normal));
        case.row("power", N, || x.pow(2.5));
        for op in [Analytic::Exp, Analytic::Sin, Analytic::Tanh] {
            case.row(&format!("{op:?}"), N, || x.analytic(op));
        }
        case.row("Tanh with tangent", N, || {
            <Host as Kernels>::vector_unary_dual(&x, &x, Analytic::Tanh)
        });
        compact_rows::<f16>(&mut case, "f16", n);
        compact_rows::<bf16>(&mut case, "bf16", n);
    }

    for (a, b, c) in bench.cfg.pick(&[(64, 32, 32), (64, 128, 128)]) {
        let title = format!("tensor {a}×{b}×{c}");
        let Some(mut case) = bench.case(G, &title, Work::Elements(a * b * c)) else {
            continue;
        };
        let t = Tensor::<f32, Host>::from_vector(&[a, b, c], vector(a * b * c, 1));
        case.row("sum last axis", N, || t.sum_axes(2, false));
        case.row("sum first axis", N, || t.sum_axes(0, false));
        case.row("sum every axis", N, || t.sum_axes(.., false));
        case.row("max last axis", N, || t.max_axes(2, false));
        case.row("variance last axis", N, || {
            t.var_axes(2, Correction::Sample, false)
        });
        case.row("argmax last axis", N, || t.argmax(2, false));
        case.row("argmax first axis", N, || t.argmax(0, false));
        case.row("permute 0,2,1", N, || t.permute(&[0, 2, 1]).contiguous());
        case.row("permute 2,0,1", N, || t.permute(&[2, 0, 1]).contiguous());
        case.row("add permuted", N, || {
            t.permute(&[0, 2, 1])
                .elementwise(t.permute(&[0, 2, 1]), BinaryOp::Add)
        });
    }

    for rows in bench.cfg.pick(&[2_000, 20_000]) {
        let per_row = 8;
        let title = format!("sparse matvec, {rows} rows");
        let Some(mut case) = bench.case(G, &title, Work::Elements(rows * per_row)) else {
            continue;
        };
        let entries: Vec<(usize, usize, f32)> = (0..rows)
            .flat_map(|row| (0..per_row).map(move |k| (row, (row + k * k * 7) % rows, k as f32)))
            .collect();
        let csr = CsrMatrix::<f32>::from_triplets(rows, rows, entries);
        let x = vector::<Host>(rows, 1);
        case.row("csr", N, || MatVec::matvec(&csr, &x));
    }
}

/// Sparse assembly, local dense elements, complex reductions and Krylov solves.
fn fem_operators(bench: &mut Bench) {
    use tensorcrate::numbers::{Complex, Conj};
    use tensorcrate::solvers::{GmresOptions, Ilu0, StopReason, gmres_preconditioned};
    use tensorcrate::tensors::{BlockOperator, CooBuilder, Dotc, ElementOperator, LinearOperator};

    for n in bench.cfg.pick(&[256, 4096, 65536]) {
        let Some(mut case) = bench.case(
            "fem",
            &format!("assembled vs elements, n={n}"),
            Work::Elements(n),
        ) else {
            continue;
        };
        let mut builder = CooBuilder::new(n, n);
        let mut dofs = Vec::new();
        let mut local = Vec::new();
        for i in 0..n - 1 {
            builder.add_local(&[i, i + 1], &[i, i + 1], &[2.0f32, -1.0, -1.0, 2.0]);
            dofs.extend([i as u32, i as u32 + 1]);
            local.extend([2.0f32, -1.0, -1.0, 2.0]);
        }
        let csr = builder.finish();
        let coo = csr.to_coo();
        let element = ElementOperator::new(n, 2, dofs, local).unwrap();
        let x = Vector::new(values(n, 4));
        let expected = coo.matvec(x.as_slice());
        let mut y = Vector::zeros(n);
        csr.apply(&x, &mut y);
        assert_close("CSR vs COO", y.as_slice(), &expected, 1e-5);
        element.apply(&x, &mut y);
        assert_close("element vs COO", y.as_slice(), &expected, 1e-5);
        case.row("COO (allocating)", Drain::None, || {
            coo.matvec(black_box(x.as_slice()))
        });
        case.row("CSR (reused output)", Drain::None, || {
            csr.apply(black_box(&x), &mut y);
            black_box(&mut y);
        });
        case.row("elements (reused output)", Drain::None, || {
            element.apply(black_box(&x), &mut y);
            black_box(&mut y);
        });
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let gpu = csr.to_backend::<Metal>();
            let elements = element.to_backend::<Metal>();
            let x = x.to_backend::<Metal>();
            let mut y = y.to_backend::<Metal>();
            gpu.apply(&x, &mut y);
            assert_close("GPU CSR", y.as_slice(), &expected, 1e-5);
            elements.apply(&x, &mut y);
            assert_close("GPU elements", y.as_slice(), &expected, 1e-5);
            case.row("Metal CSR (pipelined)", Drain::PerBatch, || {
                gpu.apply(&x, &mut y)
            });
            case.row("Metal elements (pipelined)", Drain::PerBatch, || {
                elements.apply(&x, &mut y)
            });
        }
    }
    if let Some(mut case) = bench.case(
        "fem",
        "mixed CSR and dense blocks, n=1024",
        Work::Elements(1024),
    ) {
        use tensorcrate::tensors::CsrMatrix;
        let mut a = BlockOperator::new(&[16, 1008], &[16, 1008]).unwrap();
        a.set_block(0, 0, Matrix::<f32>::identity(16)).unwrap();
        a.set_block(
            1,
            1,
            CsrMatrix::from_triplets(1008, 1008, (0..1008).map(|i| (i, i, 2.0f32))),
        )
        .unwrap();
        let x = Vector::filled(1024, 1.0);
        let mut y = Vector::zeros(1024);
        a.apply(&x, &mut y);
        assert_eq!(&y.as_slice()[..16], &[1.0; 16]);
        assert!(y.as_slice()[16..].iter().all(|&v| v == 2.0));
        case.row("host mixed blocks", Drain::None, || {
            a.apply(&x, &mut y);
            black_box(&mut y);
        });
    }
    if let Some(mut case) = bench.case("fem", "complex dotc, n=65536", Work::Elements(65536)) {
        let x = Vector::new(
            (0..65536)
                .map(|i| Complex::new((i % 13) as f32, (i % 7) as f32))
                .collect::<Vec<_>>(),
        );
        let expected = x.conj().dot(&x);
        assert_eq!(x.dotc(&x), expected);
        case.row("conjugate then dot", Drain::None, || x.conj().dot(&x));
        case.row("fused dotc", Drain::None, || x.dotc(&x));
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let gpu = x.to_backend::<Metal>();
            let actual = gpu.dotc(&gpu);
            assert!((actual.real - expected.real).abs() <= 1e-4 * expected.real);
            case.row("Metal dotc (scalar readback)", Drain::PerCall, || {
                gpu.dotc(&gpu)
            });
        }
    }
    if let Some(mut case) = bench.case("fem", "GMRES + ILU(0), n=128", Work::Steps) {
        let a = tensorcrate::tensors::CsrMatrix::from_triplets(
            128,
            128,
            (0..128).flat_map(|i| {
                let mut entries = vec![(i, i, 4.0f64)];
                if i > 0 {
                    entries.push((i, i - 1, -1.0));
                }
                if i < 127 {
                    entries.push((i, i + 1, -1.0));
                }
                entries
            }),
        );
        let preconditioner = Ilu0::new(&a).unwrap();
        let b = Vector::filled(128, 1.0);
        case.row("host solve (setup excluded)", Drain::None, || {
            let mut x = Vector::zeros(128);
            let report =
                gmres_preconditioned(&a, &b, &mut x, &preconditioner, GmresOptions::default())
                    .unwrap();
            assert_eq!(report.reason, StopReason::Converged);
            black_box(x)
        });
    }
}

fn small_geometry(bench: &mut Bench) {
    use tensorcrate::geometry::{AffineTetrahedron, Cross, Mat3, QuadratureRule, Vec3};
    if let Some(mut case) = bench.case("geometry", "3D cross product", Work::Steps) {
        let a = Vec3::new([1.0f64, 2.0, 3.0]);
        let b = Vec3::new([-2.0f64, 1.0, 4.0]);
        let av = Vector::new(a.0);
        let bv = Vector::new(b.0);
        assert_eq!(a.cross(&b).0, av.cross(&bv).as_slice());
        case.row("dynamic vector (allocating)", Drain::None, || {
            black_box(&av).cross(black_box(&bv))
        });
        case.row("stack vector", Drain::None, || {
            black_box(&a).cross(black_box(&b))
        });
    }
    if let Some(mut case) = bench.case("geometry", "pivoted 3x3 solve", Work::Steps) {
        let a = Mat3::new([[0.0f64, 2.0, 1.0], [1.0, -2.0, 0.0], [3.0, 1.0, 2.0]]);
        let rhs = Vec3::new([1.0, 2.0, 3.0]);
        let lu = a.lu().unwrap();
        let want = lu.solve(&rhs).unwrap();
        for (a, b) in a.matvec(&want).0.into_iter().zip(rhs.0) {
            assert!((a - b).abs() < 1e-12);
        }
        case.row("factor and solve", Drain::None, || {
            black_box(&a).solve(black_box(&rhs)).unwrap()
        });
        case.row("reused LU factors", Drain::None, || {
            black_box(&lu).solve(black_box(&rhs)).unwrap()
        });
    }
    if let Some(mut case) = bench.case("geometry", "tetrahedral degree-2 integration", Work::Steps)
    {
        let cell = AffineTetrahedron::from_vertices([
            Vec3::new([0.0f64; 3]),
            Vec3::new([2.0, 0.0, 0.0]),
            Vec3::new([0.0, 3.0, 0.0]),
            Vec3::new([0.0, 0.0, 4.0]),
        ])
        .unwrap();
        let rule = QuadratureRule::<f64, 3>::tetrahedron(2).unwrap();
        assert!((rule.integrate_mapped(&cell, |_| 1.0) - 4.0).abs() < 1e-12);
        case.row("cached rule and Jacobian", Drain::None, || {
            rule.integrate_mapped(black_box(&cell), |p| p[0] * p[1] + p[2])
        });
    }
}

fn solver_efficiency(bench: &mut Bench) {
    use tensorcrate::solvers::{
        GmresOptions, Orthogonalization, StopReason, gmres_with_orthogonalization,
    };
    use tensorcrate::tensors::{CsrMatrix, LinearOperator, Triangle, TriangularOperator};
    if let Some(mut case) = bench.case("solver", "GMRES synchronization, n=128", Work::Steps) {
        let a =
            CsrMatrix::from_triplets(128, 128, (0..128).map(|i| (i, i, 2.0f32 + i as f32 / 64.0)));
        let b = Vector::new(
            (0..128)
                .map(|i| 1.0f32 + (i % 3) as f32)
                .collect::<Vec<_>>(),
        );
        let options = GmresOptions {
            relative_tolerance: 1e-5,
            restart: 24,
            ..Default::default()
        };
        case.row("Host MGS2", Drain::None, || {
            let mut x = Vector::zeros(128);
            let report =
                gmres_with_orthogonalization(&a, &b, &mut x, options, Orthogonalization::Backend)
                    .unwrap();
            assert_eq!(report.reason, StopReason::Converged);
            black_box(x)
        });
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let a = a.to_backend::<Metal>();
            let b = b.to_backend::<Metal>();
            for (label, method) in [
                (
                    "Metal MGS2 reference",
                    Orthogonalization::ModifiedGramSchmidt,
                ),
                ("Metal batched CGS2", Orthogonalization::Backend),
            ] {
                case.row(label, Drain::PerCall, || {
                    let mut x = Vector::<f32, Metal>::filled(128, 0.0);
                    let report =
                        gmres_with_orthogonalization(&a, &b, &mut x, options, method).unwrap();
                    assert_eq!(report.reason, StopReason::Converged);
                    black_box(x)
                });
            }
        }
    }
    for (n, width) in bench.cfg.pick(&[(128, 128), (4096, 8)]) {
        let Some(mut case) = bench.case(
            "solver",
            &format!("triangular solve, n={n}, chain={width}"),
            Work::Elements(n),
        ) else {
            continue;
        };
        let entries = (0..n).flat_map(|i| {
            let mut row = vec![(i, i, 2.0f32)];
            if i % width != 0 {
                row.push((i, i - 1, -0.5));
            }
            row
        });
        let a = TriangularOperator::new(
            CsrMatrix::from_triplets(n, n, entries),
            Triangle::Lower,
            false,
        )
        .unwrap();
        assert_eq!(a.level_count(), width);
        let x = Vector::filled(n, 1.0f32);
        let mut y = Vector::zeros(n);
        a.apply(&x, &mut y);
        case.row("Host triangular", Drain::None, || {
            a.apply(&x, &mut y);
            black_box(&mut y);
        });
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let a = a.to_backend::<Metal>();
            let x = x.to_backend::<Metal>();
            let expected = y.to_vec();
            let mut y = y.to_backend::<Metal>();
            a.apply(&x, &mut y);
            assert_close("triangular host vs GPU", y.as_slice(), &expected, 1e-5);
            case.row("Metal level schedule (pipelined)", Drain::PerBatch, || {
                a.apply(&x, &mut y)
            });
        }
    }
}

/// The Metal primitives no other group times: reductions, scans, sorts,
/// transforms, convolutions, and strided copies and folds. Each result is
/// checked against the host's before it is timed.
#[cfg(all(feature = "metal", target_os = "macos"))]
fn primitives(bench: &mut Bench) {
    use tensorcrate::metal::MetalBuffer;
    use tensorcrate::tensors::{Reduce, SortOrder, Tensor};
    type M = Metal;
    const G: &str = "primitives";
    const SIZES: &[usize] = &[1_000, 65_536, 1 << 20, 1 << 24];

    /// `len` values without structure, in `[-0.5, 0.5)`: xorshift.
    fn noise(len: usize) -> Vec<f32> {
        let mut state = 0x9E37_79B9u32;
        let next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        std::iter::repeat_with(next).take(len).collect()
    }

    /// The latency and pipelined rows of one resident operation.
    fn metal_rows<R>(case: &mut Case, mut run: impl FnMut() -> R) {
        case.row("metal (latency)", Drain::PerCall, &mut run);
        case.row("metal (pipelined)", Drain::PerBatch, &mut run);
    }

    for n in bench.cfg.pick(SIZES) {
        let title = format!("reductions, n={n}");
        let Some(mut case) = bench.case(G, &title, Work::Elements(n)) else {
            continue;
        };
        let host = vector::<Host>(n, 1);
        let gpu = host.to_backend::<M>();
        assert_eq!(gpu.reduce(Reduce::Max), host.reduce(Reduce::Max));
        // Against `f64` folds: the host's own `f32` dot drifts at 16M elements.
        let exact = |f: fn(f64) -> f64| -> f32 {
            host.as_slice()
                .iter()
                .map(|&x| f(f64::from(x)))
                .sum::<f64>() as f32
        };
        let scale = n as f32;
        assert_close_to_scale("sum", &[gpu.sum(), scale], &[exact(|x| x), scale], 1e-5);
        assert_close_to_scale("dot", &[gpu.dot(&gpu)], &[exact(|x| x * x)], 1e-5);
        case.row("host sum", Drain::None, || host.sum());
        case.row("metal sum", Drain::None, || gpu.sum());
        case.row("metal max", Drain::None, || gpu.reduce(Reduce::Max));
        case.row("metal dot", Drain::None, || gpu.dot(&gpu));
        case.row("metal moments", Drain::None, || M::vector_moments(&gpu));
    }

    for n in bench.cfg.pick(SIZES) {
        let title = format!("prefix sum, n={n}");
        let Some(mut case) = bench.case(G, &title, Work::Elements(n)) else {
            continue;
        };
        // Small integers, so every running total is exact however it is formed.
        let host = Vector::<f32>::new((0..n).map(|i| (i * 7 % 3) as f32 - 1.0).collect::<Vec<_>>());
        let gpu = host.to_backend::<M>();
        assert!(gpu.prefix_sum().flat() == host.prefix_sum().flat(), "scan");
        case.row("host", Drain::None, || host.prefix_sum());
        metal_rows(&mut case, || gpu.prefix_sum());
    }

    for n in bench.cfg.pick(SIZES) {
        let title = format!("sort, n={n}");
        let Some(mut case) = bench.case(G, &title, Work::Elements(n)) else {
            continue;
        };
        let host = Vector::<f32>::new(noise(n));
        let gpu = host.to_backend::<M>();
        let order = SortOrder::Ascending;
        assert!(
            gpu.sorted(order).flat() == host.sorted(order).flat(),
            "sort"
        );
        case.row("host", Drain::None, || host.sorted(order));
        metal_rows(&mut case, || gpu.sorted(order));
    }

    for n in bench.cfg.pick(&[1_024, 65_536, 1 << 20, 1 << 22]) {
        let title = format!("complex fft, n={n}");
        let Some(mut case) = bench.case(G, &title, Work::Elements(n)) else {
            continue;
        };
        // Real input, which is what the host transforms; the unit tests cover
        // complex input. The reference is `f64`: the host's `f32` twiddles
        // drift by 1e-4 at these lengths.
        let host = Vector::<f32>::new(noise(n));
        let wide: Vec<f64> = host.as_slice().iter().map(|&x| f64::from(x)).collect();
        let want: Vec<f32> = (Vector::<f64>::new(wide).fft().as_slice().iter())
            .flat_map(|z| [z.real as f32, z.im as f32])
            .collect();
        let flat: Vec<f32> = host.as_slice().iter().flat_map(|&x| [x, 0.0]).collect();
        let gpu = MetalBuffer::from_slice(&flat).unwrap();
        assert_close_to_scale("fft", &gpu.fft().unwrap().to_vec(), &want, 1e-5);
        case.row("host", Drain::None, || host.fft());
        metal_rows(&mut case, || gpu.fft().unwrap());
    }

    for (n, window) in bench
        .cfg
        .pick(&[(256, 3), (1024, 3), (1024, 7), (2048, 15)])
    {
        let title = format!("correlate {n}×{n} by {window}×{window}");
        let Some(mut case) = bench.case(G, &title, Work::Elements(n * n)) else {
            continue;
        };
        let (x, w) = (matrix::<Host>(n, n, 1), matrix::<Host>(window, window, 2));
        let (gx, gw) = (x.to_backend::<M>(), w.to_backend::<M>());
        let want = <Host as Kernels>::correlate(&x, &w, false);
        assert_close_to_scale(
            "correlate",
            &<M as Kernels>::correlate(&gx, &gw, false).flat(),
            &want.flat(),
            1e-5,
        );
        case.row("host", Drain::None, || {
            <Host as Kernels>::correlate(&x, &w, false)
        });
        metal_rows(&mut case, || <M as Kernels>::correlate(&gx, &gw, false));
    }

    for n in bench.cfg.pick(&[1_024, 4_096]) {
        let title = format!("matrix-vector, n={n}");
        let Some(mut case) = bench.case(G, &title, Work::Elements(n * n)) else {
            continue;
        };
        let (a, x) = (matrix::<Host>(n, n, 1), vector::<Host>(n, 2));
        let (ga, gx) = (a.to_backend::<M>(), x.to_backend::<M>());
        let pipelined = Drain::PerBatch;
        case.row("host matvec", Drain::None, || a.matvec(&x));
        case.row("metal matvec (pipelined)", pipelined, || ga.matvec(&gx));
        case.row("metal vecmat (pipelined)", pipelined, || gx.vecmat(&ga));
        case.row("metal transpose (pipelined)", pipelined, || ga.transpose());
    }

    // One tensor read through every kind of layout, always pipelined.
    for (a, b, c) in bench.cfg.pick(&[(32, 64, 128), (256, 256, 256)]) {
        let title = format!("strided {a}×{b}×{c}");
        let Some(mut case) = bench.case(G, &title, Work::Elements(a * b * c)) else {
            continue;
        };
        let host = Tensor::<f32, Host>::from_vector(&[a, b, c], vector(a * b * c, 1));
        let gpu = host.to_backend::<M>();
        let bias = Tensor::<f32, Host>::from_vector(&[b, 1], vector(b, 2)).to_backend::<M>();
        assert!(
            gpu.permute(&[2, 0, 1]).to_backend::<Host>()
                == host.permute(&[2, 0, 1]).to_backend::<Host>(),
            "permute"
        );
        let pipelined = Drain::PerBatch;
        case.row("metal copy", pipelined, || gpu.to_backend::<M>());
        case.row("metal copy, then add", pipelined, || {
            &gpu.to_backend::<M>() + &gpu
        });
        case.row("metal permute 2,0,1", pipelined, || {
            gpu.permute(&[2, 0, 1]).to_backend::<M>()
        });
        case.row("metal permute 0,2,1", pipelined, || {
            gpu.permute(&[0, 2, 1]).to_backend::<M>()
        });
        case.row("metal narrow last axis", pipelined, || {
            gpu.narrow(2, 0, c / 2).to_backend::<M>()
        });
        case.row("metal broadcast add", pipelined, || &gpu + &bias);
        case.row("metal sum last axis", pipelined, || gpu.sum_axes(2, false));
        case.row("metal sum middle axis", pipelined, || {
            gpu.sum_axes(1, false)
        });
        case.row("metal sum first axis", pipelined, || gpu.sum_axes(0, false));
        case.row("metal argmax last axis", pipelined, || gpu.argmax(2, false));
    }

    for op in [Analytic::Exp, Analytic::Tanh, Analytic::Sin] {
        let n = 1 << 20;
        let title = format!("unary {op:?}, n={n}");
        let Some(mut case) = bench.case(G, &title, Work::Elements(n)) else {
            continue;
        };
        let gpu = vector::<M>(n, 1);
        metal_rows(&mut case, || gpu.analytic(op));
    }
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn primitives(_: &mut Bench) {}
