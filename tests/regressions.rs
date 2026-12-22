//! Inputs that once panicked, aborted or answered wrongly.

use num_traits::NumCast;

use tensorcrate::errors::Error;
use tensorcrate::numbers::{
    Complex, Dual, FixedPoint, ParseFixedPointError, Power, Rounding, Tan, Tanh, bf16, f16,
};
use tensorcrate::optim::{AdaGrad, Adam, RmsProp, Rule};
use tensorcrate::projections::{project_onto_ball, project_onto_capped_simplex};
use tensorcrate::statistics::special::{
    inverse_gaussian_cdf, inverse_gaussian_pdf, inverse_gaussian_ppf,
};
use tensorcrate::tensors::{Matrix, Tape, Tensor, Vector};

/// A stored header for `f32` elements that promises `rows × cols` and holds none.
fn truncated(kind: u8, rows: u64, cols: u64) -> Vec<u8> {
    let mut bytes = b"TCR1".to_vec();
    bytes.extend([1, kind, 1, 0x10]);
    bytes.extend(rows.to_le_bytes());
    bytes.extend(cols.to_le_bytes());
    bytes
}

#[test]
fn a_corrupt_extent_is_an_error_not_an_allocation() {
    let vector = Vector::<f32>::read_from(&truncated(0, u64::MAX / 2, 1)[..]);
    assert!(matches!(vector, Err(Error::Io(_))));
    let matrix = Matrix::<f32>::read_from(&truncated(1, 1 << 40, 1 << 20)[..]);
    assert!(matches!(matrix, Err(Error::Io(_))));
}

#[test]
fn rounding_parses_never_panic() {
    let parse = |text: &str, rounding| FixedPoint::<0>::parse_rounded(text, rounding);
    let tiny = format!("0.{}1", "0".repeat(45));
    assert_eq!(parse(&tiny, Rounding::Nearest), Ok(FixedPoint::from_int(0)));
    assert_eq!(parse(&tiny, Rounding::Ceil), Ok(FixedPoint::from_int(1)));
    let negative = format!("-{tiny}");
    assert_eq!(
        parse(&negative, Rounding::Floor),
        Ok(FixedPoint::from_int(-1))
    );
    let nines = format!("0.{}", "9".repeat(38));
    assert_eq!(
        parse(&nines, Rounding::Nearest),
        Ok(FixedPoint::from_int(1))
    );
    assert_eq!(
        FixedPoint::<18>::parse_rounded(&"9".repeat(32), Rounding::Nearest),
        Err(ParseFixedPointError::Overflow)
    );
}

#[test]
fn any_display_precision_pads_with_zeros() {
    let value = FixedPoint::<2>::from_int(1_234_567_890);
    assert_eq!(
        format!("{value:.40}"),
        format!("1234567890.{}", "0".repeat(40))
    );
    assert_eq!(format!("{:.3}", FixedPoint::<0>::from_int(-7)), "-7.000");
}

#[test]
fn casting_keeps_a_unit_the_float_rounded_up() {
    let almost = FixedPoint::<6>::from_raw(8_999_999_999_999_999_999);
    let whole = <FixedPoint<0> as NumCast>::from(almost).unwrap();
    assert_eq!(whole.raw(), 9_000_000_000_000);
}

#[test]
fn a_constant_exponent_differentiates_at_nonpositive_bases() {
    let square = |x: f64| Dual::variable(x).power(Dual::constant(2.0));
    assert_eq!(square(-2.0), Dual::new(4.0, -4.0));
    assert_eq!(square(0.0), Dual::new(0.0, 0.0));
    let one = Dual::variable(0.0f64).power(Dual::constant(0.0));
    assert_eq!(one, Dual::new(1.0, 0.0));
}

#[test]
fn tape_powers_have_finite_gradients_at_zero() {
    let tape = Tape::new();
    let base = tape.tensor(Tensor::from_vec(&[3], vec![0.0f32, 0.0, 2.0]));
    let exponent = tape.tensor(Tensor::from_vec(&[3], vec![0.0f32, 2.0, 3.0]));
    base.power(&exponent).sum().backward();
    assert_eq!(base.grad().to_vec(), [0.0, 0.0, 12.0]);
    let by_exponent = exponent.grad().to_vec();
    assert_eq!(by_exponent[..2], [0.0, 0.0]);
    assert!((by_exponent[2] - 8.0 * 2.0f32.ln()).abs() < 1e-5);

    base.power_scalar(0.0, false).sum().backward();
    assert_eq!(base.grad().to_vec(), [0.0; 3]);
}

#[test]
fn a_dual_remainder_differentiates_with_the_quotient_fixed() {
    // z mod 2 = z − round(z/2)·2, so d/dz is one wherever rounding is smooth.
    let z = Complex::new(Dual::new(3.4f64, 1.0), Dual::new(0.2, 0.0));
    let two = Complex::new(Dual::constant(2.0), Dual::constant(0.0));
    assert_eq!((z % two).real.dual, 1.0);
}

#[test]
fn complex_functions_keep_small_parts_and_large_arguments() {
    let root = Complex::new(1e10f64, 1.0).sqrt();
    assert!((root.im - 5e-6).abs() < 1e-18);
    let root = Complex::new(-1e10f64, -1.0).sqrt();
    assert!((root.real - 5e-6).abs() < 1e-18 && root.im == -1e5);
    assert_eq!(Complex::new(0.0f64, 0.0).sqrt(), Complex::new(0.0f64, 0.0));
    assert!(Complex::new(1e200f64, 1e200).abs().is_finite());

    assert_eq!(Complex::new(50.0f32, 0.5).tanh().real, 1.0);
    assert_eq!(Complex::new(-800.0f64, 0.5).tanh().real, -1.0);
    assert_eq!(Complex::new(0.5f32, 60.0).tan().im, 1.0);
    // The two forms agree where they meet, near |x| = 19 for f64.
    let (below, above) = (
        Complex::new(19.0f64, 0.7).tanh(),
        Complex::new(19.1f64, 0.7).tanh(),
    );
    assert!((below.im / above.im / 0.2f64.exp() - 1.0).abs() < 1e-9);
}

#[test]
fn determinants_pivot_on_the_largest_entry() {
    let m = Matrix::from_rows([[1e-20f64, 1.0, 1.0], [1.0, 1.0, 2.0], [1.0, 2.0, 1.0]]);
    assert!((m.determinant() - 2.0).abs() < 1e-12);
    let exact = Matrix::from_rows([[0i64, 2, 1], [3, 1, 4], [5, 2, 6]]);
    assert_eq!(exact.determinant(), 5);
}

#[test]
fn a_dual_matrix_singular_in_its_real_part_has_no_inverse() {
    let m = Matrix::from_rows([[Dual::new(0.0f64, 1.0)]]);
    assert!(matches!(m.inverse(), Err(Error::Singular)));
}

#[test]
fn inverse_gaussian_reaches_the_far_tail_and_the_ends() {
    for (mean, shape) in [(1.0, 1.0), (3.0, 0.01), (0.5, 40.0)] {
        for p in [1e-300, 1e-100, 1e-30, 1e-10, 0.01, 0.5, 0.99, 0.999_999] {
            let x = inverse_gaussian_ppf(p, mean, shape);
            let back = inverse_gaussian_cdf(x, mean, shape);
            assert!(
                (back / p - 1.0).abs() < 1e-8,
                "p={p:e} mean={mean} shape={shape}: cdf(ppf) = {back:e}"
            );
        }
    }
    assert!(inverse_gaussian_cdf(f64::NAN, 1.0, 1.0).is_nan());
    assert_eq!(inverse_gaussian_cdf(f64::INFINITY, 1.0, 1.0), 1.0);
    assert_eq!(inverse_gaussian_pdf(f64::INFINITY, 1.0, 1.0), 0.0);
}

#[test]
fn the_ball_projection_survives_overflowing_squares() {
    let half = Vector::new([f16::from_f32(300.0), f16::from_f32(-400.0)]);
    let clipped = project_onto_ball(&half, f16::from_f32(5.0));
    assert_eq!(clipped.to_vec(), [f16::from_f32(3.0), f16::from_f32(-4.0)]);
    let inside = project_onto_ball(&half, f16::from_f32(600.0));
    assert_eq!(inside.to_vec(), half.to_vec());
}

#[test]
#[should_panic(expected = "the cap is negative")]
fn a_negative_simplex_cap_is_rejected() {
    project_onto_capped_simplex(&Vector::new([0.5f32, 0.5]), -1.0);
}

#[test]
fn adaptive_optimizers_step_in_the_compact_types() {
    macro_rules! check {
        ($t:ty) => {{
            let gradient = Vector::new([<$t>::from_f32(0.0), <$t>::from_f32(1.0)]);
            let start = || Vector::new([<$t>::from_f32(1.0); 2]);
            let rate = <$t>::from_f32(0.1);
            let step = |rule: &mut dyn FnMut(&mut Vector<$t>)| {
                let mut parameters = start();
                for _ in 0..3 {
                    rule(&mut parameters);
                }
                let values = parameters.to_vec();
                assert_eq!(values[0], <$t>::from_f32(1.0), "a zero gradient moved");
                assert!(values[1] < <$t>::from_f32(1.0), "no descent: {values:?}");
            };
            let mut adam = Adam::new(rate);
            step(&mut |p| adam.update(p, &gradient));
            let mut rms = RmsProp::new(rate);
            step(&mut |p| rms.update(p, &gradient));
            let mut ada = AdaGrad::new(rate);
            step(&mut |p| ada.update(p, &gradient));
        }};
    }
    check!(f16);
    check!(bf16);
}

#[test]
#[should_panic(expected = "different tapes")]
fn maximum_rejects_operands_of_two_tapes() {
    let (first, second) = (Tape::new(), Tape::new());
    let a = first.vector(Vector::new([1.0f32, 2.0]));
    let b = second.vector(Vector::new([2.0f32, 1.0]));
    a.maximum(&b);
}

#[test]
fn a_long_f32_fft_keeps_its_precision() {
    let n = 1usize << 16;
    let k = n / 2 - 1;
    let tone = |i: usize| ((i * k % n) as f64 / n as f64 * std::f64::consts::TAU).cos() as f32;
    let spectrum = Vector::new((0..n).map(tone).collect::<Vec<_>>()).fft();
    let peak = n as f32 / 2.0;
    for (i, value) in spectrum.data().iter().enumerate() {
        let expected = if i == k || i == n - k { peak } else { 0.0 };
        assert!(
            (value.real - expected).hypot(value.im) < 2e-6 * peak,
            "bin {i}"
        );
    }
}
