//! Scalar f32 transformer operators used by the Qwen3.5 execution path.
//!
//! These deliberately simple implementations are correctness baselines. They
//! are not SIMD-optimized and must be compared with the pinned GGML graph before
//! being used as a model-parity claim.

/// Root-mean-square normalization with one learned scale per feature.
///
/// Pinned GGML accumulates squares in ggml_float (f64 on the CPU reference
/// path), rounds the mean to f32, computes the f32 scale, then applies
/// (x * scale) * weight. Preserve that sequence for differential parity.
pub fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32) -> Result<Vec<f32>, String> {
    if input.is_empty() {
        return Err("RMSNorm input must not be empty".into());
    }
    if input.len() != weight.len() {
        return Err("RMSNorm input and weight lengths must match".into());
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err("RMSNorm epsilon must be finite and positive".into());
    }

    let mut sum_squares = 0.0f64;
    for &value in input {
        sum_squares += f64::from(value * value);
    }
    let mean_square = (sum_squares / input.len() as f64) as f32;
    let scale = 1.0f32 / (mean_square + epsilon).sqrt();

    Ok(input.iter().zip(weight).map(|(&x, &w)| (x * scale) * w).collect())
}

/// Elementwise SiLU, x * sigmoid(x).
#[inline]
pub fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// SwiGLU activation: SiLU(gate) multiplied elementwise by up.
pub fn swiglu(gate: &[f32], up: &[f32]) -> Result<Vec<f32>, String> {
    if gate.len() != up.len() {
        return Err("SwiGLU gate and up lengths must match".into());
    }
    Ok(gate.iter().zip(up).map(|(&g, &u)| silu(g) * u).collect())
}

/// Elementwise residual addition.
pub fn residual_add(left: &[f32], right: &[f32]) -> Result<Vec<f32>, String> {
    if left.len() != right.len() {
        return Err("residual input lengths must match".into());
    }
    Ok(left.iter().zip(right).map(|(&a, &b)| a + b).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_matches_scalar_definition() {
        let input = [1.0, -2.0, 3.0, -4.0];
        let weight = [0.5, 1.0, 1.5, 2.0];
        let actual = rms_norm(&input, &weight, 1.0e-6).unwrap();
        let sum = input.iter().map(|&x| f64::from(x * x)).sum::<f64>();
        let mean = (sum / input.len() as f64) as f32;
        let scale = 1.0f32 / (mean + 1.0e-6).sqrt();
        let expected = [
            (1.0f32 * scale) * 0.5,
            (-2.0f32 * scale) * 1.0,
            (3.0f32 * scale) * 1.5,
            (-4.0f32 * scale) * 2.0,
        ];
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() <= 1.0e-7);
        }
    }

    #[test]
    fn rms_norm_matches_pinned_ggml_accumulation_order_at_qwen_hidden_size() {
        let input: Vec<f32> = (0..2560)
            .map(|i| ((i as f32 * 0.0137).sin() * 2.1) + ((i as f32 * 0.0031).cos() * 0.4))
            .collect();
        let weight: Vec<f32> = (0..2560)
            .map(|i| 0.75 + (i as f32 * 0.001).sin() * 0.2)
            .collect();

        // Mirrors ggml_compute_forward_rms_norm_f32 at the pinned upstream
        // commit: ggml_float sum, f32 mean/scale, then x * scale * weight.
        let mut sum = 0.0f64;
        for &x in &input {
            sum += f64::from(x * x);
        }
        let mean = (sum / input.len() as f64) as f32;
        let scale = 1.0f32 / (mean + 1.0e-6).sqrt();
        let expected: Vec<f32> = input.iter().zip(&weight)
            .map(|(&x, &w)| x * scale * w)
            .collect();
        let actual = rms_norm(&input, &weight, 1.0e-6).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn rms_norm_rejects_invalid_shapes_and_epsilon() {
        assert!(rms_norm(&[], &[], 1.0e-6).is_err());
        assert!(rms_norm(&[1.0], &[], 1.0e-6).is_err());
        assert!(rms_norm(&[1.0], &[1.0], 0.0).is_err());
        assert!(rms_norm(&[1.0], &[1.0], f32::NAN).is_err());
    }

    #[test]
    fn swiglu_matches_silu_times_up() {
        let gate = [-2.0, 0.0, 1.0, 4.0];
        let up = [3.0, -1.0, 2.0, 0.5];
        let actual = swiglu(&gate, &up).unwrap();
        for i in 0..gate.len() {
            let expected = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
            assert!((actual[i] - expected).abs() < 1.0e-7);
        }
        assert!(swiglu(&[1.0], &[]).is_err());
    }

    #[test]
    fn residual_add_is_elementwise_and_checks_shape() {
        assert_eq!(residual_add(&[1.0, -2.0], &[3.0, 4.0]).unwrap(), vec![4.0, 2.0]);
        assert!(residual_add(&[1.0], &[1.0, 2.0]).is_err());
    }
}
