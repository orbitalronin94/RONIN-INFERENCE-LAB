//! Scalar causal SSM convolution window, matching GGML ssm_conv F32 layout.
//! Input and weights are channel-major: [channels, kernel_width].
pub fn ssm_conv_window(input: &[f32], weights: &[f32], channels: usize, kernel: usize) -> Result<Vec<f32>, String> {
    if channels == 0 || kernel == 0 || channels.checked_mul(kernel) != Some(input.len()) || input.len() != weights.len() {
        return Err("SSM convolution input/weight shape mismatch".into());
    }
    if input.iter().chain(weights).any(|x| !x.is_finite()) {
        return Err("SSM convolution inputs must be finite".into());
    }
    let mut output = vec![0.0f32; channels];
    for c in 0..channels {
        let mut sum = 0.0f32;
        for k in 0..kernel {
            sum += input[c * kernel + k] * weights[c * kernel + k];
        }
        output[c] = sum;
    }
    Ok(output)
}

/// # Safety
/// Pointers must reference input_len, weight_len, and channels valid f32 values.
#[no_mangle]
pub unsafe extern "C" fn ronin_ssm_conv_window_ffi(
    input: *const f32, weights: *const f32, channels: usize, kernel: usize, output: *mut f32,
) -> i32 {
    if input.is_null() || weights.is_null() || output.is_null() || channels == 0 || kernel == 0 {
        return -1;
    }
    let Some(n) = channels.checked_mul(kernel) else { return -1; };
    let x = unsafe { std::slice::from_raw_parts(input, n) };
    let w = unsafe { std::slice::from_raw_parts(weights, n) };
    let y = unsafe { std::slice::from_raw_parts_mut(output, channels) };
    match ssm_conv_window(x, w, channels, kernel) {
        Ok(v) => { y.copy_from_slice(&v); 0 }
        Err(_) => -2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn computes_channelwise_causal_window_dot() {
        let x = [1.0,2.0,3.0,4.0, -1.0,0.5,2.0,-2.0];
        let w = [0.5,0.25,-0.5,1.0, 1.0,2.0,0.5,-0.25];
        let y = ssm_conv_window(&x,&w,2,4).unwrap();
        assert_eq!(y, vec![2.0, -1.5]);
    }
    #[test]
    fn rejects_invalid_shape() {
        assert!(ssm_conv_window(&[1.0], &[1.0], 2, 4).is_err());
    }
}
