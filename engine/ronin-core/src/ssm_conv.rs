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

/// Runs a causal multi-token convolution over persistent per-channel history.
/// History and input are channel-major: [channels, kernel-1] and [channels, tokens].
/// On return, history contains the last kernel-1 samples of the concatenated stream.
pub fn ssm_conv_sequence(
    history: &mut [f32], input: &[f32], weights: &[f32],
    channels: usize, kernel: usize, tokens: usize,
) -> Result<Vec<f32>, String> {
    if channels == 0 || kernel < 2 || tokens == 0
        || channels.checked_mul(kernel - 1) != Some(history.len())
        || channels.checked_mul(tokens) != Some(input.len())
        || channels.checked_mul(kernel) != Some(weights.len()) {
        return Err("SSM sequence convolution shape mismatch".into());
    }
    if history.iter().chain(input).chain(weights).any(|x| !x.is_finite()) {
        return Err("SSM sequence convolution inputs must be finite".into());
    }
    let mut output = vec![0.0f32; channels * tokens];
    for c in 0..channels {
        let h0 = c * (kernel - 1);
        let x0 = c * tokens;
        let w0 = c * kernel;
        for t in 0..tokens {
            let mut sum = 0.0f32;
            for k in 0..kernel {
                let pos = t + k;
                let sample = if pos < kernel - 1 { history[h0 + pos] }
                    else { input[x0 + pos - (kernel - 1)] };
                sum += sample * weights[w0 + k];
            }
            output[x0 + t] = sum;
        }
        let total = kernel - 1 + tokens;
        for k in 0..kernel - 1 {
            let pos = total - (kernel - 1) + k;
            history[h0 + k] = if pos < kernel - 1 { history[h0 + pos] }
                else { input[x0 + pos - (kernel - 1)] };
        }
    }
    Ok(output)
}

/// # Safety
/// Pointers must reference valid history, input, weights, and output ranges.
#[no_mangle]
pub unsafe extern "C" fn ronin_ssm_conv_sequence_ffi(
    history: *mut f32, input: *const f32, weights: *const f32,
    channels: usize, kernel: usize, tokens: usize, output: *mut f32,
) -> i32 {
    if history.is_null() || input.is_null() || weights.is_null() || output.is_null()
        || channels == 0 || kernel < 2 || tokens == 0 { return -1; }
    let Some(hn) = channels.checked_mul(kernel - 1) else { return -1; };
    let Some(xn) = channels.checked_mul(tokens) else { return -1; };
    let Some(wn) = channels.checked_mul(kernel) else { return -1; };
    let h = unsafe { std::slice::from_raw_parts_mut(history, hn) };
    let x = unsafe { std::slice::from_raw_parts(input, xn) };
    let w = unsafe { std::slice::from_raw_parts(weights, wn) };
    let y = unsafe { std::slice::from_raw_parts_mut(output, xn) };
    match ssm_conv_sequence(h, x, w, channels, kernel, tokens) {
        Ok(v) => { y.copy_from_slice(&v); 0 }, Err(_) => -2,
    }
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
        assert_eq!(y, vec![3.5, 1.5]);
    }
    #[test]
    fn streams_multiple_tokens_and_commits_tail_history() {
        let mut history = vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0];
        let input = vec![4.0, 5.0, 6.0, 40.0, 50.0, 60.0];
        let weights = vec![1.0; 8];
        let out = ssm_conv_sequence(&mut history, &input, &weights, 2, 4, 3).unwrap();
        assert_eq!(out, vec![10.0, 14.0, 18.0, 100.0, 140.0, 180.0]);
        assert_eq!(history, vec![4.0, 5.0, 6.0, 40.0, 50.0, 60.0]);
    }
    #[test]
    fn rejects_invalid_shape() {
        assert!(ssm_conv_window(&[1.0], &[1.0], 2, 4).is_err());
    }
}
