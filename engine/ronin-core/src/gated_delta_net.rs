//! Scalar Gated DeltaNet single-token recurrent update.
//!
//! Layout matches pinned GGML: state is transposed [value_head_dim, key_head_dim]
//! with row j containing S[:, j]. The state is updated before query readout.

/// Applies one Gated DeltaNet token to one value head.
///
/// `state` is a row-major transposed matrix with d*d values. `gate` is either
/// one scalar (shared decay) or d values (KDA per-column decay). The function
/// mutates state and returns the scaled attention output.
pub fn gated_delta_net_step(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    gate: &[f32],
    beta: f32,
    state: &mut [f32],
) -> Result<Vec<f32>, String> {
    let d = query.len();
    if d == 0 || key.len() != d || value.len() != d {
        return Err("Gated DeltaNet query, key and value dimensions must be equal and non-zero".into());
    }
    if gate.len() != 1 && gate.len() != d {
        return Err("Gated DeltaNet gate must be scalar or match head dimension".into());
    }
    if state.len() != d.checked_mul(d).ok_or("Gated DeltaNet state size overflow")? {
        return Err("Gated DeltaNet state must contain d*d values".into());
    }
    if !beta.is_finite() || query.iter().chain(key).chain(value).chain(gate).chain(state.iter()).any(|x| !x.is_finite()) {
        return Err("Gated DeltaNet inputs must be finite".into());
    }

    // GGML stores S transposed: row j is S[:, j].
    if gate.len() == 1 {
        let decay = gate[0].exp();
        for x in state.iter_mut() { *x *= decay; }
    } else {
        for j in 0..d {
            let row = &mut state[j*d..(j+1)*d];
            for i in 0..d { row[i] *= gate[i].exp(); }
        }
    }

    let mut delta = vec![0.0f32; d];
    for j in 0..d {
        let row = &state[j*d..(j+1)*d];
        let mut dot = 0.0f32;
        for i in 0..d { dot += row[i] * key[i]; }
        delta[j] = (value[j] - dot) * beta;
    }
    for j in 0..d {
        let row = &mut state[j*d..(j+1)*d];
        for i in 0..d { row[i] += key[i] * delta[j]; }
    }

    let scale = 1.0f32 / (d as f32).sqrt();
    let mut output = vec![0.0f32; d];
    for j in 0..d {
        let row = &state[j*d..(j+1)*d];
        let mut dot = 0.0f32;
        for i in 0..d { dot += row[i] * query[i]; }
        output[j] = dot * scale;
    }
    Ok(output)
}

/// # Safety
/// All vector pointers must reference the indicated readable/writable f32 ranges.
#[no_mangle]
pub unsafe extern "C" fn ronin_gated_delta_net_step_ffi(
    query: *const f32, key: *const f32, value: *const f32,
    gate: *const f32, gate_len: usize, beta: f32,
    state: *mut f32, dim: usize, output: *mut f32,
) -> i32 {
    if query.is_null() || key.is_null() || value.is_null() || gate.is_null()
        || state.is_null() || output.is_null() || dim == 0 || (gate_len != 1 && gate_len != dim) {
        return -1;
    }
    let q = unsafe { std::slice::from_raw_parts(query, dim) };
    let k = unsafe { std::slice::from_raw_parts(key, dim) };
    let v = unsafe { std::slice::from_raw_parts(value, dim) };
    let g = unsafe { std::slice::from_raw_parts(gate, gate_len) };
    let s = unsafe { std::slice::from_raw_parts_mut(state, dim * dim) };
    let out = unsafe { std::slice::from_raw_parts_mut(output, dim) };
    match gated_delta_net_step(q, k, v, g, beta, s) {
        Ok(values) => { out.copy_from_slice(&values); 0 }
        Err(_) => -2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_gate_updates_state_then_reads_query() {
        let mut state = vec![0.0f32; 4];
        let q = [1.0, 0.5];
        let k = [0.25, -0.5];
        let v = [2.0, -1.0];
        let out = gated_delta_net_step(&q, &k, &v, &[-0.1], 0.75, &mut state).unwrap();
        let delta = [1.5, -0.75];
        let expected_state = [k[0]*delta[0], k[1]*delta[0], k[0]*delta[1], k[1]*delta[1]];
        for (a,e) in state.iter().zip(expected_state) { assert!((a-e).abs() < 1e-7); }
        for j in 0..2 {
            let expected = (state[j*2]*q[0] + state[j*2+1]*q[1]) / 2.0f32.sqrt();
            assert!((out[j]-expected).abs() < 1e-7);
        }
    }

    #[test]
    fn vector_gate_decays_state_by_column() {
        let mut state = vec![1.0f32; 4];
        let zeros = [0.0f32; 2];
        let _ = gated_delta_net_step(&zeros, &zeros, &zeros, &[-0.1, -0.2], 0.0, &mut state).unwrap();
        assert!((state[0]-(-0.1f32).exp()).abs() < 1e-7);
        assert!((state[1]-(-0.2f32).exp()).abs() < 1e-7);
        assert!((state[2]-(-0.1f32).exp()).abs() < 1e-7);
        assert!((state[3]-(-0.2f32).exp()).abs() < 1e-7);
    }

    #[test]
    fn rejects_invalid_shapes_and_non_finite_inputs() {
        let mut state = [0.0f32; 4];
        assert!(gated_delta_net_step(&[1.0], &[1.0], &[1.0], &[0.0], 1.0, &mut state).is_err());
        assert!(gated_delta_net_step(&[1.0,2.0], &[1.0,2.0], &[1.0,2.0], &[0.0,0.0], 1.0, &mut [0.0;3]).is_err());
        assert!(gated_delta_net_step(&[f32::NAN,2.0], &[1.0,2.0], &[1.0,2.0], &[0.0], 1.0, &mut state).is_err());
    }
}
