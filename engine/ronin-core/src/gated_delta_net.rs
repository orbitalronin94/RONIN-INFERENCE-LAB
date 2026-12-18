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

/// Tensor dimensions for grouped, multi-token Gated DeltaNet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatedDeltaNetShape {
    pub tokens: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub dim: usize,
    pub gate_width: usize,
}

/// Applies Gated DeltaNet sequentially across tokens and grouped heads.
/// Q/K use [tokens, key_heads, dim], V uses [tokens, value_heads, dim],
/// gates use [tokens, value_heads, gate_width] (gate_width is 1 or dim),
/// beta uses [tokens, value_heads], and state uses [value_heads, dim, dim].
/// Value head h is paired with key/query head h % key_heads.
pub fn gated_delta_net_sequence(
    query: &[f32], key: &[f32], value: &[f32], gate: &[f32], beta: &[f32],
    state: &mut [f32], shape: GatedDeltaNetShape,
) -> Result<Vec<f32>, String> {
    let GatedDeltaNetShape { tokens, key_heads, value_heads, dim, gate_width } = shape;
    if tokens == 0 || key_heads == 0 || value_heads == 0 || dim == 0
        || !value_heads.is_multiple_of(key_heads) || (gate_width != 1 && gate_width != dim) {
        return Err("Gated DeltaNet sequence dimensions are invalid".into());
    }
    let qk = tokens.checked_mul(key_heads).and_then(|n| n.checked_mul(dim)).ok_or("Q/K size overflow")?;
    let vv = tokens.checked_mul(value_heads).and_then(|n| n.checked_mul(dim)).ok_or("V size overflow")?;
    let gg = tokens.checked_mul(value_heads).and_then(|n| n.checked_mul(gate_width)).ok_or("gate size overflow")?;
    let ss = value_heads.checked_mul(dim).and_then(|n| n.checked_mul(dim)).ok_or("state size overflow")?;
    let bb = tokens.checked_mul(value_heads).ok_or("beta size overflow")?;
    if query.len() != qk || key.len() != qk || value.len() != vv || gate.len() != gg
        || beta.len() != bb || state.len() != ss {
        return Err("Gated DeltaNet sequence tensor shape mismatch".into());
    }
    let profile_start = crate::profile::enabled().then(std::time::Instant::now);
    let mut output = vec![0.0f32; vv];
    for t in 0..tokens {
        for h in 0..value_heads {
            let kh = h % key_heads;
            let q0 = (t * key_heads + kh) * dim;
            let v0 = (t * value_heads + h) * dim;
            let g0 = (t * value_heads + h) * gate_width;
            let s0 = h * dim * dim;
            let out = gated_delta_net_step(
                &query[q0..q0+dim], &key[q0..q0+dim], &value[v0..v0+dim],
                &gate[g0..g0+gate_width], beta[t*value_heads+h],
                &mut state[s0..s0+dim*dim],
            )?;
            output[v0..v0+dim].copy_from_slice(&out);
        }
    }
    if let Some(start) = profile_start { crate::profile::record(crate::profile::GDN, start.elapsed()); }
    Ok(output)
}

/// # Safety
/// All pointers must reference the exact tensor ranges described by `shape`.
#[no_mangle]
pub unsafe extern "C" fn ronin_gated_delta_net_sequence_ffi(
    query: *const f32, key: *const f32, value: *const f32,
    gate: *const f32, beta: *const f32, state: *mut f32,
    tokens: usize, key_heads: usize, value_heads: usize, dim: usize,
    gate_width: usize, output: *mut f32,
) -> i32 {
    if query.is_null() || key.is_null() || value.is_null() || gate.is_null()
        || beta.is_null() || state.is_null() || output.is_null() { return -1; }
    let Some(qk) = tokens.checked_mul(key_heads).and_then(|n| n.checked_mul(dim)) else { return -1; };
    let Some(vv) = tokens.checked_mul(value_heads).and_then(|n| n.checked_mul(dim)) else { return -1; };
    let Some(gg) = tokens.checked_mul(value_heads).and_then(|n| n.checked_mul(gate_width)) else { return -1; };
    let Some(bb) = tokens.checked_mul(value_heads) else { return -1; };
    let Some(ss) = value_heads.checked_mul(dim).and_then(|n| n.checked_mul(dim)) else { return -1; };
    let q = unsafe { std::slice::from_raw_parts(query, qk) };
    let k = unsafe { std::slice::from_raw_parts(key, qk) };
    let v = unsafe { std::slice::from_raw_parts(value, vv) };
    let g = unsafe { std::slice::from_raw_parts(gate, gg) };
    let b = unsafe { std::slice::from_raw_parts(beta, bb) };
    let s = unsafe { std::slice::from_raw_parts_mut(state, ss) };
    let y = unsafe { std::slice::from_raw_parts_mut(output, vv) };
    let shape = GatedDeltaNetShape { tokens, key_heads, value_heads, dim, gate_width };
    match gated_delta_net_sequence(q, k, v, g, b, s, shape) {
        Ok(result) => { y.copy_from_slice(&result); 0 }, Err(_) => -2,
    }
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
    fn grouped_heads_process_tokens_in_order_with_shared_qk_heads() {
        let query = vec![1.0,0.0, 0.0,1.0];
        let key = vec![1.0,0.0, 0.0,1.0];
        let value = vec![1.0,0.0, 0.0,1.0, 2.0,0.0, 0.0,2.0];
        let gate = vec![0.0; 4];
        let beta = vec![1.0; 4];
        let mut state = vec![0.0; 8];
        let out = gated_delta_net_sequence(&query,&key,&value,&gate,&beta,&mut state,GatedDeltaNetShape { tokens: 2, key_heads: 1, value_heads: 2, dim: 2, gate_width: 1 }).unwrap();
        assert_eq!(out.len(), 8);
        assert!(state.iter().any(|x| *x != 0.0));
    }

    #[test]
    fn rejects_invalid_shapes_and_non_finite_inputs() {
        let mut state = [0.0f32; 4];
        assert!(gated_delta_net_step(&[1.0], &[1.0], &[1.0], &[0.0], 1.0, &mut state).is_err());
        assert!(gated_delta_net_step(&[1.0,2.0], &[1.0,2.0], &[1.0,2.0], &[0.0,0.0], 1.0, &mut [0.0;3]).is_err());
        assert!(gated_delta_net_step(&[f32::NAN,2.0], &[1.0,2.0], &[1.0,2.0], &[0.0], 1.0, &mut state).is_err());
    }
}
