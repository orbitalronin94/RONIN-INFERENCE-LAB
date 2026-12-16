# H23 / H27 source audit — do not fabricate patches

**Pinned source:** `ggml-org/llama.cpp@756aea708a097e27c1aa437c4f1a2059c592ab8a`

These two hypotheses need a narrower implementation contract before they are safe to turn into candidate patches.

## H23 — Q8_K activation layout conversion

The tiled path does real work after Q8_K quantization:

1. `tiled_unpack_src1_q8_K()` copies natural `block_q8_K.qs` bytes into the per-thread tile workspace and copies `d` and `bsums`.
2. The caller invokes `tiled_repack_src1()`.
3. On AVX-512 VNNI, `tiled_repack_src1()` transposes the natural row-major activation bytes into the kernel's group-local `[kg%16][kg/16][row][4]` layout.
4. On AVX2, the function instead applies the activation bias in place; it does not perform the AVX-512 transpose.

This is a genuine extra layout pass, but it is not safe to delete. The consumer kernel expects the transformed layout on the AVX-512 path. A valid H23 candidate must fuse source-row loading with the required transpose (and preserve the AVX2 bias behavior), while still filling `d` and `bsums` correctly. Merely skipping `tiled_repack_src1()` would corrupt results.

**Decision:** retain H23 as an active research target, but do not add a placeholder or unvalidated patch. The next implementation should be an architecture-gated fused unpack/repack producer with a scalar/reference equivalence test.

## H27 — Q8_K block sums

The Q8_K quantizer computes the per-16-element `bsums` as part of producing each `block_q8_K`. The Q4_K × Q8_K dot kernels consume those sums for the Q4_K minimum/offset correction. The tiled path copies the sums into its own workspace; it does not independently recompute the same sums from the activation bytes.

Therefore, the original claim that the active path computes and then immediately recomputes `bsums` is not established by this source. Removing the sums would either require recomputing them inside the dot kernel or changing the producer/consumer layout. Recomputing adds arithmetic and is not presumed faster.

**Decision:** do not implement H27 as “remove bsums”. Reframe it as a measured workspace-traffic/layout experiment only if profiling shows the `bsums` copy is material. Otherwise reject the hypothesis.

## Evidence needed before either patch

- Dispatch trace showing the actual AVX2/AVX-512 path on the pinned runner.
- Counts and bytes for Q8_K source copies, activation transpose/bias, and `bsums` workspace traffic.
- Isolated patch with exact numerical/output parity.
- Full-model paired measurements including preparation and workspace costs.
