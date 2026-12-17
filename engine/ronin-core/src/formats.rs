//! Canonical GGML quantized block layouts used by the first Q4_K engine path.
//!
//! These are owned Rust representations, not permission to cast arbitrary mmap
//! bytes. A future GGUF reader must validate little-endian host compatibility,
//! alignment, bounds and exact tensor byte lengths before creating typed views.

/// Values per K-quant block.
pub const QK_K: usize = 256;
/// Q4_K block: fp16 d + fp16 dmin + 12 scale/min bytes + 128 packed nibbles.
pub const Q4_K_BLOCK_BYTES: usize = 144;
/// Q8_K block: f32 d + 256 signed quants + sixteen i16 block sums.
pub const Q8_K_BLOCK_BYTES: usize = 292;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ4K {
    /// IEEE-754 binary16 bit pattern, little-endian in GGUF.
    pub d: u16,
    /// IEEE-754 binary16 bit pattern, little-endian in GGUF.
    pub dmin: u16,
    pub scales: [u8; 12],
    /// Two 4-bit values per byte.
    pub qs: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    /// Sum of each consecutive group of 16 quantized values.
    pub bsums: [i16; QK_K / 16],
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn canonical_block_sizes_match_ggml_layout() {
        assert_eq!(size_of::<BlockQ4K>(), Q4_K_BLOCK_BYTES);
        assert_eq!(size_of::<BlockQ8K>(), Q8_K_BLOCK_BYTES);
    }

    #[test]
    fn block_dimensions_are_consistent() {
        assert_eq!(QK_K / 2, 128);
        assert_eq!(QK_K / 16, 16);
    }
}
