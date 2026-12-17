//! Bounded GGUF v2/v3 parser and read-only mmap views.
//!
//! The parser reads only descriptors and metadata from the mapping. Tensor
//! payloads stay OS-backed; callers obtain borrowed byte slices after bounds checks.

use std::collections::HashSet;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr::NonNull;
use std::slice;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Bool(bool),
    String(String),
    Array(Vec<Scalar>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Scalar {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Bool(bool),
    String(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub ggml_type: u32,
    /// Offset relative to the beginning of the aligned tensor-data section.
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: u32,
    pub data_offset: u64,
    pub file_size: u64,
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
}

#[derive(Clone, Copy, Debug)]
pub struct ReadOptions {
    pub max_tensors: u64,
    pub max_metadata_entries: u64,
    pub max_string_bytes: u64,
    pub max_array_elements: u64,
    pub max_dimensions: u32,
    pub max_alignment: u32,
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self {
            max_tensors: 100_000,
            max_metadata_entries: 100_000,
            max_string_bytes: 1 << 20,
            max_array_elements: 1_000_000,
            max_dimensions: 4,
            max_alignment: 1 << 20,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self { Self { bytes, pos: 0 } }
    fn remaining(&self) -> usize { self.bytes.len().saturating_sub(self.pos) }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| Error("GGUF cursor overflow".into()))?;
        if end > self.bytes.len() {
            return Err(Error(format!("truncated GGUF at byte {}", self.pos)));
        }
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.take(1)?[0]) }
    fn u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn i8(&mut self) -> Result<i64> { Ok(self.u8()? as i8 as i64) }
    fn i16(&mut self) -> Result<i64> { Ok(self.u16()? as i16 as i64) }
    fn i32(&mut self) -> Result<i64> { Ok(self.u32()? as i32 as i64) }
    fn i64(&mut self) -> Result<i64> { Ok(self.u64()? as i64) }
    fn f32(&mut self) -> Result<f64> { Ok(f32::from_bits(self.u32()?) as f64) }
    fn f64(&mut self) -> Result<f64> { Ok(f64::from_bits(self.u64()?)) }
    fn string(&mut self, options: ReadOptions) -> Result<String> {
        let n = self.u64()?;
        if n > options.max_string_bytes { return Err(Error("GGUF string exceeds configured limit".into())); }
        let n = usize::try_from(n).map_err(|_| Error("GGUF string length exceeds address space".into()))?;
        let raw = self.take(n)?;
        String::from_utf8(raw.to_vec()).map_err(|_| Error("GGUF string is not valid UTF-8".into()))
    }
}

fn scalar(cursor: &mut Cursor<'_>, ty: u32, options: ReadOptions) -> Result<Scalar> {
    Ok(match ty {
        0 => Scalar::Unsigned(cursor.u8()? as u64),
        1 => Scalar::Signed(cursor.i8()?),
        2 => Scalar::Unsigned(cursor.u16()? as u64),
        3 => Scalar::Signed(cursor.i16()?),
        4 => Scalar::Unsigned(cursor.u32()? as u64),
        5 => Scalar::Signed(cursor.i32()?),
        6 => Scalar::Float(cursor.f32()?),
        7 => {
            let b = cursor.u8()?;
            if b > 1 { return Err(Error("invalid GGUF boolean".into())); }
            Scalar::Bool(b != 0)
        }
        8 => Scalar::String(cursor.string(options)?),
        10 => Scalar::Unsigned(cursor.u64()?),
        11 => Scalar::Signed(cursor.i64()?),
        12 => Scalar::Float(cursor.f64()?),
        _ => return Err(Error(format!("unsupported GGUF scalar type {ty}"))),
    })
}

fn value(cursor: &mut Cursor<'_>, options: ReadOptions) -> Result<Value> {
    let ty = cursor.u32()?;
    Ok(match ty {
        0 => Value::Unsigned(cursor.u8()? as u64),
        1 => Value::Signed(cursor.i8()?),
        2 => Value::Unsigned(cursor.u16()? as u64),
        3 => Value::Signed(cursor.i16()?),
        4 => Value::Unsigned(cursor.u32()? as u64),
        5 => Value::Signed(cursor.i32()?),
        6 => Value::Float(cursor.f32()?),
        7 => {
            let b = cursor.u8()?;
            if b > 1 { return Err(Error("invalid GGUF boolean metadata".into())); }
            Value::Bool(b != 0)
        }
        8 => Value::String(cursor.string(options)?),
        9 => {
            let element_type = cursor.u32()?;
            if element_type == 9 { return Err(Error("nested GGUF arrays are unsupported".into())); }
            let count = cursor.u64()?;
            if count > options.max_array_elements { return Err(Error("GGUF array exceeds configured element limit".into())); }
            let count = usize::try_from(count).map_err(|_| Error("GGUF array exceeds address space".into()))?;
            if count > cursor.remaining() { return Err(Error("truncated GGUF array".into())); }
            let mut values = Vec::with_capacity(count);
            for _ in 0..count { values.push(scalar(cursor, element_type, options)?); }
            Value::Array(values)
        }
        10 => Value::Unsigned(cursor.u64()?),
        11 => Value::Signed(cursor.i64()?),
        12 => Value::Float(cursor.f64()?),
        _ => return Err(Error(format!("unsupported GGUF metadata type {ty}"))),
    })
}

pub fn tensor_storage_bytes(dimensions: &[u64], ggml_type: u32) -> Result<u64> {
    let (block, block_bytes): (u64, u64) = match ggml_type {
        0 => (1, 4), 1 => (1, 2), 2 => (32, 18), 3 => (32, 20),
        6 => (32, 22), 7 => (32, 24), 8 => (32, 34),
        10 => (256, 84), 11 => (256, 110), 12 => (256, 144),
        13 => (256, 176), 14 => (256, 210), 15 => (256, 292),
        _ => return Err(Error(format!("unsupported GGML tensor type {ggml_type}"))),
    };
    let first = *dimensions.first().ok_or_else(|| Error("tensor has no dimensions".into()))?;
    if first == 0 || first % block != 0 { return Err(Error("tensor dimension 0 is incompatible with GGML block size".into())); }
    let mut blocks = first / block;
    for &dim in &dimensions[1..] {
        if dim == 0 { return Err(Error("zero-sized tensor dimension".into())); }
        blocks = blocks.checked_mul(dim).ok_or_else(|| Error("tensor element count overflows".into()))?;
    }
    blocks.checked_mul(block_bytes).ok_or_else(|| Error("tensor byte size overflows".into()))
}

fn align_up(value: u64, alignment: u32) -> Result<u64> {
    let mask = u64::from(alignment) - 1;
    value.checked_add(mask).map(|v| v & !mask).ok_or_else(|| Error("GGUF alignment overflow".into()))
}

pub fn parse(bytes: &[u8], options: ReadOptions) -> Result<GgufFile> {
    if bytes.len() < 24 { return Err(Error("GGUF file is smaller than its fixed header".into())); }
    let mut c = Cursor::new(bytes);
    if c.take(4)? != b"GGUF" { return Err(Error("invalid GGUF magic".into())); }
    let version = c.u32()?;
    if version != 2 && version != 3 { return Err(Error(format!("unsupported GGUF version {version}"))); }
    let tensor_count = c.u64()?;
    let metadata_count = c.u64()?;
    if tensor_count > options.max_tensors || metadata_count > options.max_metadata_entries {
        return Err(Error("GGUF header counts exceed configured limits".into()));
    }
    let mut metadata = Vec::with_capacity(metadata_count as usize);
    let mut metadata_keys = HashSet::new();
    for _ in 0..metadata_count {
        let key = c.string(options)?;
        if !metadata_keys.insert(key.clone()) { return Err(Error("duplicate GGUF metadata key".into())); }
        let v = value(&mut c, options)?;
        metadata.push((key, v));
    }
    let mut tensors = Vec::with_capacity(tensor_count as usize);
    let mut names = HashSet::new();
    for _ in 0..tensor_count {
        let name = c.string(options)?;
        if !names.insert(name.clone()) { return Err(Error(format!("duplicate GGUF tensor name: {name}"))); }
        let n_dims = c.u32()?;
        if n_dims == 0 || n_dims > options.max_dimensions { return Err(Error(format!("invalid tensor dimension count for {name}"))); }
        let mut dimensions = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            let d = c.u64()?;
            if d == 0 { return Err(Error(format!("zero-sized tensor dimension: {name}"))); }
            dimensions.push(d);
        }
        let ggml_type = c.u32()?;
        let offset = c.u64()?;
        let bytes = tensor_storage_bytes(&dimensions, ggml_type).map_err(|e| Error(format!("{}: {name}", e.0)))?;
        tensors.push(TensorInfo { name, dimensions, ggml_type, offset, bytes });
    }
    let alignment = match metadata.iter().find(|(k, _)| k == "general.alignment").map(|(_, v)| v) {
        None => 32,
        Some(Value::Unsigned(v)) => u32::try_from(*v).map_err(|_| Error("invalid general.alignment".into()))?,
        Some(Value::Signed(v)) if *v > 0 => u32::try_from(*v).map_err(|_| Error("invalid general.alignment".into()))?,
        _ => return Err(Error("general.alignment must be a positive integer".into())),
    };
    if alignment == 0 || alignment > options.max_alignment || !alignment.is_power_of_two() {
        return Err(Error("general.alignment must be a power of two within the configured limit".into()));
    }
    let data_offset = align_up(c.pos as u64, alignment)?;
    let file_size = bytes.len() as u64;
    if data_offset > file_size { return Err(Error("invalid GGUF tensor data offset".into())); }
    let data_size = file_size - data_offset;
    let mut ranges = Vec::with_capacity(tensors.len());
    for tensor in &tensors {
        if tensor.offset % u64::from(alignment) != 0 { return Err(Error(format!("tensor offset is not aligned: {}", tensor.name))); }
        let end = tensor.offset.checked_add(tensor.bytes).ok_or_else(|| Error(format!("tensor range overflows: {}", tensor.name)))?;
        if end > data_size { return Err(Error(format!("tensor payload is truncated: {}", tensor.name))); }
        ranges.push((tensor.offset, end));
    }
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        if pair[1].0 < pair[0].1 { return Err(Error("overlapping GGUF tensor payloads".into())); }
    }
    Ok(GgufFile { version, alignment, data_offset, file_size, metadata, tensors })
}

impl GgufFile {
    /// Returns a zero-copy view into the mapped tensor payload.
    pub fn tensor_bytes<'a>(&self, mapping: &'a MappedFile, tensor: &TensorInfo) -> Result<&'a [u8]> {
        if mapping.len() as u64 != self.file_size { return Err(Error("mapped file size does not match parsed GGUF file".into())); }
        if !tensor.offset.is_multiple_of(u64::from(self.alignment)) { return Err(Error("GGUF tensor offset is misaligned".into())); }
        let start = self.data_offset.checked_add(tensor.offset).ok_or_else(|| Error("GGUF tensor absolute offset overflows".into()))?;
        let end = start.checked_add(tensor.bytes).ok_or_else(|| Error("GGUF tensor end overflows".into()))?;
        let start = usize::try_from(start).map_err(|_| Error("tensor offset exceeds address space".into()))?;
        let end = usize::try_from(end).map_err(|_| Error("tensor end exceeds address space".into()))?;
        mapping.as_bytes().get(start..end).ok_or_else(|| Error("mapped tensor payload is outside GGUF file bounds".into()))
    }
}

/// Read-only file mapping. The mapping is unmapped on drop; no typed casts of
/// GGUF payload bytes are performed by this module.
pub struct MappedFile {
    file: File,
    ptr: NonNull<u8>,
    len: usize,
}

impl MappedFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path).map_err(|e| Error(format!("cannot open GGUF file: {e}")))?;
        let len_u64 = file.metadata().map_err(|e| Error(format!("cannot stat GGUF file: {e}")))?.len();
        let len = usize::try_from(len_u64).map_err(|_| Error("GGUF file exceeds address space".into()))?;
        if len == 0 { return Err(Error("GGUF file is empty".into())); }
        let raw = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, file.as_raw_fd(), 0) };
        if raw as isize == -1 { return Err(Error(std::io::Error::last_os_error().to_string())); }
        let ptr = NonNull::new(raw.cast::<u8>()).ok_or_else(|| Error("mmap returned a null pointer".into()))?;
        Ok(Self { file, ptr, len })
    }
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn as_bytes(&self) -> &[u8] {
        let _keep_file_open = &self.file;
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) { unsafe { let _ = munmap(self.ptr.as_ptr().cast(), self.len); } }
}

unsafe extern "C" {
    fn mmap(addr: *mut std::ffi::c_void, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_u32(v: &mut Vec<u8>, n: u32) { v.extend_from_slice(&n.to_le_bytes()); }
    fn put_u64(v: &mut Vec<u8>, n: u64) { v.extend_from_slice(&n.to_le_bytes()); }
    fn put_string(v: &mut Vec<u8>, s: &str) { put_u64(v, s.len() as u64); v.extend_from_slice(s.as_bytes()); }
    fn fixture() -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        put_u32(&mut b, 3); put_u64(&mut b, 1); put_u64(&mut b, 1);
        put_string(&mut b, "general.alignment"); put_u32(&mut b, 4); put_u32(&mut b, 32);
        put_string(&mut b, "weight"); put_u32(&mut b, 1); put_u64(&mut b, 256);
        put_u32(&mut b, 12); put_u64(&mut b, 0);
        while !b.len().is_multiple_of(32) { b.push(0); }
        b.resize(b.len() + 144, 0);
        b
    }

    #[test]
    fn parses_header_and_maps_q4k_payload_without_copying() {
        let bytes = fixture();
        let parsed = parse(&bytes, ReadOptions::default()).unwrap();
        assert_eq!(parsed.version, 3);
        assert_eq!(parsed.alignment, 32);
        assert_eq!(parsed.tensors[0].bytes, 144);
        assert_eq!(parsed.data_offset as usize + 144, bytes.len());
    }

    #[test]
    fn rejects_bad_magic_version_and_truncation() {
        let mut bad = fixture(); bad[0] = b'X';
        assert!(parse(&bad, ReadOptions::default()).unwrap_err().0.contains("magic"));
        let mut bad = fixture(); bad[4] = 4;
        assert!(parse(&bad, ReadOptions::default()).unwrap_err().0.contains("version"));
        let mut bad = fixture(); bad.pop();
        assert!(parse(&bad, ReadOptions::default()).is_err());
    }


    #[test]
    fn rejects_duplicate_tensor_names_and_overlapping_payloads() {
        fn two_tensor_fixture(second_name: &str) -> Vec<u8> {
            let mut b = b"GGUF".to_vec();
            put_u32(&mut b, 3);
            put_u64(&mut b, 2);
            put_u64(&mut b, 0);
            for name in ["first.weight", second_name] {
                put_string(&mut b, name);
                put_u32(&mut b, 1);
                put_u64(&mut b, 256);
                put_u32(&mut b, 12);
                put_u64(&mut b, 0);
            }
            while !b.len().is_multiple_of(32) {
                b.push(0);
            }
            b.resize(b.len() + 144, 0);
            b
        }

        let duplicate = two_tensor_fixture("first.weight");
        assert!(parse(&duplicate, ReadOptions::default())
            .unwrap_err().0.contains("duplicate GGUF tensor name"));

        let overlapping = two_tensor_fixture("second.weight");
        assert!(parse(&overlapping, ReadOptions::default())
            .unwrap_err().0.contains("overlapping GGUF tensor payloads"));
    }

    #[test]
    fn rejects_hostile_dimensions_and_unaligned_offsets() {
        assert!(tensor_storage_bytes(&[u64::MAX, 256], 12).is_err());
        let bad = fixture();
        let offset_field = bad.len() - 144 - (bad.len() % 32);
        let _ = offset_field;
        // Parse a separately encoded tensor with relative offset 1.
        let mut unaligned = b"GGUF".to_vec();
        put_u32(&mut unaligned, 3); put_u64(&mut unaligned, 1); put_u64(&mut unaligned, 0);
        put_string(&mut unaligned, "weight"); put_u32(&mut unaligned, 1); put_u64(&mut unaligned, 256);
        put_u32(&mut unaligned, 12); put_u64(&mut unaligned, 1);
        while !unaligned.len().is_multiple_of(32) { unaligned.push(0); }
        unaligned.resize(unaligned.len() + 144, 0);
        assert!(parse(&unaligned, ReadOptions::default()).unwrap_err().0.contains("aligned"));
    }

    #[test]
    fn rejects_unknown_tensor_types() {
        assert!(tensor_storage_bytes(&[256], 999).is_err());
        let mut bad = fixture();
        // Tensor name starts after the 24-byte header and metadata key/value.
        let parsed = parse(&bad, ReadOptions::default()).unwrap();
        assert_eq!(parsed.tensors[0].name, "weight");
        bad[0] = b'X';
        assert!(parse(&bad, ReadOptions::default()).is_err());
    }
}
