//! GGUF v2/v3 reader: header, metadata key/values and tensor table, over a memory map.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

const MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::I8(v) if v >= 0 => v as u64,
            Value::U16(v) => v as u64,
            Value::I16(v) if v >= 0 => v as u64,
            Value::U32(v) => v as u64,
            Value::I32(v) if v >= 0 => v as u64,
            Value::U64(v) => v,
            Value::I64(v) if v >= 0 => v as u64,
            _ => return None,
        })
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Value::F32(v) => Some(v),
            Value::F64(v) => Some(v as f32),
            _ => self.as_u64().map(|v| v as f32),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => None,
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Str(s) => {
                let one_line: String = s.chars().take(80).collect::<String>().replace('\n', "\\n");
                if s.chars().count() > 80 { write!(f, "\"{one_line}…\"") } else { write!(f, "\"{one_line}\"") }
            }
            Value::Array(a) => {
                let shown: Vec<String> = a.iter().take(4).map(|v| v.to_string()).collect();
                if a.len() > 4 { write!(f, "[{}, … ({} items)]", shown.join(", "), a.len()) } else { write!(f, "[{}]", shown.join(", ")) }
            }
            Value::Bool(b) => write!(f, "{b}"),
            Value::F32(v) => write!(f, "{v}"),
            Value::F64(v) => write!(f, "{v}"),
            other => write!(f, "{}", other.as_u64().map(|v| v.to_string()).unwrap_or_else(|| format!("{other:?}"))),
        }
    }
}

/// ggml tensor element types this engine knows about (ids from ggml.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q8_0,
    /// 256-value super-blocks: 16 sub-blocks of 16 with a 4-bit scale and 4-bit min, 2-bit values
    Q2K,
    /// 256-value super-blocks: 16 sub-blocks of 16 with 6-bit scale, 3-bit values
    Q3K,
    /// 256-value super-blocks: 8 sub-blocks of 32 with 6-bit scale and min, 4-bit values
    Q4K,
    /// 256-value super-blocks: 8 sub-blocks of 32 with 6-bit scale and min, 5-bit values
    Q5K,
    /// 256-value super-blocks: 16 sub-blocks of 16 with 8-bit scale, 6-bit values
    Q6K,
    /// Older and rarer formats, read by dequantising rows: llama.cpp falls back to them for tensors whose
    /// rows are not a multiple of 256 (e.g. GLM-4.7-Flash's 192-wide attn_k_b), and BF16 for full precision.
    Bf16,
    /// 32-value blocks, f16 scale: (4-bit - 8) * d
    Q4_0,
    /// 32-value blocks, f16 scale and min: 4-bit * d + m
    Q4_1,
    /// 32-value blocks, f16 scale, 5th bits apart: (5-bit - 16) * d
    Q5_0,
    /// 32-value blocks, f16 scale and min, 5th bits apart: 5-bit * d + m
    Q5_1,
    /// 32-value blocks, f16 scale, 4-bit indices into a fixed non-linear table
    Iq4Nl,
    /// i-quants (see iquant.rs): 256-value blocks whose values come 8 (or 4) at a time from fixed grids
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3S,
    Iq3Xxs,
    /// ghost-infer's own (never in a file): IQ3_S re-laid at load as a 4-bit code a value (sign, level 1..15),
    /// the IQ4_NL layout per 32, for a cheaper CPU dot; see iquant::iq3s_to_nib
    Iq3SNib,
    /// NVIDIA FP4: 64-value blocks of four unsigned E4M3 scales (one per 16) and 4-bit E2M1 codes
    Nvfp4,
    /// 64-value blocks, f16 scale, 2-bit codes worth (code - 1) * d: -1, 0, +1 (and +2, unused by ternary files)
    Q2_0,
    /// PrismML's ternary at group 128 (their llama.cpp fork's PTQ1_0): 28-byte blocks of 120 values five base-3
    /// digits per byte, 8 four per byte, then an f16 scale; a digit q is worth (q - 1) * d
    Ptq1_0,
    Other(u32),
}

impl GgmlType {
    fn from_id(id: u32) -> Self {
        match id {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            8 => GgmlType::Q8_0,
            10 => GgmlType::Q2K,
            11 => GgmlType::Q3K,
            12 => GgmlType::Q4K,
            13 => GgmlType::Q5K,
            14 => GgmlType::Q6K,
            30 => GgmlType::Bf16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            20 => GgmlType::Iq4Nl,
            16 => GgmlType::Iq2Xxs,
            17 => GgmlType::Iq2Xs,
            21 => GgmlType::Iq3S,
            22 => GgmlType::Iq2S,
            18 => GgmlType::Iq3Xxs,
            40 => GgmlType::Nvfp4,
            42 => GgmlType::Q2_0,
            143 => GgmlType::Ptq1_0,
            other => GgmlType::Other(other),
        }
    }

    /// (elements per block, bytes per block)
    pub fn block(self) -> Option<(usize, usize)> {
        match self {
            GgmlType::F32 => Some((1, 4)),
            GgmlType::F16 => Some((1, 2)),
            GgmlType::Q8_0 => Some((32, 34)),
            GgmlType::Q2K => Some((256, 84)),
            GgmlType::Q3K => Some((256, 110)),
            GgmlType::Q4K => Some((256, 144)),
            GgmlType::Q5K => Some((256, 176)),
            GgmlType::Q6K => Some((256, 210)),
            GgmlType::Bf16 => Some((1, 2)),
            GgmlType::Q4_0 => Some((32, 18)),
            GgmlType::Q4_1 => Some((32, 20)),
            GgmlType::Q5_0 => Some((32, 22)),
            GgmlType::Q5_1 => Some((32, 24)),
            GgmlType::Iq4Nl => Some((32, 18)),
            GgmlType::Iq2Xxs => Some((256, crate::iquant::IQ2_XXS_BYTES)),
            GgmlType::Iq2Xs => Some((256, crate::iquant::IQ2_XS_BYTES)),
            GgmlType::Iq2S => Some((256, crate::iquant::IQ2_S_BYTES)),
            GgmlType::Iq3S => Some((256, crate::iquant::IQ3_S_BYTES)),
            GgmlType::Iq3Xxs => Some((256, crate::iquant::IQ3_XXS_BYTES)),
            GgmlType::Iq3SNib => Some((256, crate::iquant::IQ3S_NIB_BYTES)),
            GgmlType::Nvfp4 => Some((64, 36)),
            GgmlType::Q2_0 => Some((64, 18)),
            GgmlType::Ptq1_0 => Some((128, 28)),
            GgmlType::Other(_) => None,
        }
    }

    pub fn name(self) -> String {
        match self {
            GgmlType::F32 => "F32".into(),
            GgmlType::F16 => "F16".into(),
            GgmlType::Q8_0 => "Q8_0".into(),
            GgmlType::Q2K => "Q2_K".into(),
            GgmlType::Q3K => "Q3_K".into(),
            GgmlType::Q4K => "Q4_K".into(),
            GgmlType::Q5K => "Q5_K".into(),
            GgmlType::Q6K => "Q6_K".into(),
            GgmlType::Bf16 => "BF16".into(),
            GgmlType::Q4_0 => "Q4_0".into(),
            GgmlType::Q4_1 => "Q4_1".into(),
            GgmlType::Q5_0 => "Q5_0".into(),
            GgmlType::Q5_1 => "Q5_1".into(),
            GgmlType::Iq4Nl => "IQ4_NL".into(),
            GgmlType::Iq2Xxs => "IQ2_XXS".into(),
            GgmlType::Iq2Xs => "IQ2_XS".into(),
            GgmlType::Iq2S => "IQ2_S".into(),
            GgmlType::Iq3S => "IQ3_S".into(),
            GgmlType::Iq3Xxs => "IQ3_XXS".into(),
            GgmlType::Iq3SNib => "IQ3_S (nibbles)".into(),
            GgmlType::Nvfp4 => "NVFP4".into(),
            GgmlType::Q2_0 => "Q2_0".into(),
            GgmlType::Ptq1_0 => "PTQ1_0".into(),
            GgmlType::Other(id) => format!("type#{id}"),
        }
    }

    /// K-quant formats (256-value super-blocks dotted against per-32 int8 activations).
    pub fn is_kquant(self) -> bool {
        matches!(self, GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
    }

    /// Formats with no fast dot product here: their rows are dequantised to f32 and dotted as floats.
    pub fn dequant_only(self) -> bool {
        matches!(self, GgmlType::Bf16 | GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Iq4Nl | GgmlType::Q2_0 | GgmlType::Ptq1_0 | GgmlType::Nvfp4) || self.is_iquant()
    }

    /// The grid-based i-quants (iquant.rs).
    pub fn is_iquant(self) -> bool {
        matches!(self, GgmlType::Iq2Xxs | GgmlType::Iq2Xs | GgmlType::Iq2S | GgmlType::Iq3S | GgmlType::Iq3Xxs | GgmlType::Iq3SNib)
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the contiguous (row) dimension.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// which file of a split model holds it (0: the first, or the only one)
    pub shard: usize,
    /// Absolute byte offset into its file (its shard).
    pub offset: usize,
    pub n_bytes: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

/// One file of a model: a whole GGUF, or one part of a split one (name-0000k-of-0000n.gguf).
pub struct Shard {
    pub mmap: Mmap,
    pub path: std::path::PathBuf,
}

pub struct Gguf {
    pub version: u32,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    /// the model's files, in order; a tensor's bytes are in shards[t.shard] (see `data`, `file_of`)
    shards: Vec<Shard>,
    /// the model's file (a split model's first part): its name, and where its LoRA and refusal direction sit.
    /// Not where every tensor is: read them with `data` or from `file_of`.
    pub path: std::path::PathBuf,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len()).ok_or_else(|| format!("unexpected end of file at byte {}", self.pos))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> { Ok(self.take(1)?[0]) }
    fn u16(&mut self) -> Result<u16, String> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(len)?).into_owned())
    }

    fn value(&mut self, ty: u32) -> Result<Value, String> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let n = self.u64()? as usize;
                let mut items = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    items.push(self.value(elem_ty)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            other => return Err(format!("unknown metadata value type {other}")),
        })
    }
}

/// One file's header, metadata and tensor table; offsets made absolute within that file.
fn parse(mmap: &Mmap, path: &Path, shard: usize) -> Result<(u32, BTreeMap<String, Value>, Vec<TensorInfo>), String> {
    let mut r = Reader { buf: mmap, pos: 0 };
    if r.u32()? != MAGIC {
        return Err(format!("{} is not a GGUF file", path.display()));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let n_tensors = r.u64()? as usize;
    let n_kv = r.u64()? as usize;

    let mut metadata = BTreeMap::new();
    for _ in 0..n_kv {
        let key = r.string()?;
        let ty = r.u32()?;
        let value = r.value(ty)?;
        metadata.insert(key, value);
    }

    let mut raw = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let n_dims = r.u32()? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(r.u64()?);
        }
        let ty = GgmlType::from_id(r.u32()?);
        let rel = r.u64()?;
        raw.push((name, dims, ty, rel));
    }

    let alignment = metadata.get("general.alignment").and_then(Value::as_u64).unwrap_or(DEFAULT_ALIGNMENT);
    let data_start = (r.pos as u64).div_ceil(alignment) * alignment;

    let mut tensors = Vec::with_capacity(n_tensors);
    for (name, dims, ty, rel) in raw {
        let n: u64 = dims.iter().product();
        let n_bytes = match ty.block() {
            Some((per_block, bytes)) => (n as usize / per_block) * bytes,
            None => 0, // unknown type: size unknown, only rejected if the model actually uses it
        };
        let offset = (data_start + rel) as usize;
        if ty.block().is_some() && offset + n_bytes > mmap.len() {
            return Err(format!("tensor {name} runs past the end of {}", path.display()));
        }
        tensors.push(TensorInfo { name, dims, ty, shard, offset, n_bytes });
    }
    Ok((version, metadata, tensors))
}

fn map(path: &Path) -> Result<Mmap, String> {
    let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    // SAFETY: the model file is treated as read-only for the lifetime of the map.
    unsafe { Mmap::map(&file) }.map_err(|e| format!("cannot map {}: {e}", path.display()))
}

/// A split model's part names: for ".../name-00001-of-00003.gguf", the paths of all three (None: not split).
pub fn split_parts(path: &Path) -> Option<Vec<std::path::PathBuf>> {
    let file = path.file_name()?.to_str()?;
    let stem = file.strip_suffix(".gguf").or_else(|| file.strip_suffix(".GGUF"))?;
    let (head, total) = stem.rsplit_once("-of-")?;
    let (base, _index) = head.rsplit_once('-')?;
    let (width, n) = (total.len(), total.parse::<usize>().ok()?);
    if n < 2 || !total.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let dir = path.parent()?;
    Some((1..=n).map(|k| dir.join(format!("{base}-{k:0width$}-of-{total}.gguf"))).collect())
}

impl Gguf {
    /// Opens a model: one GGUF file, or a split one from any of its parts (all must sit together).
    pub fn open(path: &Path) -> Result<Gguf, String> {
        let first = split_parts(path).map(|p| p[0].clone()).unwrap_or_else(|| path.to_path_buf());
        let mmap = map(&first)?;
        let (version, metadata, mut tensors) = parse(&mmap, &first, 0)?;
        let mut shards = vec![Shard { mmap, path: first.clone() }];
        let count = metadata.get("split.count").and_then(Value::as_u64).unwrap_or(1) as usize;
        if count > 1 {
            let parts = split_parts(&first).filter(|p| p.len() == count).ok_or_else(|| format!("{} is part of a model split in {count} files, but its name does not say where the others are", first.display()))?;
            for (k, part) in parts.iter().enumerate().skip(1) {
                let m = map(part).map_err(|e| format!("{e} (part {} of {count} of this model)", k + 1))?;
                let (_, meta, ts) = parse(&m, part, k)?;
                if meta.get("split.no").and_then(Value::as_u64) != Some(k as u64) {
                    return Err(format!("{} is not part {} of {}", part.display(), k + 1, first.display()));
                }
                tensors.extend(ts);
                shards.push(Shard { mmap: m, path: part.clone() });
            }
            let want = metadata.get("split.tensors.count").and_then(Value::as_u64).unwrap_or(tensors.len() as u64) as usize;
            if tensors.len() != want {
                return Err(format!("the {count} parts hold {} tensors, the first says {want}", tensors.len()));
            }
        }
        Ok(Gguf { version, metadata, tensors, shards, path: first })
    }

    /// A tensor's bytes, from whichever file holds it.
    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        &self.shards[t.shard].mmap[t.offset..t.offset + t.n_bytes]
    }

    /// The file that holds a tensor (its `offset` is within it), for reading it without the map.
    pub fn file_of(&self, t: &TensorInfo) -> &Path {
        &self.shards[t.shard].path
    }

    /// The model's files with their maps, in order.
    pub fn shards(&self) -> &[Shard] {
        &self.shards
    }

    /// Bytes of all the model's files.
    pub fn file_bytes(&self) -> usize {
        self.shards.iter().map(|s| s.mmap.len()).sum()
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}
