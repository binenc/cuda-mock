//! NVIDIA fatbinary container parsing: locate the PTX text entry.
//!
//! Layout (verified empirically against CUDA 12.4 nvcc output):
//!   container: u32 magic 0xBA55ED50, u16 version, u16 header_size,
//!              u64 payload_size, then entries.
//!   entry:     u16 kind (1=PTX, 2=ELF), u16 version, u32 header_size,
//!              u64 payload_size, ..., u32 flags at offset 0x28
//!              (bit 0x2000 = LZ4-compressed payload).
//! The `__cudaRegisterFatBinary` argument is a `__fatBinC_Wrapper_t`
//! (magic 0x466243B1) whose third field points at the container.

pub const FATBIN_MAGIC: u32 = 0xBA55_ED50;
pub const WRAPPER_MAGIC: u32 = 0x4662_43B1;
const KIND_PTX: u16 = 1;
const FLAG_COMPRESSED: u32 = 0x2000;

/// Raw LZ4 block decompression (the format fatbinary uses for PTX payloads).
/// Bounds-checked; returns Err on malformed input rather than panicking.
fn lz4_block_decompress(src: &[u8], expected_size: usize) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::with_capacity(expected_size);
    let mut i = 0usize;
    let bad = |what: &str| format!("malformed LZ4 block ({})", what);
    while i < src.len() {
        let token = src[i];
        i += 1;
        // Literal run.
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                let b = *src.get(i).ok_or_else(|| bad("literal length"))?;
                i += 1;
                lit_len += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        if i + lit_len > src.len() {
            return Err(bad("literal overrun"));
        }
        out.extend_from_slice(&src[i..i + lit_len]);
        i += lit_len;
        if i >= src.len() {
            break; // last sequence carries only literals
        }
        // Match copy.
        let off = u16::from_le_bytes([
            *src.get(i).ok_or_else(|| bad("offset"))?,
            *src.get(i + 1).ok_or_else(|| bad("offset"))?,
        ]) as usize;
        i += 2;
        if off == 0 || off > out.len() {
            return Err(bad("offset out of range"));
        }
        let mut match_len = (token & 0x0f) as usize;
        if match_len == 15 {
            loop {
                let b = *src.get(i).ok_or_else(|| bad("match length"))?;
                i += 1;
                match_len += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        match_len += 4;
        // Byte-by-byte to support overlapping matches (RLE-style).
        let start = out.len() - off;
        for k in 0..match_len {
            let b = out[start + k];
            out.push(b);
        }
    }
    Ok(out)
}

unsafe fn read_u16(p: *const u8) -> u16 {
    (p as *const u16).read_unaligned()
}
unsafe fn read_u32(p: *const u8) -> u32 {
    (p as *const u32).read_unaligned()
}
unsafe fn read_u64(p: *const u8) -> u64 {
    (p as *const u64).read_unaligned()
}

/// Extract PTX text from a fatbinary (or a `__fatBinC_Wrapper_t` pointing at
/// one). Returns the last PTX entry found (the highest-arch one when several
/// are embedded).
///
/// # Safety
/// `blob` must point at a fatbinary registered with the CUDA runtime in this
/// process; sizes are trusted from its header.
pub unsafe fn extract_ptx(blob: *const u8) -> Result<String, String> {
    if blob.is_null() {
        return Err("null fatbinary pointer".into());
    }
    let mut base = blob;
    if read_u32(base) == WRAPPER_MAGIC {
        // __fatBinC_Wrapper_t: i32 magic, i32 version, const u64* data, ...
        let data = (base.add(8) as *const *const u8).read_unaligned();
        if data.is_null() {
            return Err("fatbin wrapper has null data pointer".into());
        }
        base = data;
    }
    if read_u32(base) != FATBIN_MAGIC {
        return Err(format!("bad fatbinary magic 0x{:08x}", read_u32(base)));
    }
    let header_size = read_u16(base.add(6)) as usize;
    let payload_size = read_u64(base.add(8)) as usize;

    let mut off = header_size;
    let end = header_size + payload_size;
    let mut ptx: Option<String> = None;
    let mut saw_compressed_ptx = false;

    while off + 16 <= end {
        let entry = base.add(off);
        let kind = read_u16(entry);
        let entry_header = read_u32(entry.add(4)) as usize;
        let entry_payload = read_u64(entry.add(8)) as usize;
        if entry_header < 16 || entry_payload == 0 && kind == 0 {
            break; // malformed; stop rather than loop forever
        }
        if kind == KIND_PTX {
            let flags = if entry_header >= 0x2c { read_u32(entry.add(0x28)) } else { 0 };
            if flags & FLAG_COMPRESSED != 0 {
                // Compressed entry: compressed size at +0x10, uncompressed
                // size at +0x38 (layout verified against CUDA 12.4 output).
                if entry_header >= 0x3c {
                    let comp_size = read_u32(entry.add(0x10)) as usize;
                    let uncomp_size = read_u32(entry.add(0x38)) as usize;
                    let comp = std::slice::from_raw_parts(
                        entry.add(entry_header),
                        comp_size.min(entry_payload),
                    );
                    match lz4_block_decompress(comp, uncomp_size) {
                        Ok(data) => {
                            let trimmed = match data.iter().rposition(|&b| b != 0) {
                                Some(last) => &data[..=last],
                                None => &data[..0],
                            };
                            ptx = Some(String::from_utf8_lossy(trimmed).into_owned());
                        }
                        Err(_) => saw_compressed_ptx = true,
                    }
                } else {
                    saw_compressed_ptx = true;
                }
            } else {
                let payload = std::slice::from_raw_parts(entry.add(entry_header), entry_payload);
                let trimmed = match payload.iter().rposition(|&b| b != 0) {
                    Some(last) => &payload[..=last],
                    None => &payload[..0],
                };
                ptx = Some(String::from_utf8_lossy(trimmed).into_owned());
            }
        }
        off += entry_header + entry_payload;
    }

    match (ptx, saw_compressed_ptx) {
        (Some(text), _) => Ok(text),
        (None, true) => Err(
            "fatbinary PTX is compressed in an unrecognized way; rebuild with \
             `nvcc --no-compress` (the appliance nvcc wrapper adds this automatically)"
                .into(),
        ),
        (None, false) => Err("no PTX entry in fatbinary (compiled without PTX?)".into()),
    }
}
