//! Xbox pipeline state Blob B decoder (render-target formats, DSV format, sample count,
//! primitive topology type, and vertex input layout), matching `runtime/src/native_pso.h`.

const STATE_B_HEADER: usize = 0x50;
const MAX_INPUT_ELEMENTS: u32 = 32;
const MAX_SEMANTIC_NAME: usize = 256;

/// One vertex input element decoded from Xbox native PSO state Blob B.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlobBInputElement {
    pub name: String,
    pub semantic_index: u32,
    pub dxgi_format: u32,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    pub classification: u32,
    pub step_rate: u32,
}

/// Decoded fixed-function render-target, depth-stencil, topology, MSAA, and vertex-input
/// state from Xbox native PSO state Blob B (`pipeline_blob` in slot 57).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlobBState {
    pub rtv_formats: [u8; 8],
    pub sample_mask: u32,
    pub dsv_format: u8,
    pub rt_count: u8,
    pub topology_type: u8,
    pub sample_count: u8,
    pub elements: Vec<BlobBInputElement>,
}

fn read_u32(data: &[u8], off: usize) -> Option<u32> {
    let slice = data.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Decodes Xbox native PSO state Blob B (`pipeline_blob`).
///
/// Returns `None` if `blob` is shorter than the `0x50`-byte header, declares `rt_count > 8`,
/// `topology_type > 4`, `element_count > 32`, or contains a truncated/malformed semantic name.
pub fn decode_blob_b(blob: &[u8]) -> Option<BlobBState> {
    if blob.len() < STATE_B_HEADER {
        return None;
    }
    let mut rtv_formats = [0u8; 8];
    rtv_formats.copy_from_slice(&blob[0x10..0x18]);
    let sample_mask = read_u32(blob, 0x1C)?;
    let dsv_format = blob[0x24];
    let rt_count = blob[0x25];
    let topology_type = blob[0x26] & 0x0F;
    let sample_count = if blob[0x28] == 0 { 1 } else { blob[0x28] };
    if rt_count > 8 || topology_type > 4 {
        return None;
    }

    let count = read_u32(blob, 0x4C)?;
    if count > MAX_INPUT_ELEMENTS {
        return None;
    }

    let mut elements = Vec::with_capacity(count as usize);
    let mut at = STATE_B_HEADER;
    for _ in 0..count {
        let len = read_u32(blob, at)? as usize;
        at = at.checked_add(4)?;
        if !(2..=MAX_SEMANTIC_NAME).contains(&len) {
            return None;
        }
        let name_end = at.checked_add(len)?;
        let fields_end = name_end.checked_add(24)?;
        if fields_end > blob.len() {
            return None;
        }
        let name_bytes = &blob[at..name_end];
        if name_bytes[len - 1] != 0 || name_bytes[..len - 1].contains(&0) {
            return None;
        }
        let name = std::str::from_utf8(&name_bytes[..len - 1]).ok()?.to_owned();
        at = name_end;
        elements.push(BlobBInputElement {
            name,
            semantic_index: read_u32(blob, at)?,
            dxgi_format: read_u32(blob, at + 4)?,
            input_slot: read_u32(blob, at + 8)?,
            aligned_byte_offset: read_u32(blob, at + 12)?,
            classification: read_u32(blob, at + 16)?,
            step_rate: read_u32(blob, at + 20)?,
        });
        at = fields_end;
    }

    Some(BlobBState {
        rtv_formats,
        sample_mask,
        dsv_format,
        rt_count,
        topology_type,
        sample_count,
        elements,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_blob_b_header_and_elements() {
        let mut blob = vec![0u8; STATE_B_HEADER];
        blob[0x10] = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
        blob[0x1C..0x20].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        blob[0x24] = 40; // DXGI_FORMAT_D32_FLOAT
        blob[0x25] = 1; // rt_count
        blob[0x26] = 3; // TRIANGLE
        blob[0x28] = 1; // sample_count
        blob[0x4C..0x50].copy_from_slice(&1u32.to_le_bytes());

        let name = b"POSITION\0";
        blob.extend_from_slice(&(name.len() as u32).to_le_bytes());
        blob.extend_from_slice(name);
        blob.extend_from_slice(&0u32.to_le_bytes()); // semantic_index
        blob.extend_from_slice(&6u32.to_le_bytes()); // R32G32B32_FLOAT
        blob.extend_from_slice(&0u32.to_le_bytes()); // input_slot
        blob.extend_from_slice(&0u32.to_le_bytes()); // aligned_byte_offset
        blob.extend_from_slice(&0u32.to_le_bytes()); // per-vertex
        blob.extend_from_slice(&0u32.to_le_bytes()); // step_rate

        let st = decode_blob_b(&blob).expect("valid blob B");
        assert_eq!(st.rt_count, 1);
        assert_eq!(st.rtv_formats[0], 28);
        assert_eq!(st.dsv_format, 40);
        assert_eq!(st.topology_type, 3);
        assert_eq!(st.sample_count, 1);
        assert_eq!(st.elements.len(), 1);
        assert_eq!(st.elements[0].name, "POSITION");
        assert_eq!(st.elements[0].dxgi_format, 6);
    }

    #[test]
    fn decode_blob_b_rejects_malformed() {
        assert!(decode_blob_b(&[0u8; 16]).is_none());
        let mut bad_rt = vec![0u8; STATE_B_HEADER];
        bad_rt[0x25] = 9;
        assert!(decode_blob_b(&bad_rt).is_none());
    }
}
