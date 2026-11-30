//! What the card needs to show the panel, made by the panel's thread (never
//! by the presenting one): the trainer menu's pipeline for the buffer's
//! format, a texture the size of the largest box with its view, and
//! [`UPLOADS`] upload buffers the panel's thread paints into in turn.
//!
//! An upload is written only once the copy that last read it has run: the
//! presenting thread marks an upload taken ([`Prepared::take`]) and, once
//! the submission that copies it is sent, marks it with that submission's
//! number ([`Prepared::copied`]); the panel's thread writes it again only
//! when the host's finished submissions have reached that number
//! ([`free`], `crate::host::submissions`).

use std::sync::atomic::{AtomicU64, Ordering::Acquire, Ordering::Release};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::super::trainer::{Pipeline, pipeline, upload};
use super::Size;
use super::layout;

/// Upload buffers written in turn.
pub(super) const UPLOADS: usize = 4;
/// An upload's mark while the presenting thread holds it, not copied yet.
pub(super) const TAKEN: u64 = u64::MAX;
/// The texture's format (the painter's pixels: premultiplied RGBA, 8 bits).
const PIXELS: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;

/// What the presenting thread draws a picture with.
pub(super) struct Prepared {
    pub(super) pipeline: Pipeline,
    pub(super) texture: ID3D12Resource,
    pub(super) view: ID3D12DescriptorHeap,
    /// The texture's size (the largest box with [`Prepared::dots`]) and the
    /// uploads' row pitch.
    pub(super) size: Size,
    pub(super) pitch: u32,
    pub(super) uploads: Vec<(ID3D12Resource, *mut u8)>,
    /// Of each upload: the submission that copied it last ([`TAKEN`]: held,
    /// not copied yet; 0: never).
    marks: [AtomicU64; UPLOADS],
    /// The dots it was made for (body, large): the box is drawn [`layout::MARGIN`]
    /// body dots from the picture's corner.
    pub(super) dots: (u32, u32),
}

// SAFETY: free-threaded D3D12 objects; an upload's memory is written by the
// panel's thread alone, and only once the copy that read it has run.
unsafe impl Send for Prepared {}
// SAFETY: as above; the presenting thread only reads the objects.
unsafe impl Sync for Prepared {}

/// Whether an upload marked `mark` may be written, `finished` being the
/// newest submission all before which have finished.
pub(super) fn free(mark: u64, finished: u64) -> bool {
    mark != TAKEN && mark <= finished
}

impl Prepared {
    pub(super) fn fits(&self, dots: (u32, u32), format: DXGI_FORMAT) -> bool {
        self.dots == dots && self.pipeline.format == format
    }

    /// Whether upload `i` may be written now.
    pub(super) fn writable(&self, i: usize) -> bool {
        free(self.marks[i].load(Acquire), crate::host::submissions().1)
    }

    /// The presenting thread takes upload `i`: its mark until copied (give
    /// it back with [`Prepared::untake`] if it never is).
    pub(super) fn take(&self, i: usize) -> u64 {
        self.marks[i].swap(TAKEN, Acquire)
    }

    pub(super) fn untake(&self, i: usize, mark: u64) {
        self.marks[i].store(mark, Release);
    }

    /// Upload `i` was copied by submission `number`.
    pub(super) fn copied(&self, i: usize, number: u64) {
        self.marks[i].store(number, Release);
    }
}

/// What a picture drawn with these dots in `format` needs on the card.
pub(super) fn prepare(dots: (u32, u32), format: DXGI_FORMAT) -> Result<Prepared, String> {
    let host = super::super::host().ok_or("no host device")?;
    let device = &host.device;
    let size = layout::largest_at(dots);
    let pipeline = pipeline(device, format)
        .map_err(|e| format!("no pipeline for format {}: {e}", format.0))?;
    let (texture, view) = texture(device, size)?;
    let pitch = (size.0 * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let bytes = u64::from(pitch) * u64::from(size.1);
    let uploads = (0..UPLOADS)
        .map(|_| upload(device, bytes))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| format!("no upload buffers of {bytes} bytes"))?;
    let marks = [const { AtomicU64::new(0) }; UPLOADS];
    Ok(Prepared {
        pipeline,
        texture,
        view,
        size,
        pitch,
        uploads,
        marks,
        dots,
    })
}

/// A texture of `size`, in the copy-destination state, and a heap of its one view.
fn texture(
    device: &ID3D12Device,
    (width, height): Size,
) -> Result<(ID3D12Resource, ID3D12DescriptorHeap), String> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: PIXELS,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture, a heap of one view and that view.
    unsafe {
        let state = D3D12_RESOURCE_STATE_COPY_DEST;
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut texture,
            )
            .map_err(|e| format!("no texture of {width}x{height}: {e}"))?;
        let texture = texture.ok_or("no texture")?;
        let view: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(|e| format!("no view heap: {e}"))?;
        device.CreateShaderResourceView(&texture, None, view.GetCPUDescriptorHandleForHeapStart());
        Ok((texture, view))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An upload is written again only once the copy that read it has run.
    #[test]
    fn an_upload_is_free_once_its_copy_has_run() {
        assert!(free(0, 0), "never copied");
        assert!(
            !free(TAKEN, u64::MAX),
            "held by the presenting thread, not copied yet"
        );
        assert!(!free(41, 40), "its copy has not run");
        assert!(free(41, 41));
        assert!(free(41, 99));
    }
}
