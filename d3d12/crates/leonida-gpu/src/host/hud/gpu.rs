//! The panel on the presenting thread: one atomic load while it is hidden
//! (the mode); shown, a new picture (twice a second at most, and once more
//! for a new mode) is copied from the upload the panel's thread painted into
//! the texture, and every frame the texture is laid over the swap chain's
//! buffer in one blended quad (premultiplied alpha, the trainer menu's
//! pipeline). Nothing is made or waited for here: what the card needs comes
//! ready from the panel's thread (`super::made`), and the newest picture is
//! taken with a `try_lock` (busy: next frame).
//!
//! An upload taken is marked so until the submission that copies it is sent
//! ([`Draw::sent`]), then with that submission's number: the panel's thread
//! writes it again only once that submission has finished. What a new size
//! or format replaces goes to the host's retirement (`retire`, which takes
//! its lock and keeps it in a list): dropped once the submissions running
//! then have finished.

use std::sync::atomic::Ordering::Acquire;
use std::sync::{Arc, TryLockError};
use std::time::Instant;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::super::{Host, HostList, transition};
use super::made::Prepared;
use super::{Mode, Size, layout, paint, state};

/// What a present does for the panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Work {
    Nothing,
    /// Draws the picture it has.
    Draw,
    /// Takes the newest picture first.
    Take,
}

/// The work of a present with the panel shown, with or without a picture,
/// the newest picture's number against the one taken.
pub(super) fn work(has_picture: bool, newest: u64, taken: u64) -> Work {
    if newest != taken {
        Work::Take
    } else if has_picture {
        Work::Draw
    } else {
        Work::Nothing
    }
}

/// The part of the upload copied into the texture: the painted box alone
/// (the texture holds the largest box; the quad is the box's size, so a
/// smaller box leaves nothing of a larger one on screen).
pub(super) fn copy_box((width, height): Size) -> D3D12_BOX {
    D3D12_BOX {
        left: 0,
        top: 0,
        front: 0,
        right: width,
        bottom: height,
        back: 1,
    }
}

/// The panel of a presenter.
pub(crate) struct Draw {
    /// What was last told of the picture, target, format and window.
    seen: (Size, Size, u32, usize),
    /// The picture's number taken, what it is drawn with, its upload and its
    /// box's size (the part of the texture copied and drawn).
    taken: u64,
    prepared: Option<Arc<Prepared>>,
    upload: usize,
    size: Size,
    /// The upload taken and not copied yet, with its mark before.
    pending: Option<(usize, u64)>,
    /// The upload the list being recorded copies, until it is sent.
    copying: Option<usize>,
    /// The texture is in the copy-destination state (else pixel-shader resource).
    writable: bool,
}

impl Draw {
    pub(crate) fn new() -> Draw {
        // The start is read here, once: a present then loads the mode alone.
        let _ = super::mode();
        Draw {
            seen: ((0, 0), (0, 0), 0, 0),
            taken: 0,
            prepared: None,
            upload: 0,
            size: (0, 0),
            pending: None,
            copying: None,
            writable: true,
        }
    }

    /// Records the panel onto `back` (a buffer of the swap chain, `target`
    /// big, in `format`, in the copy-destination state and left in it);
    /// `picture` is the presented picture's size, `window` the window shown.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        target: Size,
        format: DXGI_FORMAT,
        picture: Size,
        window: usize,
    ) {
        // (Hidden, the one atomic load; the clock is read only when shown.)
        if super::mode() == Mode::Hidden {
            return;
        }
        let began = Instant::now();
        if state::presented(&mut self.seen, (picture, target, format.0 as u32, window)) {
            // (The panel's thread paints as soon as it knows the size.)
            paint::wake();
        }
        let newest = paint::VERSION.load(Acquire);
        let mut todo = work(self.has_picture(), newest, self.taken);
        if todo == Work::Take {
            self.take(newest);
            todo = if self.has_picture() {
                Work::Draw
            } else {
                Work::Nothing
            };
        }
        let prepared = self.prepared.take();
        if let Some(p) = &prepared
            && todo == Work::Draw
            && p.pipeline.format == format
        {
            // Not the title's: the frame recorder leaves it out.
            let _ours = crate::replay::record::unrecorded();
            // SAFETY: an open list in the copy-destination state for `back`; live objects.
            unsafe { self.record(host, &list.list, back, target, p) };
        }
        self.prepared = prepared;
        paint::spent(began.elapsed());
    }

    /// The list [`Draw::draw`] recorded into was sent: as submission `flown`,
    /// or, with `flown` 0, run with a wait (`Host::execute`) or not run at
    /// all. The upload it copied is marked with `flown`, or with the newest
    /// submission begun when `flown` is 0 (the list's own, finished, or one
    /// after it): the panel's thread writes it again once the host's finished
    /// submissions reach that mark. Nothing copied, nothing marked.
    pub(crate) fn sent(&mut self, flown: u64) {
        if let (Some(i), Some(p)) = (self.copying.take(), &self.prepared) {
            let number = if flown != 0 {
                flown
            } else {
                super::super::submissions().0
            };
            p.copied(i, number);
        }
    }

    fn has_picture(&self) -> bool {
        self.prepared.is_some() && self.size.1 > 0
    }

    /// Takes the newest picture, if its lock is free now (else next frame).
    fn take(&mut self, newest: u64) {
        let ready = match paint::READY.try_lock() {
            Ok(ready) => ready,
            Err(TryLockError::WouldBlock) => return,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
        };
        self.taken = newest;
        // An upload taken before and never copied goes back as it was.
        if let (Some((i, mark)), Some(p)) = (self.pending.take(), &self.prepared) {
            p.untake(i, mark);
        }
        let Some(ready) = ready.as_ref() else {
            self.size = (0, 0);
            return;
        };
        if self
            .prepared
            .as_ref()
            .is_none_or(|p| !Arc::ptr_eq(p, &ready.prepared))
        {
            if let Some(old) = self.prepared.replace(ready.prepared.clone()) {
                // (Lists in the air may still use the old texture.)
                super::super::retire(old);
            }
            self.writable = true;
        }
        self.pending = Some((ready.upload, ready.prepared.take(ready.upload)));
        (self.upload, self.size) = (ready.upload, ready.size);
    }

    /// # Safety
    /// `list` is open, `back` in the copy-destination state.
    unsafe fn record(
        &mut self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        target: Size,
        p: &Prepared,
    ) {
        // SAFETY: as the caller says; the upload was written before its number was raised.
        unsafe {
            if let Some((i, _)) = self.pending.take() {
                self.copy(list, p, i);
                self.copying = Some(i);
            }
            let to_target = transition(
                back,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            );
            let to_read = transition(
                &p.texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            );
            let before = [to_target, to_read];
            list.ResourceBarrier(&before[..1 + usize::from(self.writable)]);
            self.writable = false;
            self.quad(host, list, back, target, p);
            list.ResourceBarrier(&[transition(
                back,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
        }
    }

    /// The texture's box laid over `back` (a render target now) in one quad.
    ///
    /// # Safety
    /// `list` is open, `back` in the render-target state.
    unsafe fn quad(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        target: Size,
        p: &Prepared,
    ) {
        let (width, height) = target;
        let margin = (layout::MARGIN * p.dots.0) as f32;
        let constants: [f32; 8] = [
            width as f32,
            height as f32,
            margin,
            margin,
            self.size.0 as f32,
            self.size.1 as f32,
            -1.0,
            -1.0,
        ];
        let viewport = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: width as f32,
            Height: height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        // SAFETY: as the caller says; live objects of `p`.
        unsafe {
            list.SetGraphicsRootSignature(&p.pipeline.root);
            list.SetPipelineState(&p.pipeline.pso);
            list.SetDescriptorHeaps(&[Some(p.view.clone())]);
            list.SetGraphicsRootDescriptorTable(1, p.view.GetGPUDescriptorHandleForHeapStart());
            list.SetGraphicsRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
            list.RSSetViewports(&[viewport]);
            list.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: width as i32,
                bottom: height as i32,
            }]);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            list.OMSetRenderTargets(1, Some(&host.rtv(Some(back), None)), false, None);
            list.DrawInstanced(4, 1, 0, 0);
        }
    }

    /// Upload `i`, into the texture (left in the copy-destination state).
    ///
    /// # Safety
    /// `list` is open.
    unsafe fn copy(&mut self, list: &ID3D12GraphicsCommandList, p: &Prepared, i: usize) {
        let (buffer, _) = &p.uploads[i];
        // SAFETY: as the caller says; live resources of `p`, kept until retired.
        unsafe {
            if !self.writable {
                list.ResourceBarrier(&[transition(
                    &p.texture,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
            }
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: p.size.0,
                            Height: p.size.1,
                            Depth: 1,
                            RowPitch: p.pitch,
                        },
                    },
                },
            };
            let into = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&p.texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            list.CopyTextureRegion(&into, 0, 0, 0, &from, Some(&copy_box(self.size)));
        }
        self.writable = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shown: a new picture is taken, the last one drawn; nothing painted
    /// (or what was painted forgotten), nothing drawn.
    #[test]
    fn shown_a_new_picture_is_taken_and_the_last_one_drawn() {
        assert_eq!(work(false, 1, 0), Work::Take);
        assert_eq!(work(true, 7, 6), Work::Take);
        assert_eq!(work(true, 7, 7), Work::Draw);
        assert_eq!(work(false, 7, 7), Work::Nothing);
    }

    /// Only the painted box is copied: its width and height, from the corner.
    #[test]
    fn only_the_painted_box_is_copied() {
        let b = copy_box((600, 200));
        assert_eq!(
            (b.left, b.top, b.front, b.right, b.bottom, b.back),
            (0, 0, 0, 600, 200, 1)
        );
    }
}
