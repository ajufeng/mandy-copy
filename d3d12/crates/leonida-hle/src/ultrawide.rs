//! UI state and checked viewport adjustments for the retail widescreen layout.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use leonida_gpu::HudState;
use leonida_loader::callhook::{self, Regs};
use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
const USER_PAUSE: usize = 0x0abb_e2e0;
const MENU_PAUSE: usize = 0x0abb_e2e1;
const EXTRA_PAUSE: usize = 0x0745_3ed0;
const LOADING_MOVIE_READY: usize = 0x074e_0073;
const LOADING_VIEWPORT_CALL: usize = 0x0404_21ab;
const SET_MOVIE_VIEWPORT: usize = 0x013c_ba40;
const LOADING_CANVAS_WIDTH: u32 = 3840;
static LOADING_LAYOUT_WIDTH: AtomicU32 = AtomicU32::new(LOADING_CANVAS_WIDTH);
const UI_MODAL_MGR: usize = 0x09e2_4df8;
const LOCAL_PLAYER: usize = 0x0ab5_6e38;
const UI_HUD_MGR: usize = 0x0999_abd8;
const HUD_STD_STATE_VFN: usize = 0x04df_8430;
const HUD_QUICK_SELECT: u32 = 0x2c79_0e9c;
const HUD_PAUSE_MENU: u32 = 0x01c4_6ad2;
const HUD_SHOP_MENU: u32 = 0x4ce0_2008;
static LAST_MAP_CURSOR: Mutex<Option<Instant>> = Mutex::new(None);

fn read<const N: usize>(base: usize, offset: usize) -> Option<[u8; N]> {
    let at = base.checked_add(offset)?;
    let mut bytes = [0; N];
    // SAFETY: Windows checks the source mapping and copies at most N bytes.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            at as *const _,
            bytes.as_mut_ptr().cast(),
            N,
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(bytes)
}

fn pointer(base: usize, offset: usize) -> Option<usize> {
    let address = usize::from_le_bytes(read(base, offset)?);
    (address >= 0x1_0000 && (address >> 47) == 0 && address.is_multiple_of(4)).then_some(address)
}

fn active_component(base: usize, hash: u32, transitions: bool) -> Option<bool> {
    let manager = pointer(base, UI_HUD_MGR)?;
    let entries = pointer(manager, 0x20)?;
    let count = usize::from(u16::from_le_bytes(read(manager, 0x28)?));
    if !(1..=4096).contains(&count) {
        return None;
    }
    let mut lo = 0;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = entries.checked_add(mid * 16)?;
        match u32::from_le_bytes(read(entry, 0)?).cmp(&hash) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                let component = pointer(entry, 8)?;
                let vtable = pointer(component, 0)?;
                if pointer(vtable, 0x28)? != base + HUD_STD_STATE_VFN {
                    return Some(false);
                }
                let [state] = read(component, 0x3a)?;
                if transitions {
                    return Some(matches!(state, 2 | 3));
                }
                let flags = u32::from_le_bytes(read(component, 0x34)?);
                return Some(
                    state == 2
                        && read(component, 0x38)? == [0, 0]
                        && (flags & 2 != 0 || flags & 1 == 0),
                );
            }
        }
    }
    Some(false)
}

fn title_hud_state() -> HudState {
    let Some(base) = crate::runtime::main_image() else {
        return HudState::OtherMenu;
    };
    if read(base, LOCAL_PLAYER) == Some([0; 8]) {
        return HudState::Startup;
    }
    if read(base, UI_FRONTEND_ACTIVE) != Some([0]) {
        return HudState::OtherMenu;
    }
    if active_component(base, HUD_PAUSE_MENU, true) == Some(true)
        || LAST_MAP_CURSOR
            .lock()
            .is_ok_and(|last| last.is_some_and(|at| at.elapsed() < Duration::from_millis(250)))
    {
        return HudState::Pause;
    }
    if active_component(base, HUD_SHOP_MENU, false) == Some(true) {
        return HudState::OtherMenu;
    }
    if active_component(base, HUD_QUICK_SELECT, false) == Some(true) {
        return HudState::Gameplay;
    }
    if read(base, EXTRA_PAUSE) != Some([0; 4])
        || pointer(base, UI_MODAL_MGR).is_some_and(|modal| read(modal, 0x14) != Some([0; 4]))
    {
        return HudState::OtherMenu;
    }
    if read(base, USER_PAUSE) == Some([0]) && read(base, MENU_PAUSE) == Some([0]) {
        HudState::Gameplay
    } else {
        HudState::Pause
    }
}

fn loading_ui_active() -> bool {
    let Some(base) = crate::runtime::main_image() else {
        return false;
    };
    let phase = read(base, EXTRA_PAUSE).map(u32::from_le_bytes);
    phase == Some(3)
        || (phase == Some(2) && read(base, LOADING_MOVIE_READY).is_some_and(|[ready]| ready != 0))
}

const MAP_CENTERED_WIDTH: u32 = 3840;
const MAP_CURSOR_PIXELS_CALL: usize = 0x0232_46fc;
const MAP_CURSOR_PIXELS: usize = 0x0232_4770;
const MAP_SNAP_CALL: usize = 0x0232_3009;
const MAP_SNAP_TARGET: usize = 0x0232_4d50;
const MAP_CURSOR_RAY: [(usize, usize); 4] = [
    (0x0232_4f38, 0x02a7_eb60), // Destination.
    (0x0232_3a05, 0x0232_41d0), // Pin selection.
    (0x0232_4198, 0x022d_a890), // Interior selection.
    (0x0232_4757, 0x02a7_ebe0), // Region selection cursor cache.
];
const MAP_ZOOM_CURSOR_READ: usize = 0x0232_4356;
static MAP_LAYOUT_WIDTH: AtomicU32 = AtomicU32::new(MAP_CENTERED_WIDTH);

fn map_cursor_gutter(layout_width: u32) -> f32 {
    layout_width.saturating_sub(MAP_CENTERED_WIDTH) as f32 * 0.5
}

unsafe extern "C" fn map_cursor_before(regs: *mut Regs) {
    let width = MAP_LAYOUT_WIDTH.load(Ordering::Relaxed);
    if let Ok(mut last) = LAST_MAP_CURSOR.lock() {
        *last = Some(Instant::now());
    }
    // SAFETY: r8 points to the stack copy of the normalized cursor used for the widget.
    unsafe {
        let x = (*regs).r8 as *mut f32;
        *x -= map_cursor_gutter(width) / width as f32;
    }
}

unsafe extern "C" fn map_cursor_ray_before(regs: *mut Regs) {
    // SAFETY: these sites put a writable copy of the widget position in rdx.
    unsafe {
        let x = (*regs).rdx as *mut f32;
        *x += map_cursor_gutter(MAP_LAYOUT_WIDTH.load(Ordering::Relaxed));
    }
}

unsafe extern "C" fn map_snap_before(regs: *mut Regs) {
    // SAFETY: the snap query puts its writable copy of the widget position in r8.
    unsafe {
        let x = (*regs).r8 as *mut f32;
        *x += map_cursor_gutter(MAP_LAYOUT_WIDTH.load(Ordering::Relaxed));
    }
}

/// # Safety
/// The retail Series X 1.0.2.1 image must be mapped with no title thread running.
unsafe fn install_wide_map_cursor(base: usize, layout_width: u32) -> Result<(), String> {
    MAP_LAYOUT_WIDTH.store(layout_width, Ordering::Relaxed);
    // SAFETY: the retail sites use checked calls and their coordinate pairs are stack locals.
    unsafe {
        (|| {
            callhook::redirect_call(
                base + MAP_CURSOR_PIXELS_CALL,
                base + MAP_CURSOR_PIXELS,
                map_cursor_before,
            )?;
            callhook::redirect_call(
                base + MAP_SNAP_CALL,
                base + MAP_SNAP_TARGET,
                map_snap_before,
            )?;
            for (site, target) in MAP_CURSOR_RAY {
                callhook::redirect_call(base + site, base + target, map_cursor_ray_before)?;
            }
            // Zoom uses the saved normalized cursor at +A8, before the widget gutter is applied.
            callhook::patch_checked(
                base + MAP_ZOOM_CURSOR_READ,
                0x3318_07a5_c4bb_0ef6,
                [
                    0xc5, 0xfb, 0x10, 0x87, 0xa8, 0, 0, 0, 0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0,
                ],
            )
        })()
    }
    .map_err(|error| error.to_string())?;
    tracing::info!(
        layout_width,
        "positioning the map cursor relative to its display area"
    );
    Ok(())
}

fn loading_viewport_x(layout_width: u32, surface: [f32; 2], absolute: bool) -> Option<(f32, f32)> {
    if surface != [layout_width as f32, 2160.0] {
        return None;
    }
    let units = if absolute { 1.0 } else { layout_width as f32 };
    let left = (layout_width - LOADING_CANVAS_WIDTH) as f32 * 0.5;
    Some((left / units, LOADING_CANVAS_WIDTH as f32 / units))
}

unsafe extern "C" fn loading_viewport_before(regs: *mut Regs) {
    // The same initializer also opens movies drawn into offscreen targets.
    unsafe {
        let movie = (*regs).rcx as *mut u8;
        let absolute = *movie.add(0xcc) & 4 != 0;
        let surface = movie.add(0xa0).cast::<[f32; 2]>().read();
        if let Some((left, width)) = loading_viewport_x(
            LOADING_LAYOUT_WIDTH.load(Ordering::Relaxed),
            surface,
            absolute,
        ) {
            *movie.add(0x90).cast::<f32>() = left;
            *movie.add(0xa8).cast::<f32>() = width;
        }
    }
}

/// # Safety
/// The retail Series X 1.0.2.1 image must be mapped with no title thread running.
unsafe fn install_loading_viewport(base: usize, layout_width: u32) -> Result<(), String> {
    if layout_width <= LOADING_CANVAS_WIDTH
        || std::env::var_os("LEONIDA_UI_LETTERBOX").is_some_and(|value| value == "0")
    {
        return Ok(());
    }
    LOADING_LAYOUT_WIDTH.store(layout_width, Ordering::Relaxed);
    unsafe {
        callhook::redirect_call(
            base + LOADING_VIEWPORT_CALL,
            base + SET_MOVIE_VIEWPORT,
            loading_viewport_before,
        )
    }
    .map_err(|error| error.to_string())?;
    leonida_gpu::set_loading_ui_probe(loading_ui_active);
    Ok(())
}

/// # Safety
/// The verified retail Series X image must remain mapped while rendering.
pub unsafe fn install(base: usize, output: (u32, u32), layout: (u32, u32)) -> Result<(), String> {
    if !(3841..=7680).contains(&layout.0) || layout.1 != 2160 {
        return Err("unsupported ultrawide UI layout".into());
    }
    // SAFETY: the caller checked the executable identity and no title thread runs yet.
    unsafe {
        install_wide_map_cursor(base, layout.0)?;
        install_loading_viewport(base, layout.0)?;
    }
    leonida_gpu::set_world_marker_output(output, layout);
    leonida_gpu::set_gameplay_hud_probe(title_hud_state);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_widget_and_map_queries_share_the_wide_gutter() {
        assert_eq!(map_cursor_gutter(3840), 0.0);
        assert_eq!(map_cursor_gutter(5160), 660.0);
        assert_eq!(map_cursor_gutter(7680), 1920.0);
    }

    #[test]
    fn viewport_letterboxes_only_the_wide_loading_surface() {
        assert_eq!(
            loading_viewport_x(7680, [7680.0, 2160.0], false),
            Some((0.25, 0.5))
        );
        assert_eq!(
            loading_viewport_x(5160, [5160.0, 2160.0], true),
            Some((660.0, 3840.0))
        );
        assert_eq!(loading_viewport_x(7680, [3840.0, 2160.0], true), None);
    }
}
