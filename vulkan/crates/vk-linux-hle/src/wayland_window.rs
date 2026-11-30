//! Interactive native Linux **Wayland-only** window host (`libwayland-client.so.0` via
//! `dlopen`/`dlsym`), with automatic clean fallback to headless mode when `headless = true`,
//! `WAYLAND_DISPLAY` is unset, or the Wayland client library / compositor is unavailable.
//!
//! Strictly Wayland-only on Linux (zero legacy display server symbols, headers, or fallbacks).

use std::ffi::{CStr, c_void};
use std::sync::Arc;

use vk_os_pal::{
    DisplaySurfaceKind, HdrMetadata, PalError, WAYLAND_VK_INSTANCE_EXTENSIONS, WindowEvent,
    WindowExtent, WindowHost,
};
use vk_present::SurfaceHost;

use crate::wayland_pipewire::{WaylandSurfaceAdapter, probe_wayland_runtime};

/// Configuration for opening a [`WaylandWindow`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaylandWindowConfig {
    /// Initial window title applied to `xdg_toplevel.set_title`.
    pub title: String,
    /// Wayland application ID applied to `xdg_toplevel.set_app_id`.
    pub app_id: String,
    /// Initial client width in physical pixels.
    pub width: u32,
    /// Initial client height in physical pixels.
    pub height: u32,
    /// When `true`, skips connecting to any compositor and opens directly in headless mode.
    pub headless: bool,
}

impl Default for WaylandWindowConfig {
    fn default() -> Self {
        Self {
            title: String::from("Leonida"),
            app_id: String::from("leonida"),
            width: 1280,
            height: 720,
            headless: false,
        }
    }
}

/// Interactive Wayland window host implementing [`vk_os_pal::WindowHost`] and producing a
/// [`WaylandSurfaceAdapter`] / [`vk_present::SurfaceHost`].
///
/// On Linux, dynamically loads `libwayland-client.so.0`, connects to the active Wayland
/// compositor, binds `wl_compositor`, `xdg_wm_base`, and `wl_seat` (forwarding `wl_keyboard`
/// and `wl_pointer` input), and pumps events non-blockingly. When `headless = true`,
/// `WAYLAND_DISPLAY` is unset, or a compositor cannot be reached, falls back transparently to
/// [`WaylandSurfaceAdapter::new_headless`].
pub struct WaylandWindow {
    adapter: WaylandSurfaceAdapter,
    close_requested: bool,
    // Declared last so `adapter` drops before `LiveWaylandClient` tears down Wayland handles.
    #[cfg(target_os = "linux")]
    live: Option<linux_wl::LiveWaylandClient>,
}

impl WaylandWindow {
    /// Opens an interactive Wayland window or falls back cleanly to headless mode.
    pub fn open(config: WaylandWindowConfig) -> Self {
        let width = config.width.max(1);
        let height = config.height.max(1);

        #[cfg(target_os = "linux")]
        if !config.headless
            && probe_wayland_runtime().socket_present
            && let Some(client) = linux_wl::LiveWaylandClient::connect(&config)
        {
            let (wl_display, wl_surface) = client.raw_surface_handles();
            let ext = client.extent();
            // SAFETY: `wl_display` and `wl_surface` are valid non-null Wayland objects
            // owned by `client`, which stays alive inside `Self::live` until Drop.
            let mut adapter = unsafe {
                WaylandSurfaceAdapter::from_wayland_raw(
                    wl_display,
                    wl_surface,
                    ext.width.max(1),
                    ext.height.max(1),
                )
            };
            adapter.set_title(&config.title);
            return Self {
                adapter,
                close_requested: false,
                live: Some(client),
            };
        }

        let _ = probe_wayland_runtime();
        let mut adapter = WaylandSurfaceAdapter::new_headless(width, height);
        adapter.set_title(&config.title);
        Self {
            adapter,
            close_requested: false,
            #[cfg(target_os = "linux")]
            live: None,
        }
    }

    /// Creates a headless window without attempting any compositor connection.
    pub fn new_headless(width: u32, height: u32) -> Self {
        Self::open(WaylandWindowConfig {
            width,
            height,
            headless: true,
            ..WaylandWindowConfig::default()
        })
    }

    /// Returns `true` when operating in headless fallback mode (no live Wayland compositor).
    #[inline]
    pub fn is_headless(&self) -> bool {
        self.adapter.is_headless()
    }

    /// Returns `true` once the compositor has sent `xdg_toplevel.close` (or a synthetic close).
    #[inline]
    pub const fn close_requested(&self) -> bool {
        self.close_requested
    }

    /// Returns a shared reference to the underlying [`WaylandSurfaceAdapter`].
    #[inline]
    pub const fn surface_adapter(&self) -> &WaylandSurfaceAdapter {
        &self.adapter
    }

    /// Enqueues a synthetic [`WindowEvent`] (useful for deterministic headless/CI testing).
    pub fn push_synthetic_event(&mut self, event: WindowEvent) {
        if matches!(event, WindowEvent::CloseRequested) {
            self.close_requested = true;
        }
        self.adapter.push_event(event);
    }

    /// Constructs a [`vk_present::SurfaceHost`] (`WaylandSurfaceHost` on Linux when a live
    /// compositor connection is active, otherwise `HeadlessSurfaceHost`), using the latest
    /// compositor-configured [`Self::extent`].
    pub fn build_present_surface_host(&self) -> Result<Arc<dyn SurfaceHost>, PalError> {
        let ext = self.extent();
        #[cfg(target_os = "linux")]
        if let DisplaySurfaceKind::Wayland { display, surface } = self.adapter.surface_kind() {
            // SAFETY: `display` and `surface` are live non-null Wayland objects owned by
            // `self.live` for the lifetime of this window.
            let host = unsafe {
                vk_present::WaylandSurfaceHost::from_raw_parts(
                    display,
                    surface,
                    vk_present::SurfaceExtent::new(ext.width.max(1), ext.height.max(1)),
                )
            }
            .map_err(|_| PalError::InvalidArgument {
                detail: "failed to construct WaylandSurfaceHost from live Wayland handles",
            })?;
            return Ok(Arc::new(host));
        }
        Ok(Arc::new(vk_present::HeadlessSurfaceHost::new(
            ext.width.max(1),
            ext.height.max(1),
        )))
    }

    /// Returns the raw `(wl_display, wl_surface)` pointers when connected to a live compositor.
    pub fn raw_wayland_handles(&self) -> Option<(*mut c_void, *mut c_void)> {
        match self.adapter.surface_kind() {
            DisplaySurfaceKind::Wayland { display, surface } => Some((display, surface)),
            _ => None,
        }
    }
}

impl WindowHost for WaylandWindow {
    fn surface_kind(&self) -> DisplaySurfaceKind {
        self.adapter.surface_kind()
    }

    fn required_vulkan_instance_extensions(&self) -> &'static [&'static CStr] {
        if self.is_headless() { &[] } else { WAYLAND_VK_INSTANCE_EXTENSIONS }
    }

    fn extent(&self) -> WindowExtent {
        #[cfg(target_os = "linux")]
        if let Some(ref client) = self.live {
            return client.extent();
        }
        self.adapter.extent()
    }

    fn poll_events(&mut self, out: &mut Vec<WindowEvent>) {
        let start = out.len();
        #[cfg(target_os = "linux")]
        if let Some(ref mut client) = self.live {
            client.pump_events(out);
        }
        self.adapter.poll_events(out);
        if out[start..].iter().any(|ev| matches!(ev, WindowEvent::CloseRequested)) {
            self.close_requested = true;
        }
    }

    fn set_title(&mut self, title: &str) {
        self.adapter.set_title(title);
        #[cfg(target_os = "linux")]
        if let Some(ref mut client) = self.live {
            client.set_title(title);
        }
    }

    fn configure_hdr(&mut self, enabled: bool, metadata: Option<HdrMetadata>) -> Result<(), PalError> {
        self.adapter.configure_hdr(enabled, metadata)
    }

    fn set_tearing(&mut self, allow_tearing: bool) -> Result<(), PalError> {
        self.adapter.set_tearing(allow_tearing)
    }

    fn set_relative_pointer(&mut self, locked: bool) -> Result<(), PalError> {
        self.adapter.set_relative_pointer(locked)
    }

    fn set_idle_inhibit(&mut self, inhibit: bool) -> Result<(), PalError> {
        self.adapter.set_idle_inhibit(inhibit)
    }
}

#[cfg(target_os = "linux")]
mod linux_wl {
    use std::ffi::{CStr, CString, c_char, c_void};
    use std::ptr;

    use vk_os_pal::{WindowEvent, WindowExtent};

    use super::WaylandWindowConfig;
    use crate::wayland_ffi::{
        WL_SEAT_CAPABILITY_KEYBOARD, WL_SEAT_CAPABILITY_POINTER, WlArgument, WlKeyboardListener,
        WlLib, WlPointerListener, WlRegistryListener, WlSeatListener, XdgShellTables,
        XdgSurfaceListener, XdgToplevelListener, XdgWmBaseListener, on_noop_0, on_noop_cstr,
        on_noop_ii, on_noop_p, on_noop_u, on_noop_u5, on_noop_ui, on_noop_uu,
    };

    const BTN_LEFT: u32 = 272;
    const BTN_RIGHT: u32 = 273;
    const BTN_MIDDLE: u32 = 274;

    struct CallbackState {
        lib: *const WlLib,
        xdg: *const XdgShellTables,
        compositor: *mut c_void,
        xdg_wm_base: *mut c_void,
        seat: *mut c_void,
        seat_version: u32,
        keyboard: *mut c_void,
        pointer: *mut c_void,
        wl_surface: *mut c_void,
        extent: WindowExtent,
        pending_width: u32,
        pending_height: u32,
        last_pointer_x: Option<f32>,
        last_pointer_y: Option<f32>,
        events: Vec<WindowEvent>,
    }

    static REGISTRY_LISTENER: WlRegistryListener = WlRegistryListener {
        global: on_registry_global,
        global_remove: on_noop_u,
    };
    static XDG_WM_BASE_LISTENER: XdgWmBaseListener = XdgWmBaseListener { ping: on_xdg_wm_base_ping };
    static XDG_SURFACE_LISTENER: XdgSurfaceListener = XdgSurfaceListener { configure: on_xdg_surface_configure };
    static XDG_TOPLEVEL_LISTENER: XdgToplevelListener = XdgToplevelListener {
        configure: on_xdg_toplevel_configure,
        close: on_xdg_toplevel_close,
        configure_bounds: on_noop_ii,
        wm_capabilities: on_noop_p,
    };
    static SEAT_LISTENER: WlSeatListener = WlSeatListener {
        capabilities: on_seat_capabilities,
        name: on_noop_cstr,
    };
    static KEYBOARD_LISTENER: WlKeyboardListener = WlKeyboardListener {
        keymap: on_keyboard_keymap,
        enter: on_keyboard_enter,
        leave: on_keyboard_leave,
        key: on_keyboard_key,
        modifiers: on_noop_u5,
        repeat_info: on_noop_ii,
    };
    static POINTER_LISTENER: WlPointerListener = WlPointerListener {
        enter: on_pointer_enter,
        leave: on_pointer_leave,
        motion: on_pointer_motion,
        button: on_pointer_button,
        axis: on_pointer_axis,
        frame: on_noop_0,
        axis_source: on_noop_u,
        axis_stop: on_noop_uu,
        axis_discrete: on_noop_ui,
        axis_value120: on_noop_ui,
        axis_relative_direction: on_noop_uu,
        warp: on_noop_ii,
    };

    #[inline]
    fn wl_fixed_to_f32(fixed: i32) -> f32 {
        (fixed as f32) / 256.0
    }

    unsafe extern "C" fn on_registry_global(
        data: *mut c_void,
        registry: *mut c_void,
        name: u32,
        interface: *const c_char,
        version: u32,
    ) {
        if data.is_null() || registry.is_null() || interface.is_null() {
            return;
        }
        // SAFETY: `data` points to stable `CallbackState`; `lib` and `xdg` outlive display.
        let (state, lib, xdg, iface_name) = unsafe {
            let s = &mut *data.cast::<CallbackState>();
            let Ok(n) = CStr::from_ptr(interface).to_str() else { return };
            let (lib, xdg) = (&*s.lib, &*s.xdg);
            (s, lib, xdg, n)
        };
        match iface_name {
            "wl_compositor" if state.compositor.is_null() => {
                state.compositor = lib.bind_global(registry, name, lib.compositor_iface, version.min(4));
            }
            "xdg_wm_base" if state.xdg_wm_base.is_null() => {
                let bound = lib.bind_global(registry, name, &xdg.wm_base_iface, version.min(2));
                if !bound.is_null() {
                    lib.add_static_listener(bound, &XDG_WM_BASE_LISTENER, data);
                    state.xdg_wm_base = bound;
                }
            }
            "wl_seat" if state.seat.is_null() => {
                let ver = version.min(5);
                let bound = lib.bind_global(registry, name, lib.seat_iface, ver);
                if !bound.is_null() {
                    state.seat = bound;
                    state.seat_version = ver;
                    lib.add_static_listener(bound, &SEAT_LISTENER, data);
                }
            }
            _ => {}
        }
    }

    unsafe extern "C" fn on_xdg_wm_base_ping(data: *mut c_void, wm_base: *mut c_void, serial: u32) {
        if !data.is_null() && !wm_base.is_null() {
            // SAFETY: `data` points to live `CallbackState`; `lib` is live.
            let lib = unsafe { &*(*data.cast::<CallbackState>()).lib };
            lib.marshal_void(wm_base, 3, &mut [WlArgument { u: serial }]);
        }
    }

    unsafe extern "C" fn on_xdg_surface_configure(data: *mut c_void, xdg_surface: *mut c_void, serial: u32) {
        if data.is_null() || xdg_surface.is_null() {
            return;
        }
        // SAFETY: `data` points to live `CallbackState`.
        let state = unsafe { &mut *data.cast::<CallbackState>() };
        // SAFETY: `state.lib` is live for the duration of the connection.
        let lib = unsafe { &*state.lib };
        lib.marshal_void(xdg_surface, 4, &mut [WlArgument { u: serial }]);
        if state.pending_width > 0 && state.pending_height > 0 {
            let next = WindowExtent { width: state.pending_width, height: state.pending_height };
            if next != state.extent {
                state.extent = next;
                state.events.push(WindowEvent::Resized(next));
            }
        }
        if !state.wl_surface.is_null() {
            lib.marshal_void(state.wl_surface, 6, &mut []);
        }
    }

    unsafe extern "C" fn on_xdg_toplevel_configure(
        data: *mut c_void, _: *mut c_void, width: i32, height: i32, _: *mut c_void,
    ) {
        if !data.is_null() && width > 0 && height > 0 {
            // SAFETY: `data` points to live `CallbackState`.
            let state = unsafe { &mut *data.cast::<CallbackState>() };
            state.pending_width = width as u32;
            state.pending_height = height as u32;
        }
    }

    unsafe extern "C" fn on_xdg_toplevel_close(data: *mut c_void, _: *mut c_void) {
        if !data.is_null() {
            // SAFETY: `data` points to live `CallbackState`.
            unsafe { &mut *data.cast::<CallbackState>() }.events.push(WindowEvent::CloseRequested);
        }
    }

    unsafe extern "C" fn on_seat_capabilities(data: *mut c_void, seat: *mut c_void, caps: u32) {
        if data.is_null() || seat.is_null() {
            return;
        }
        // SAFETY: `data` points to live `CallbackState`.
        let state = unsafe { &mut *data.cast::<CallbackState>() };
        // SAFETY: `state.lib` is live for the duration of the connection.
        let lib = unsafe { &*state.lib };
        let ver = state.seat_version;

        if (caps & WL_SEAT_CAPABILITY_KEYBOARD) != 0 && state.keyboard.is_null() {
            let kb = lib.marshal_new_proxy(seat, 1, lib.keyboard_iface, &mut [WlArgument { n: 0 }]);
            if !kb.is_null() {
                lib.add_static_listener(kb, &KEYBOARD_LISTENER, data);
                state.keyboard = kb;
            }
        } else if (caps & WL_SEAT_CAPABILITY_KEYBOARD) == 0 && !state.keyboard.is_null() {
            lib.destroy_release_or_proxy(state.keyboard, 0, ver >= 3);
            state.keyboard = ptr::null_mut();
        }

        if (caps & WL_SEAT_CAPABILITY_POINTER) != 0 && state.pointer.is_null() {
            let p = lib.marshal_new_proxy(seat, 0, lib.pointer_iface, &mut [WlArgument { n: 0 }]);
            if !p.is_null() {
                lib.add_static_listener(p, &POINTER_LISTENER, data);
                state.pointer = p;
            }
        } else if (caps & WL_SEAT_CAPABILITY_POINTER) == 0 && !state.pointer.is_null() {
            lib.destroy_release_or_proxy(state.pointer, 1, ver >= 3);
            state.pointer = ptr::null_mut();
        }
    }

    unsafe extern "C" fn on_keyboard_keymap(_: *mut c_void, _: *mut c_void, _: u32, fd: i32, _: u32) {
        if fd >= 0 {
            // SAFETY: Compositor transfers ownership of keymap fd; close to avoid FD leaks.
            unsafe { libc::close(fd); }
        }
    }

    unsafe extern "C" fn on_keyboard_enter(
        data: *mut c_void, _: *mut c_void, _: u32, _: *mut c_void, _: *mut c_void,
    ) {
        if !data.is_null() {
            // SAFETY: `data` points to live `CallbackState`.
            unsafe { &mut *data.cast::<CallbackState>() }.events.push(WindowEvent::FocusChanged(true));
        }
    }

    unsafe extern "C" fn on_keyboard_leave(data: *mut c_void, _: *mut c_void, _: u32, _: *mut c_void) {
        if !data.is_null() {
            // SAFETY: `data` points to live `CallbackState`.
            unsafe { &mut *data.cast::<CallbackState>() }.events.push(WindowEvent::FocusChanged(false));
        }
    }

    unsafe extern "C" fn on_keyboard_key(
        data: *mut c_void, _: *mut c_void, _: u32, _: u32, key: u32, key_state: u32,
    ) {
        if !data.is_null() {
            // SAFETY: `data` points to live `CallbackState`.
            unsafe { &mut *data.cast::<CallbackState>() }
                .events
                .push(WindowEvent::Key { scancode: key, pressed: key_state != 0 });
        }
    }

    unsafe extern "C" fn on_pointer_enter(
        data: *mut c_void, _: *mut c_void, _: u32, _: *mut c_void, x: i32, y: i32,
    ) {
        if !data.is_null() {
            // SAFETY: `data` points to live `CallbackState`.
            let state = unsafe { &mut *data.cast::<CallbackState>() };
            state.last_pointer_x = Some(wl_fixed_to_f32(x));
            state.last_pointer_y = Some(wl_fixed_to_f32(y));
        }
    }

    unsafe extern "C" fn on_pointer_leave(data: *mut c_void, _: *mut c_void, _: u32, _: *mut c_void) {
        if !data.is_null() {
            // SAFETY: `data` points to live `CallbackState`.
            let state = unsafe { &mut *data.cast::<CallbackState>() };
            state.last_pointer_x = None;
            state.last_pointer_y = None;
        }
    }

    unsafe extern "C" fn on_pointer_motion(
        data: *mut c_void, _: *mut c_void, _: u32, surface_x: i32, surface_y: i32,
    ) {
        if !data.is_null() {
            // SAFETY: `data` points to live `CallbackState`.
            let state = unsafe { &mut *data.cast::<CallbackState>() };
            let (x, y) = (wl_fixed_to_f32(surface_x), wl_fixed_to_f32(surface_y));
            if let (Some(px), Some(py)) = (state.last_pointer_x, state.last_pointer_y) {
                state.events.push(WindowEvent::PointerMotion { dx: x - px, dy: y - py });
            }
            state.last_pointer_x = Some(x);
            state.last_pointer_y = Some(y);
        }
    }

    unsafe extern "C" fn on_pointer_button(
        data: *mut c_void, _: *mut c_void, _: u32, _: u32, button: u32, btn_state: u32,
    ) {
        let mapped = match button {
            BTN_LEFT => 0,
            BTN_RIGHT => 1,
            BTN_MIDDLE => 2,
            _ => return,
        };
        if !data.is_null() {
            // SAFETY: `data` points to live `CallbackState`.
            unsafe { &mut *data.cast::<CallbackState>() }
                .events
                .push(WindowEvent::PointerButton { button: mapped, pressed: btn_state != 0 });
        }
    }

    unsafe extern "C" fn on_pointer_axis(
        data: *mut c_void, _: *mut c_void, _: u32, axis: u32, value: i32,
    ) {
        if !data.is_null() {
            let d = wl_fixed_to_f32(value);
            let (dx, dy) = if axis == 0 { (0.0, d) } else { (d, 0.0) };
            // SAFETY: `data` points to live `CallbackState`.
            unsafe { &mut *data.cast::<CallbackState>() }.events.push(WindowEvent::MouseWheel { dx, dy });
        }
    }

    pub(super) struct LiveWaylandClient {
        display: *mut c_void,
        registry: *mut c_void,
        wl_surface: *mut c_void,
        xdg_surface: *mut c_void,
        xdg_toplevel: *mut c_void,
        // Owning raw pointers (`Box::into_raw`) so moving `LiveWaylandClient` never violates
        // `Box` `noalias` invariants while C callbacks hold pointers into these allocations.
        cb_state: *mut CallbackState,
        xdg_tables: *mut XdgShellTables,
        lib: *mut WlLib,
    }

    // SAFETY: `LiveWaylandClient` exclusively owns its Wayland display, proxies, and raw heap
    // allocations; all mutating operations require `&mut self`, matching Wayland's dispatch rules.
    unsafe impl Send for LiveWaylandClient {}

    impl LiveWaylandClient {
        pub(super) fn connect(config: &WaylandWindowConfig) -> Option<Self> {
            let lib = WlLib::load_raw()?;
            // SAFETY: `lib` is exclusively owned and non-null.
            let (surface_iface, display_connect) = unsafe { ((*lib).surface_iface, (*lib).display_connect) };
            let xdg_tables = XdgShellTables::new_raw(surface_iface);
            // SAFETY: `wl_display_connect(NULL)` connects to `$WAYLAND_DISPLAY`.
            let display = unsafe { display_connect(ptr::null()) };
            if display.is_null() {
                // SAFETY: Display connection failed; reclaim `xdg_tables` and `lib`.
                unsafe {
                    XdgShellTables::destroy(xdg_tables);
                    drop(Box::from_raw(lib));
                }
                return None;
            }

            let cb_state = Box::into_raw(Box::new(CallbackState {
                lib: lib.cast_const(),
                xdg: xdg_tables.cast_const(),
                compositor: ptr::null_mut(),
                xdg_wm_base: ptr::null_mut(),
                seat: ptr::null_mut(),
                seat_version: 0,
                keyboard: ptr::null_mut(),
                pointer: ptr::null_mut(),
                wl_surface: ptr::null_mut(),
                extent: WindowExtent { width: config.width.max(1), height: config.height.max(1) },
                pending_width: 0,
                pending_height: 0,
                last_pointer_x: None,
                last_pointer_y: None,
                events: Vec::new(),
            }));

            let mut client = Self {
                display,
                registry: ptr::null_mut(),
                wl_surface: ptr::null_mut(),
                xdg_surface: ptr::null_mut(),
                xdg_toplevel: ptr::null_mut(),
                cb_state,
                xdg_tables,
                lib,
            };

            // SAFETY: `client.lib` is live and read-only for the lifetime of `client`.
            let lib_ref = unsafe { &*client.lib };
            client.registry = lib_ref.marshal_new_proxy(
                client.display, 1, lib_ref.registry_iface, &mut [WlArgument { n: 0 }],
            );
            if client.registry.is_null() {
                return None;
            }
            let cb_ptr = client.cb_state.cast::<c_void>();
            lib_ref.add_static_listener(client.registry, &REGISTRY_LISTENER, cb_ptr);
            // SAFETY: `client.display` is a live connected `wl_display`.
            if unsafe { (lib_ref.display_roundtrip)(client.display) } < 0 {
                return None;
            }
            // SAFETY: No Wayland dispatch is active; read discovered globals from `cb_state`.
            let (compositor, xdg_wm_base) = unsafe { ((*client.cb_state).compositor, (*client.cb_state).xdg_wm_base) };
            if compositor.is_null() || xdg_wm_base.is_null() {
                return None;
            }

            client.wl_surface = lib_ref.marshal_new_proxy(
                compositor, 0, lib_ref.surface_iface, &mut [WlArgument { n: 0 }],
            );
            if client.wl_surface.is_null() {
                return None;
            }
            // SAFETY: No Wayland dispatch is active; record `wl_surface` on `cb_state`.
            unsafe { (*client.cb_state).wl_surface = client.wl_surface; }

            // SAFETY: `xdg_tables` is immutable after `new_raw`.
            let (xdg_surf_iface, xdg_top_iface) = unsafe {
                (
                    ptr::addr_of!((*client.xdg_tables).surface_iface),
                    ptr::addr_of!((*client.xdg_tables).toplevel_iface),
                )
            };
            client.xdg_surface = lib_ref.marshal_new_proxy(
                xdg_wm_base,
                2,
                xdg_surf_iface,
                &mut [WlArgument { n: 0 }, WlArgument { o: client.wl_surface }],
            );
            if client.xdg_surface.is_null() {
                return None;
            }
            lib_ref.add_static_listener(client.xdg_surface, &XDG_SURFACE_LISTENER, cb_ptr);

            client.xdg_toplevel = lib_ref.marshal_new_proxy(
                client.xdg_surface, 1, xdg_top_iface, &mut [WlArgument { n: 0 }],
            );
            if client.xdg_toplevel.is_null() {
                return None;
            }
            lib_ref.add_static_listener(client.xdg_toplevel, &XDG_TOPLEVEL_LISTENER, cb_ptr);

            client.set_title(&config.title);
            client.set_app_id(&config.app_id);
            lib_ref.marshal_void(client.wl_surface, 6, &mut []);
            // SAFETY: Initial roundtrip receives and acknowledges `xdg_surface.configure`;
            // fail cleanly into headless fallback if the display errors out.
            if unsafe { (lib_ref.display_roundtrip)(client.display) } < 0 {
                return None;
            }
            Some(client)
        }

        pub(super) fn raw_surface_handles(&self) -> (*mut c_void, *mut c_void) {
            (self.display, self.wl_surface)
        }

        pub(super) fn extent(&self) -> WindowExtent {
            // SAFETY: No Wayland dispatch is running while `&self` is borrowed.
            unsafe { (*self.cb_state).extent }
        }

        pub(super) fn set_title(&mut self, title: &str) {
            if !self.xdg_toplevel.is_null()
                && let Ok(c_title) = CString::new(title)
            {
                // SAFETY: `self.lib` and `self.display` are live.
                unsafe {
                    let lib = &*self.lib;
                    lib.marshal_void(self.xdg_toplevel, 2, &mut [WlArgument { s: c_title.as_ptr() }]);
                    let _ = (lib.display_flush)(self.display);
                }
            }
        }

        fn set_app_id(&mut self, app_id: &str) {
            if !self.xdg_toplevel.is_null()
                && let Ok(c_id) = CString::new(app_id)
            {
                // SAFETY: `self.lib` is live.
                unsafe {
                    (*self.lib).marshal_void(self.xdg_toplevel, 3, &mut [WlArgument { s: c_id.as_ptr() }]);
                }
            }
        }

        /// Non-blocking event pump (`prepare_read` / `poll(0)` / `read_events` / `dispatch_pending`).
        pub(super) fn pump_events(&mut self, out: &mut Vec<WindowEvent>) {
            // SAFETY: `self.display` and `self.lib` are live; `cb_state` is NOT borrowed across
            // C dispatch callbacks.
            unsafe {
                let lib = &*self.lib;
                let _ = (lib.display_flush)(self.display);
                let mut prepared = true;
                while (lib.display_prepare_read)(self.display) != 0 {
                    if (lib.display_dispatch_pending)(self.display) < 0 {
                        prepared = false;
                        break;
                    }
                }
                if prepared {
                    let fd = (lib.display_get_fd)(self.display);
                    let mut pfd = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
                    let ready = if fd >= 0 { libc::poll(&mut pfd, 1, 0) } else { 0 };
                    if ready > 0 && (pfd.revents & libc::POLLIN) != 0 {
                        let _ = (lib.display_read_events)(self.display);
                    } else {
                        (lib.display_cancel_read)(self.display);
                    }
                    let _ = (lib.display_dispatch_pending)(self.display);
                }
                out.append(&mut (*self.cb_state).events);
            }
        }
    }

    impl Drop for LiveWaylandClient {
        fn drop(&mut self) {
            // Strict reverse creation order:
            // wl_pointer -> wl_keyboard -> xdg_toplevel -> xdg_surface -> wl_surface
            // -> xdg_wm_base -> wl_seat -> wl_compositor -> wl_registry -> wl_display_disconnect
            // -> drop `cb_state` -> drop `xdg_tables` -> drop `lib` (`dlclose`).
            // SAFETY: `self.lib` and `self.cb_state` are valid owning raw pointers created in `connect`.
            unsafe {
                let lib = &*self.lib;
                let cb = &mut *self.cb_state;
                let seat_ver = cb.seat_version;
                lib.destroy_release_or_proxy(cb.pointer, 1, seat_ver >= 3);
                cb.pointer = ptr::null_mut();
                lib.destroy_release_or_proxy(cb.keyboard, 0, seat_ver >= 3);
                cb.keyboard = ptr::null_mut();
                lib.destroy_opcode_zero(self.xdg_toplevel);
                self.xdg_toplevel = ptr::null_mut();
                lib.destroy_opcode_zero(self.xdg_surface);
                self.xdg_surface = ptr::null_mut();
                lib.destroy_opcode_zero(self.wl_surface);
                self.wl_surface = ptr::null_mut();
                cb.wl_surface = ptr::null_mut();
                lib.destroy_opcode_zero(cb.xdg_wm_base);
                cb.xdg_wm_base = ptr::null_mut();
                lib.destroy_release_or_proxy(cb.seat, 3, seat_ver >= 5);
                cb.seat = ptr::null_mut();
                if !cb.compositor.is_null() {
                    (lib.proxy_destroy)(cb.compositor);
                    cb.compositor = ptr::null_mut();
                }
                if !self.registry.is_null() {
                    (lib.proxy_destroy)(self.registry);
                    self.registry = ptr::null_mut();
                }
                if !self.display.is_null() {
                    (lib.display_disconnect)(self.display);
                    self.display = ptr::null_mut();
                }
            }
            // SAFETY: Display is disconnected; no Wayland callbacks or proxy refs remain.
            unsafe {
                if !self.cb_state.is_null() {
                    drop(Box::from_raw(self.cb_state));
                    self.cb_state = ptr::null_mut();
                }
                if !self.xdg_tables.is_null() {
                    XdgShellTables::destroy(self.xdg_tables);
                    self.xdg_tables = ptr::null_mut();
                }
                if !self.lib.is_null() {
                    drop(Box::from_raw(self.lib));
                    self.lib = ptr::null_mut();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_window_handles_title_events_and_surface_host() {
        let mut win = WaylandWindow::new_headless(1280, 720);
        assert!(win.is_headless());
        assert!(win.raw_wayland_handles().is_none());
        assert!(win.required_vulkan_instance_extensions().is_empty());
        assert_eq!(win.extent(), WindowExtent { width: 1280, height: 720 });
        win.set_title("Leonida Test");
        win.push_synthetic_event(WindowEvent::Key { scancode: 30, pressed: true });
        win.push_synthetic_event(WindowEvent::CloseRequested);
        assert!(win.close_requested());
        let mut events = Vec::new();
        win.poll_events(&mut events);
        assert_eq!(events.len(), 2);
        assert!(win.build_present_surface_host().unwrap().is_headless());
    }
}
