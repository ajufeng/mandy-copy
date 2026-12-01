//! Native Linux Wayland client connection (`libwayland-client.so.0` via `dlopen`/`dlsym`)
//! backing [`crate::wayland_window::WaylandWindow`].
//!
//! Strictly Wayland-only (zero legacy display server symbols, headers, or fallbacks).

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;

use vk_os_pal::{WindowEvent, WindowExtent};

use crate::wayland_ffi::{
    WL_SEAT_CAPABILITY_KEYBOARD, WL_SEAT_CAPABILITY_POINTER,
    WP_CURSOR_SHAPE_DEVICE_V1_SHAPE_DEFAULT, WlArgument, WlKeyboardListener, WlLib,
    WlPointerListener, WlRegistryListener, WlSeatListener, XdgShellTables, XdgSurfaceListener,
    XdgToplevelListener, XdgWmBaseListener, on_noop_0, on_noop_cstr, on_noop_ii, on_noop_p,
    on_noop_u, on_noop_u5, on_noop_ui, on_noop_uu,
};
use crate::wayland_window::WaylandWindowConfig;

const BTN_LEFT: u32 = 272;
const BTN_RIGHT: u32 = 273;
const BTN_MIDDLE: u32 = 274;

struct CallbackState {
    lib: *const WlLib,
    xdg: *const XdgShellTables,
    display: *mut c_void,
    compositor: *mut c_void,
    xdg_wm_base: *mut c_void,
    cursor_shape_manager: *mut c_void,
    cursor_shape_device: *mut c_void,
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

fn ensure_cursor_shape_device(state: &mut CallbackState, lib: &WlLib, xdg: &XdgShellTables) {
    if state.cursor_shape_device.is_null()
        && !state.cursor_shape_manager.is_null()
        && !state.pointer.is_null()
    {
        state.cursor_shape_device = lib.marshal_new_proxy(
            state.cursor_shape_manager,
            1,
            &xdg.cursor_shape_device_iface,
            &mut [WlArgument { n: 0 }, WlArgument { o: state.pointer }],
        );
    }
}

static REGISTRY_LISTENER: WlRegistryListener = WlRegistryListener {
    global: on_registry_global,
    global_remove: on_noop_u,
};
static XDG_WM_BASE_LISTENER: XdgWmBaseListener = XdgWmBaseListener {
    ping: on_xdg_wm_base_ping,
};
static XDG_SURFACE_LISTENER: XdgSurfaceListener = XdgSurfaceListener {
    configure: on_xdg_surface_configure,
};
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
        let Ok(n) = CStr::from_ptr(interface).to_str() else {
            return;
        };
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
        "wp_cursor_shape_manager_v1" if state.cursor_shape_manager.is_null() => {
            let bound = lib.bind_global(
                registry,
                name,
                &xdg.cursor_shape_manager_iface,
                version.min(1),
            );
            if !bound.is_null() {
                state.cursor_shape_manager = bound;
                ensure_cursor_shape_device(state, lib, xdg);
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

unsafe extern "C" fn on_xdg_surface_configure(
    data: *mut c_void,
    xdg_surface: *mut c_void,
    serial: u32,
) {
    if data.is_null() || xdg_surface.is_null() {
        return;
    }
    // SAFETY: `data` points to live `CallbackState`.
    let state = unsafe { &mut *data.cast::<CallbackState>() };
    // SAFETY: `state.lib` is live for the duration of the connection.
    let lib = unsafe { &*state.lib };
    lib.marshal_void(xdg_surface, 4, &mut [WlArgument { u: serial }]);
    if state.pending_width > 0 && state.pending_height > 0 {
        let next = WindowExtent {
            width: state.pending_width,
            height: state.pending_height,
        };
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
    data: *mut c_void,
    _: *mut c_void,
    width: i32,
    height: i32,
    _: *mut c_void,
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
        unsafe { &mut *data.cast::<CallbackState>() }
            .events
            .push(WindowEvent::CloseRequested);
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
            // SAFETY: `state.xdg` outlives the Wayland display connection.
            let xdg = unsafe { &*state.xdg };
            ensure_cursor_shape_device(state, lib, xdg);
        }
    } else if (caps & WL_SEAT_CAPABILITY_POINTER) == 0 && !state.pointer.is_null() {
        lib.destroy_opcode_zero(state.cursor_shape_device);
        state.cursor_shape_device = ptr::null_mut();
        lib.destroy_release_or_proxy(state.pointer, 1, ver >= 3);
        state.pointer = ptr::null_mut();
    }
}

unsafe extern "C" fn on_keyboard_keymap(_: *mut c_void, _: *mut c_void, _: u32, fd: i32, _: u32) {
    if fd >= 0 {
        // SAFETY: Compositor transfers ownership of keymap fd; close to avoid FD leaks.
        unsafe {
            libc::close(fd);
        }
    }
}

unsafe extern "C" fn on_keyboard_enter(
    data: *mut c_void,
    _: *mut c_void,
    _: u32,
    _: *mut c_void,
    _: *mut c_void,
) {
    if !data.is_null() {
        // SAFETY: `data` points to live `CallbackState`.
        unsafe { &mut *data.cast::<CallbackState>() }
            .events
            .push(WindowEvent::FocusChanged(true));
    }
}

unsafe extern "C" fn on_keyboard_leave(
    data: *mut c_void,
    _: *mut c_void,
    _: u32,
    _: *mut c_void,
) {
    if !data.is_null() {
        // SAFETY: `data` points to live `CallbackState`.
        unsafe { &mut *data.cast::<CallbackState>() }
            .events
            .push(WindowEvent::FocusChanged(false));
    }
}

unsafe extern "C" fn on_keyboard_key(
    data: *mut c_void,
    _: *mut c_void,
    _: u32,
    _: u32,
    key: u32,
    key_state: u32,
) {
    if !data.is_null() {
        // SAFETY: `data` points to live `CallbackState`.
        unsafe { &mut *data.cast::<CallbackState>() }
            .events
            .push(WindowEvent::Key {
                scancode: key,
                pressed: key_state != 0,
            });
    }
}

unsafe extern "C" fn on_pointer_enter(
    data: *mut c_void,
    _: *mut c_void,
    serial: u32,
    _: *mut c_void,
    x: i32,
    y: i32,
) {
    if !data.is_null() {
        // SAFETY: `data` points to live `CallbackState`.
        let state = unsafe { &mut *data.cast::<CallbackState>() };
        state.last_pointer_x = Some(wl_fixed_to_f32(x));
        state.last_pointer_y = Some(wl_fixed_to_f32(y));
        if !state.cursor_shape_device.is_null() {
            // SAFETY: `state.lib` and `state.display` are live for the duration of callbacks.
            unsafe {
                let lib = &*state.lib;
                lib.marshal_void(
                    state.cursor_shape_device,
                    1,
                    &mut [
                        WlArgument { u: serial },
                        WlArgument {
                            u: WP_CURSOR_SHAPE_DEVICE_V1_SHAPE_DEFAULT,
                        },
                    ],
                );
                if !state.display.is_null() {
                    let _ = (lib.display_flush)(state.display);
                }
            }
        }
    }
}

unsafe extern "C" fn on_pointer_leave(
    data: *mut c_void,
    _: *mut c_void,
    _: u32,
    _: *mut c_void,
) {
    if !data.is_null() {
        // SAFETY: `data` points to live `CallbackState`.
        let state = unsafe { &mut *data.cast::<CallbackState>() };
        state.last_pointer_x = None;
        state.last_pointer_y = None;
    }
}

unsafe extern "C" fn on_pointer_motion(
    data: *mut c_void,
    _: *mut c_void,
    _: u32,
    surface_x: i32,
    surface_y: i32,
) {
    if !data.is_null() {
        // SAFETY: `data` points to live `CallbackState`.
        let state = unsafe { &mut *data.cast::<CallbackState>() };
        let (x, y) = (wl_fixed_to_f32(surface_x), wl_fixed_to_f32(surface_y));
        if let (Some(px), Some(py)) = (state.last_pointer_x, state.last_pointer_y) {
            state
                .events
                .push(WindowEvent::PointerMotion { dx: x - px, dy: y - py });
        }
        state.last_pointer_x = Some(x);
        state.last_pointer_y = Some(y);
    }
}

unsafe extern "C" fn on_pointer_button(
    data: *mut c_void,
    _: *mut c_void,
    _: u32,
    _: u32,
    button: u32,
    btn_state: u32,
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
            .push(WindowEvent::PointerButton {
                button: mapped,
                pressed: btn_state != 0,
            });
    }
}

unsafe extern "C" fn on_pointer_axis(
    data: *mut c_void,
    _: *mut c_void,
    _: u32,
    axis: u32,
    value: i32,
) {
    if !data.is_null() {
        let d = wl_fixed_to_f32(value);
        let (dx, dy) = if axis == 0 { (0.0, d) } else { (d, 0.0) };
        // SAFETY: `data` points to live `CallbackState`.
        unsafe { &mut *data.cast::<CallbackState>() }
            .events
            .push(WindowEvent::MouseWheel { dx, dy });
    }
}

pub(crate) struct LiveWaylandClient {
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
// allocations; callers synchronize access through `Mutex<LiveWaylandClient>`.
unsafe impl Send for LiveWaylandClient {}

impl LiveWaylandClient {
    pub(crate) fn connect(config: &WaylandWindowConfig) -> Option<Self> {
        let lib = WlLib::load_raw()?;
        // SAFETY: `lib` is exclusively owned and non-null.
        let (surface_iface, pointer_iface, display_connect) =
            unsafe { ((*lib).surface_iface, (*lib).pointer_iface, (*lib).display_connect) };
        let xdg_tables = XdgShellTables::new_raw(surface_iface, pointer_iface);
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
            display,
            compositor: ptr::null_mut(),
            xdg_wm_base: ptr::null_mut(),
            cursor_shape_manager: ptr::null_mut(),
            cursor_shape_device: ptr::null_mut(),
            seat: ptr::null_mut(),
            seat_version: 0,
            keyboard: ptr::null_mut(),
            pointer: ptr::null_mut(),
            wl_surface: ptr::null_mut(),
            extent: WindowExtent {
                width: config.width.max(1),
                height: config.height.max(1),
            },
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
            client.display,
            1,
            lib_ref.registry_iface,
            &mut [WlArgument { n: 0 }],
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
        let (compositor, xdg_wm_base) =
            unsafe { ((*client.cb_state).compositor, (*client.cb_state).xdg_wm_base) };
        if compositor.is_null() || xdg_wm_base.is_null() {
            return None;
        }

        client.wl_surface = lib_ref.marshal_new_proxy(
            compositor,
            0,
            lib_ref.surface_iface,
            &mut [WlArgument { n: 0 }],
        );
        if client.wl_surface.is_null() {
            return None;
        }
        // SAFETY: No Wayland dispatch is active; record `wl_surface` on `cb_state`.
        unsafe {
            (*client.cb_state).wl_surface = client.wl_surface;
        }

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
            client.xdg_surface,
            1,
            xdg_top_iface,
            &mut [WlArgument { n: 0 }],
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

    pub(crate) fn raw_surface_handles(&self) -> (*mut c_void, *mut c_void) {
        (self.display, self.wl_surface)
    }

    pub(crate) fn extent(&self) -> WindowExtent {
        // SAFETY: No Wayland dispatch is running while `&self` is borrowed.
        unsafe { (*self.cb_state).extent }
    }

    pub(crate) fn set_title(&mut self, title: &str) {
        if !self.xdg_toplevel.is_null()
            && let Ok(c_title) = CString::new(title)
        {
            // SAFETY: `self.lib` and `self.display` are live.
            unsafe {
                let lib = &*self.lib;
                lib.marshal_void(
                    self.xdg_toplevel,
                    2,
                    &mut [WlArgument { s: c_title.as_ptr() }],
                );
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
                (*self.lib).marshal_void(
                    self.xdg_toplevel,
                    3,
                    &mut [WlArgument { s: c_id.as_ptr() }],
                );
            }
        }
    }

    /// Non-blocking event pump (`prepare_read` / `poll(0)` / `read_events` / `dispatch_pending`).
    pub(crate) fn pump_events(&mut self, out: &mut Vec<WindowEvent>) {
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
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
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
        // wp_cursor_shape_device_v1 -> wl_pointer -> wl_keyboard -> xdg_toplevel -> xdg_surface
        // -> wl_surface -> xdg_wm_base -> wl_seat -> wl_compositor -> wp_cursor_shape_manager_v1
        // -> wl_registry -> wl_display_disconnect
        // -> drop `cb_state` -> drop `xdg_tables` -> drop `lib` (`dlclose`).
        // SAFETY: `self.lib` and `self.cb_state` are valid owning raw pointers created in `connect`.
        unsafe {
            let lib = &*self.lib;
            let cb = &mut *self.cb_state;
            let seat_ver = cb.seat_version;
            lib.destroy_opcode_zero(cb.cursor_shape_device);
            cb.cursor_shape_device = ptr::null_mut();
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
            lib.destroy_opcode_zero(cb.cursor_shape_manager);
            cb.cursor_shape_manager = ptr::null_mut();
            if !self.registry.is_null() {
                (lib.proxy_destroy)(self.registry);
                self.registry = ptr::null_mut();
            }
            cb.display = ptr::null_mut();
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
