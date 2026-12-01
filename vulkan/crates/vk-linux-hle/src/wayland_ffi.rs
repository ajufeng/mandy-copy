//! Private dynamic FFI bindings for `libwayland-client.so.0` and `xdg-shell` protocol descriptors.
//!
//! Strictly Wayland-only on Linux (zero legacy display server symbols or headers).

#![cfg(target_os = "linux")]

use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;

pub(crate) const WL_MARSHAL_FLAG_DESTROY: u32 = 1 << 0;
pub(crate) const WL_SEAT_CAPABILITY_POINTER: u32 = 1;
pub(crate) const WL_SEAT_CAPABILITY_KEYBOARD: u32 = 2;
/// `wp_cursor_shape_device_v1::shape::default` (`cursor-shape-v1` protocol v1).
pub(crate) const WP_CURSOR_SHAPE_DEVICE_V1_SHAPE_DEFAULT: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct WlMessage {
    pub name: *const c_char,
    pub signature: *const c_char,
    pub types: *const *const WlInterface,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct WlInterface {
    pub name: *const c_char,
    pub version: c_int,
    pub method_count: c_int,
    pub methods: *const WlMessage,
    pub event_count: c_int,
    pub events: *const WlMessage,
}

// SAFETY: `WlInterface` descriptors contain static C string literals and pointers to immutable
// sibling interface tables constructed before any Wayland dispatch.
unsafe impl Sync for WlInterface {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union WlArgument {
    pub i: i32,
    pub u: u32,
    pub f: i32,
    pub s: *const c_char,
    pub o: *mut c_void,
    pub n: u32,
    pub a: *mut c_void,
    pub h: i32,
}

#[repr(C)]
pub(crate) struct WlRegistryListener {
    pub global: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *const c_char, u32),
    pub global_remove: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

#[repr(C)]
pub(crate) struct XdgWmBaseListener {
    pub ping: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

#[repr(C)]
pub(crate) struct XdgSurfaceListener {
    pub configure: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

#[repr(C)]
pub(crate) struct XdgToplevelListener {
    pub configure: unsafe extern "C" fn(*mut c_void, *mut c_void, i32, i32, *mut c_void),
    pub close: unsafe extern "C" fn(*mut c_void, *mut c_void),
    pub configure_bounds: unsafe extern "C" fn(*mut c_void, *mut c_void, i32, i32),
    pub wm_capabilities: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void),
}

#[repr(C)]
pub(crate) struct WlSeatListener {
    pub capabilities: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
    pub name: unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char),
}

#[repr(C)]
pub(crate) struct WlKeyboardListener {
    pub keymap: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, i32, u32),
    pub enter: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void, *mut c_void),
    pub leave: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void),
    pub key: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, u32, u32),
    pub modifiers: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, u32, u32, u32),
    pub repeat_info: unsafe extern "C" fn(*mut c_void, *mut c_void, i32, i32),
}

#[repr(C)]
pub(crate) struct WlPointerListener {
    pub enter: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void, i32, i32),
    pub leave: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void),
    pub motion: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, i32, i32),
    pub button: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, u32, u32),
    pub axis: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, i32),
    pub frame: unsafe extern "C" fn(*mut c_void, *mut c_void),
    pub axis_source: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
    pub axis_stop: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32),
    pub axis_discrete: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, i32),
    pub axis_value120: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, i32),
    pub axis_relative_direction: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32),
    pub warp: unsafe extern "C" fn(*mut c_void, *mut c_void, i32, i32),
}

type FnDisplayConnect = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type FnDisplayDisconnect = unsafe extern "C" fn(*mut c_void);
type FnDisplayGetFd = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnDisplayFlush = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnDisplayRoundtrip = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnDisplayPrepareRead = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnDisplayCancelRead = unsafe extern "C" fn(*mut c_void);
type FnDisplayReadEvents = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnDisplayDispatchPending = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnProxyMarshalArrayFlags = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const WlInterface,
    u32,
    u32,
    *mut WlArgument,
) -> *mut c_void;
type FnProxyAddListener = unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void) -> c_int;
type FnProxyDestroy = unsafe extern "C" fn(*mut c_void);
type FnProxyGetVersion = unsafe extern "C" fn(*mut c_void) -> u32;

/// Dynamically loaded `libwayland-client.so.0` entrypoints and core interface symbols.
pub(crate) struct WlLib {
    dl_handle: *mut c_void,
    pub display_connect: FnDisplayConnect,
    pub display_disconnect: FnDisplayDisconnect,
    pub display_get_fd: FnDisplayGetFd,
    pub display_flush: FnDisplayFlush,
    pub display_roundtrip: FnDisplayRoundtrip,
    pub display_prepare_read: FnDisplayPrepareRead,
    pub display_cancel_read: FnDisplayCancelRead,
    pub display_read_events: FnDisplayReadEvents,
    pub display_dispatch_pending: FnDisplayDispatchPending,
    pub proxy_marshal_array_flags: FnProxyMarshalArrayFlags,
    pub proxy_add_listener: FnProxyAddListener,
    pub proxy_destroy: FnProxyDestroy,
    pub proxy_get_version: FnProxyGetVersion,
    pub registry_iface: *const WlInterface,
    pub compositor_iface: *const WlInterface,
    pub surface_iface: *const WlInterface,
    pub seat_iface: *const WlInterface,
    pub keyboard_iface: *const WlInterface,
    pub pointer_iface: *const WlInterface,
}

pub(crate) unsafe extern "C" fn on_noop_0(_: *mut c_void, _: *mut c_void) {}
pub(crate) unsafe extern "C" fn on_noop_u(_: *mut c_void, _: *mut c_void, _: u32) {}
pub(crate) unsafe extern "C" fn on_noop_uu(_: *mut c_void, _: *mut c_void, _: u32, _: u32) {}
pub(crate) unsafe extern "C" fn on_noop_ui(_: *mut c_void, _: *mut c_void, _: u32, _: i32) {}
pub(crate) unsafe extern "C" fn on_noop_ii(_: *mut c_void, _: *mut c_void, _: i32, _: i32) {}
pub(crate) unsafe extern "C" fn on_noop_p(_: *mut c_void, _: *mut c_void, _: *mut c_void) {}
pub(crate) unsafe extern "C" fn on_noop_cstr(_: *mut c_void, _: *mut c_void, _: *const c_char) {}
pub(crate) unsafe extern "C" fn on_noop_u5(_: *mut c_void, _: *mut c_void, _: u32, _: u32, _: u32, _: u32, _: u32) {}

impl WlLib {
    pub(crate) fn load_raw() -> Option<*mut Self> {
        Self::load().map(|lib| Box::into_raw(Box::new(lib)))
    }

    fn load() -> Option<Self> {
        // SAFETY: `dlopen` with `RTLD_LAZY | RTLD_LOCAL` loads `libwayland-client.so.0`
        // into local scope; null handle is checked immediately.
        let handle = unsafe {
            libc::dlopen(
                c"libwayland-client.so.0".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            )
        };
        if handle.is_null() {
            return None;
        }
        let sym = |name: &CStr| -> Option<*mut c_void> {
            // SAFETY: `handle` is valid and `name` is a NUL-terminated C string.
            let p = unsafe { libc::dlsym(handle, name.as_ptr()) };
            if p.is_null() { None } else { Some(p) }
        };

        let loaded = (|| -> Option<Self> {
            // SAFETY: Resolved symbols match `wayland-client-core.h` C ABI signatures.
            unsafe {
                Some(Self {
                    dl_handle: handle,
                    display_connect: std::mem::transmute::<*mut c_void, FnDisplayConnect>(sym(
                        c"wl_display_connect",
                    )?),
                    display_disconnect: std::mem::transmute::<*mut c_void, FnDisplayDisconnect>(
                        sym(c"wl_display_disconnect")?,
                    ),
                    display_get_fd: std::mem::transmute::<*mut c_void, FnDisplayGetFd>(sym(
                        c"wl_display_get_fd",
                    )?),
                    display_flush: std::mem::transmute::<*mut c_void, FnDisplayFlush>(sym(
                        c"wl_display_flush",
                    )?),
                    display_roundtrip: std::mem::transmute::<*mut c_void, FnDisplayRoundtrip>(sym(
                        c"wl_display_roundtrip",
                    )?),
                    display_prepare_read: std::mem::transmute::<*mut c_void, FnDisplayPrepareRead>(
                        sym(c"wl_display_prepare_read")?,
                    ),
                    display_cancel_read: std::mem::transmute::<*mut c_void, FnDisplayCancelRead>(
                        sym(c"wl_display_cancel_read")?,
                    ),
                    display_read_events: std::mem::transmute::<*mut c_void, FnDisplayReadEvents>(
                        sym(c"wl_display_read_events")?,
                    ),
                    display_dispatch_pending: std::mem::transmute::<
                        *mut c_void,
                        FnDisplayDispatchPending,
                    >(sym(c"wl_display_dispatch_pending")?),
                    proxy_marshal_array_flags: std::mem::transmute::<
                        *mut c_void,
                        FnProxyMarshalArrayFlags,
                    >(sym(c"wl_proxy_marshal_array_flags")?),
                    proxy_add_listener: std::mem::transmute::<*mut c_void, FnProxyAddListener>(
                        sym(c"wl_proxy_add_listener")?,
                    ),
                    proxy_destroy: std::mem::transmute::<*mut c_void, FnProxyDestroy>(sym(
                        c"wl_proxy_destroy",
                    )?),
                    proxy_get_version: std::mem::transmute::<*mut c_void, FnProxyGetVersion>(sym(
                        c"wl_proxy_get_version",
                    )?),
                    registry_iface: sym(c"wl_registry_interface")?.cast(),
                    compositor_iface: sym(c"wl_compositor_interface")?.cast(),
                    surface_iface: sym(c"wl_surface_interface")?.cast(),
                    seat_iface: sym(c"wl_seat_interface")?.cast(),
                    keyboard_iface: sym(c"wl_keyboard_interface")?.cast(),
                    pointer_iface: sym(c"wl_pointer_interface")?.cast(),
                })
            }
        })();

        if loaded.is_none() {
            // SAFETY: `handle` is non-null and no symbols are retained when load fails.
            unsafe {
                libc::dlclose(handle);
            }
        }
        loaded
    }

    pub(crate) fn marshal_new_proxy(
        &self,
        proxy: *mut c_void,
        opcode: u32,
        iface: *const WlInterface,
        args: &mut [WlArgument],
    ) -> *mut c_void {
        // SAFETY: Caller supplies a live Wayland proxy, matching opcode, target interface, and args.
        unsafe {
            let ver = (self.proxy_get_version)(proxy);
            (self.proxy_marshal_array_flags)(proxy, opcode, iface, ver, 0, args.as_mut_ptr())
        }
    }

    pub(crate) fn marshal_void(&self, proxy: *mut c_void, opcode: u32, args: &mut [WlArgument]) {
        let p = if args.is_empty() { ptr::null_mut() } else { args.as_mut_ptr() };
        // SAFETY: Caller supplies a live Wayland proxy, matching opcode, and args.
        unsafe {
            let ver = (self.proxy_get_version)(proxy);
            (self.proxy_marshal_array_flags)(proxy, opcode, ptr::null(), ver, 0, p);
        }
    }

    pub(crate) fn bind_global(
        &self,
        registry: *mut c_void,
        name: u32,
        target: *const WlInterface,
        ver: u32,
    ) -> *mut c_void {
        // SAFETY: `target` is a valid `WlInterface` with a NUL-terminated `name`; `wl_registry.bind` is opcode 0.
        unsafe {
            let mut args = [
                WlArgument { u: name },
                WlArgument { s: (*target).name },
                WlArgument { u: ver },
                WlArgument { n: 0 },
            ];
            (self.proxy_marshal_array_flags)(registry, 0, target, ver, 0, args.as_mut_ptr())
        }
    }

    pub(crate) fn add_static_listener<L>(&self, proxy: *mut c_void, listener: &'static L, data: *mut c_void) {
        // SAFETY: `listener` has `'static` lifetime and `data` is a stable heap-allocated callback state.
        unsafe {
            (self.proxy_add_listener)(proxy, ptr::from_ref(listener).cast(), data);
        }
    }

    pub(crate) fn destroy_opcode_zero(&self, proxy: *mut c_void) {
        if proxy.is_null() {
            return;
        }
        // SAFETY: `xdg_toplevel`, `xdg_surface`, `wl_surface`, and `xdg_wm_base` define
        // `destroy` at opcode 0 with no arguments.
        unsafe {
            let ver = (self.proxy_get_version)(proxy);
            (self.proxy_marshal_array_flags)(
                proxy,
                0,
                ptr::null(),
                ver,
                WL_MARSHAL_FLAG_DESTROY,
                ptr::null_mut(),
            );
        }
    }

    pub(crate) fn destroy_release_or_proxy(
        &self,
        proxy: *mut c_void,
        release_opcode: u32,
        has_release: bool,
    ) {
        if proxy.is_null() {
            return;
        }
        if has_release {
            // SAFETY: Proxy version supports `release` at `release_opcode`.
            unsafe {
                let ver = (self.proxy_get_version)(proxy);
                (self.proxy_marshal_array_flags)(
                    proxy,
                    release_opcode,
                    ptr::null(),
                    ver,
                    WL_MARSHAL_FLAG_DESTROY,
                    ptr::null_mut(),
                );
            }
        } else {
            // SAFETY: Older proxy version has no `release` request; destroy client proxy directly.
            unsafe {
                (self.proxy_destroy)(proxy);
            }
        }
    }
}

impl Drop for WlLib {
    fn drop(&mut self) {
        if !self.dl_handle.is_null() {
            // SAFETY: `LiveWaylandClient::drop` disconnects the Wayland display before `WlLib`
            // drops, guaranteeing no Wayland proxies or callbacks remain active.
            unsafe {
                libc::dlclose(self.dl_handle);
            }
            self.dl_handle = ptr::null_mut();
        }
    }
}

/// Heap-pinned `xdg-shell` (v1..v2) and `cursor-shape-v1` (v1) protocol interface tables.
pub(crate) struct XdgShellTables {
    null_types: [*const WlInterface; 4],
    get_xdg_surface_types: [*const WlInterface; 2],
    get_toplevel_types: [*const WlInterface; 1],
    get_cursor_pointer_types: [*const WlInterface; 2],
    wm_base_requests: [WlMessage; 4],
    wm_base_events: [WlMessage; 1],
    surface_requests: [WlMessage; 5],
    surface_events: [WlMessage; 1],
    toplevel_requests: [WlMessage; 14],
    toplevel_events: [WlMessage; 2],
    cursor_manager_requests: [WlMessage; 2],
    cursor_device_requests: [WlMessage; 2],
    pub wm_base_iface: WlInterface,
    pub surface_iface: WlInterface,
    pub toplevel_iface: WlInterface,
    pub cursor_shape_manager_iface: WlInterface,
    pub cursor_shape_device_iface: WlInterface,
}

impl XdgShellTables {
    /// Allocates heap-pinned `xdg-shell` and `cursor-shape-v1` interface tables and returns an
    /// owning raw pointer (never wrapped back into `Box` until [`Self::destroy`] after
    /// `wl_display_disconnect`).
    pub(crate) fn new_raw(
        wl_surface_iface: *const WlInterface,
        wl_pointer_iface: *const WlInterface,
    ) -> *mut Self {
        let empty_msg = WlMessage {
            name: c"".as_ptr(),
            signature: c"".as_ptr(),
            types: ptr::null(),
        };
        let empty_iface = WlInterface {
            name: c"".as_ptr(),
            version: 2,
            method_count: 0,
            methods: ptr::null(),
            event_count: 0,
            events: ptr::null(),
        };
        let raw = Box::into_raw(Box::new(Self {
            null_types: [ptr::null(); 4],
            get_xdg_surface_types: [ptr::null(), wl_surface_iface],
            get_toplevel_types: [ptr::null()],
            get_cursor_pointer_types: [ptr::null(), wl_pointer_iface],
            wm_base_requests: [empty_msg; 4],
            wm_base_events: [empty_msg; 1],
            surface_requests: [empty_msg; 5],
            surface_events: [empty_msg; 1],
            toplevel_requests: [empty_msg; 14],
            toplevel_events: [empty_msg; 2],
            cursor_manager_requests: [empty_msg; 2],
            cursor_device_requests: [empty_msg; 2],
            wm_base_iface: empty_iface,
            surface_iface: WlInterface {
                name: c"xdg_surface".as_ptr(),
                ..empty_iface
            },
            toplevel_iface: WlInterface {
                name: c"xdg_toplevel".as_ptr(),
                ..empty_iface
            },
            cursor_shape_manager_iface: WlInterface {
                name: c"wp_cursor_shape_manager_v1".as_ptr(),
                version: 1,
                ..empty_iface
            },
            cursor_shape_device_iface: WlInterface {
                name: c"wp_cursor_shape_device_v1".as_ptr(),
                version: 1,
                ..empty_iface
            },
        }));

        // SAFETY: `raw` is a uniquely owned heap allocation; writing through raw pointers avoids
        // aliasing shared and mutable references while initializing self-referential tables.
        unsafe {
            let null_t = ptr::addr_of!((*raw).null_types).cast::<*const WlInterface>();
            (*raw).get_xdg_surface_types[0] = ptr::addr_of!((*raw).surface_iface);
            (*raw).get_toplevel_types[0] = ptr::addr_of!((*raw).toplevel_iface);
            (*raw).get_cursor_pointer_types[0] = ptr::addr_of!((*raw).cursor_shape_device_iface);
            let get_xdg_t = ptr::addr_of!((*raw).get_xdg_surface_types).cast::<*const WlInterface>();
            let get_top_t = ptr::addr_of!((*raw).get_toplevel_types).cast::<*const WlInterface>();
            let get_cur_t =
                ptr::addr_of!((*raw).get_cursor_pointer_types).cast::<*const WlInterface>();

            (*raw).wm_base_requests = [
                WlMessage { name: c"destroy".as_ptr(), signature: c"".as_ptr(), types: null_t },
                WlMessage { name: c"create_positioner".as_ptr(), signature: c"n".as_ptr(), types: null_t },
                WlMessage { name: c"get_xdg_surface".as_ptr(), signature: c"no".as_ptr(), types: get_xdg_t },
                WlMessage { name: c"pong".as_ptr(), signature: c"u".as_ptr(), types: null_t },
            ];
            (*raw).wm_base_events = [WlMessage {
                name: c"ping".as_ptr(),
                signature: c"u".as_ptr(),
                types: null_t,
            }];
            (*raw).surface_requests = [
                WlMessage { name: c"destroy".as_ptr(), signature: c"".as_ptr(), types: null_t },
                WlMessage { name: c"get_toplevel".as_ptr(), signature: c"n".as_ptr(), types: get_top_t },
                WlMessage { name: c"get_popup".as_ptr(), signature: c"n?oo".as_ptr(), types: null_t },
                WlMessage { name: c"set_window_geometry".as_ptr(), signature: c"iiii".as_ptr(), types: null_t },
                WlMessage { name: c"ack_configure".as_ptr(), signature: c"u".as_ptr(), types: null_t },
            ];
            (*raw).surface_events = [WlMessage {
                name: c"configure".as_ptr(),
                signature: c"u".as_ptr(),
                types: null_t,
            }];
            (*raw).toplevel_requests = [
                WlMessage { name: c"destroy".as_ptr(), signature: c"".as_ptr(), types: null_t },
                WlMessage { name: c"set_parent".as_ptr(), signature: c"?o".as_ptr(), types: null_t },
                WlMessage { name: c"set_title".as_ptr(), signature: c"s".as_ptr(), types: null_t },
                WlMessage { name: c"set_app_id".as_ptr(), signature: c"s".as_ptr(), types: null_t },
                WlMessage { name: c"show_window_menu".as_ptr(), signature: c"ouii".as_ptr(), types: null_t },
                WlMessage { name: c"move".as_ptr(), signature: c"ou".as_ptr(), types: null_t },
                WlMessage { name: c"resize".as_ptr(), signature: c"ouu".as_ptr(), types: null_t },
                WlMessage { name: c"set_max_size".as_ptr(), signature: c"ii".as_ptr(), types: null_t },
                WlMessage { name: c"set_min_size".as_ptr(), signature: c"ii".as_ptr(), types: null_t },
                WlMessage { name: c"set_maximized".as_ptr(), signature: c"".as_ptr(), types: null_t },
                WlMessage { name: c"unset_maximized".as_ptr(), signature: c"".as_ptr(), types: null_t },
                WlMessage { name: c"set_fullscreen".as_ptr(), signature: c"?o".as_ptr(), types: null_t },
                WlMessage { name: c"unset_fullscreen".as_ptr(), signature: c"".as_ptr(), types: null_t },
                WlMessage { name: c"set_minimized".as_ptr(), signature: c"".as_ptr(), types: null_t },
            ];
            (*raw).toplevel_events = [
                WlMessage { name: c"configure".as_ptr(), signature: c"iia".as_ptr(), types: null_t },
                WlMessage { name: c"close".as_ptr(), signature: c"".as_ptr(), types: null_t },
            ];
            (*raw).cursor_manager_requests = [
                WlMessage { name: c"destroy".as_ptr(), signature: c"".as_ptr(), types: null_t },
                WlMessage { name: c"get_pointer".as_ptr(), signature: c"no".as_ptr(), types: get_cur_t },
            ];
            (*raw).cursor_device_requests = [
                WlMessage { name: c"destroy".as_ptr(), signature: c"".as_ptr(), types: null_t },
                WlMessage { name: c"set_shape".as_ptr(), signature: c"uu".as_ptr(), types: null_t },
            ];
            (*raw).wm_base_iface = WlInterface {
                name: c"xdg_wm_base".as_ptr(),
                version: 2,
                method_count: 4,
                methods: ptr::addr_of!((*raw).wm_base_requests).cast(),
                event_count: 1,
                events: ptr::addr_of!((*raw).wm_base_events).cast(),
            };
            (*raw).surface_iface = WlInterface {
                name: c"xdg_surface".as_ptr(),
                version: 2,
                method_count: 5,
                methods: ptr::addr_of!((*raw).surface_requests).cast(),
                event_count: 1,
                events: ptr::addr_of!((*raw).surface_events).cast(),
            };
            (*raw).toplevel_iface = WlInterface {
                name: c"xdg_toplevel".as_ptr(),
                version: 2,
                method_count: 14,
                methods: ptr::addr_of!((*raw).toplevel_requests).cast(),
                event_count: 2,
                events: ptr::addr_of!((*raw).toplevel_events).cast(),
            };
            (*raw).cursor_shape_manager_iface = WlInterface {
                name: c"wp_cursor_shape_manager_v1".as_ptr(),
                version: 1,
                method_count: 2,
                methods: ptr::addr_of!((*raw).cursor_manager_requests).cast(),
                event_count: 0,
                events: ptr::null(),
            };
            (*raw).cursor_shape_device_iface = WlInterface {
                name: c"wp_cursor_shape_device_v1".as_ptr(),
                version: 1,
                method_count: 2,
                methods: ptr::addr_of!((*raw).cursor_device_requests).cast(),
                event_count: 0,
                events: ptr::null(),
            };
        }
        raw
    }

    /// Reclaims the allocation produced by [`Self::new_raw`].
    ///
    /// # Safety
    /// `raw` must have been returned by [`Self::new_raw`], must not be freed more than once,
    /// and no Wayland display or proxy referencing these tables may still be alive.
    pub(crate) unsafe fn destroy(raw: *mut Self) {
        if !raw.is_null() {
            // SAFETY: Caller guarantees exclusive ownership and no live Wayland references.
            unsafe { drop(Box::from_raw(raw)); }
        }
    }
}
