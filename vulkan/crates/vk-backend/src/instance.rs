//! Dynamic Vulkan loader (`ash::Entry`) and `VkInstance` management (`VulkanInstance`).
//!
//! Zero mandatory Windows OS dependencies; Wayland-only on Linux (zero X11/XCB/XWayland),
//! Win32 on Windows, and 0 surface extensions in headless mode.

use std::collections::BTreeSet;
use std::ffi::{CStr, CString, c_void};
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use parking_lot::Mutex;

use crate::caps::{KHR_SURFACE_MAINTENANCE1_NAME, c_char_array_to_str};
use crate::error::{BackendError, VkResultExt};

/// Which `surface_maintenance1` instance extension variant is active on [`VulkanInstance`].
///
/// `VK_KHR_surface_maintenance1` and `VK_EXT_surface_maintenance1` are strictly mutually
/// exclusive and both require `VK_KHR_get_surface_capabilities2`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SurfaceMaintenance1Variant {
    /// Neither `VK_KHR_surface_maintenance1` nor `VK_EXT_surface_maintenance1` is enabled.
    #[default]
    None,
    /// `VK_KHR_surface_maintenance1` is enabled (preferred over EXT).
    Khr,
    /// `VK_EXT_surface_maintenance1` is enabled (mutually-exclusive fallback).
    Ext,
}

/// Selects the spec-valid `surface_maintenance1` instance extension variant from `avail_exts`.
///
/// Strictly requires `get_surface_capabilities2_enabled == true` and prefers KHR over EXT.
pub fn select_surface_maintenance1(
    avail_exts: &BTreeSet<String>,
    get_surface_capabilities2_enabled: bool,
) -> SurfaceMaintenance1Variant {
    if !get_surface_capabilities2_enabled {
        return SurfaceMaintenance1Variant::None;
    }
    if KHR_SURFACE_MAINTENANCE1_NAME
        .to_str()
        .is_ok_and(|s| avail_exts.contains(s))
    {
        SurfaceMaintenance1Variant::Khr
    } else if vk::EXT_SURFACE_MAINTENANCE1_NAME
        .to_str()
        .is_ok_and(|s| avail_exts.contains(s))
    {
        SurfaceMaintenance1Variant::Ext
    } else {
        SurfaceMaintenance1Variant::None
    }
}

/// Environment variable enabling `VK_LAYER_KHRONOS_validation` + `VK_EXT_debug_utils`.
pub const ENV_VK_VALIDATION: &str = "LEONIDA_VK_VALIDATION";

/// Standard Khronos validation layer name.
pub const VALIDATION_LAYER_NAME: &CStr = c"VK_LAYER_KHRONOS_validation";

/// Maximum captured debug-utils messages retained in memory for diagnostics/tests.
const MAX_CAPTURED_MESSAGES: usize = 64;

/// Presentation surface mode requested at `VkInstance` creation.
///
/// Linux builds strictly support headless or Wayland (`VK_KHR_wayland_surface`) —
/// X11, XCB, and XWayland are intentionally omitted (native Linux plan §7.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SurfaceMode {
    /// Zero WSI surface extensions (offscreen / CI / compute-only).
    #[default]
    Headless,
    /// Native Linux Wayland (`VK_KHR_surface` + `VK_KHR_wayland_surface`).
    Wayland,
    /// Native Windows Win32 (`VK_KHR_surface` + `VK_KHR_win32_surface`).
    Win32,
}

impl SurfaceMode {
    /// Returns the required Vulkan instance extensions for this surface mode on the
    /// current target OS, or an error if the mode is unsupported on this platform.
    pub fn required_extensions(self) -> Result<&'static [&'static CStr], BackendError> {
        match self {
            Self::Headless => Ok(&[]),
            Self::Wayland => {
                #[cfg(target_os = "linux")]
                {
                    Ok(&[ash::khr::surface::NAME, ash::khr::wayland_surface::NAME])
                }
                #[cfg(not(target_os = "linux"))]
                {
                    Err(BackendError::UnsupportedSurfaceMode("wayland"))
                }
            }
            Self::Win32 => {
                #[cfg(windows)]
                {
                    Ok(&[ash::khr::surface::NAME, ash::khr::win32_surface::NAME])
                }
                #[cfg(not(windows))]
                {
                    Err(BackendError::UnsupportedSurfaceMode("win32"))
                }
            }
        }
    }
}

/// Validation layer activation mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ValidationMode {
    /// Enable if `LEONIDA_VK_VALIDATION=1` or `VK_INSTANCE_LAYERS` contains
    /// `VK_LAYER_KHRONOS_validation`.
    #[default]
    Auto,
    /// Enable validation if the Khronos validation layer is installed (or already loaded).
    Enabled,
    /// Require the Khronos validation layer to be installed; fail init if absent.
    Required,
    /// Do not request the validation layer or debug messenger.
    Disabled,
}

/// Configuration for [`VulkanInstance::new`].
#[derive(Clone, Debug)]
pub struct InstanceConfig {
    /// Application name reported in `VkApplicationInfo`.
    pub app_name: String,
    /// Target Vulkan API version (defaults to `VK_API_VERSION_1_3`).
    pub api_version: u32,
    /// Surface mode (`Headless`, `Wayland` on Linux, `Win32` on Windows).
    pub surface_mode: SurfaceMode,
    /// Validation layer + `VK_EXT_debug_utils` policy.
    pub validation: ValidationMode,
    /// Enable `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` when validation
    /// and `VK_EXT_validation_features` are available.
    pub synchronization_validation: bool,
    /// Request `VK_EXT_swapchain_colorspace` if available when `surface_mode != Headless`.
    pub request_swapchain_colorspace: bool,
}

impl Default for InstanceConfig {
    fn default() -> Self {
        Self {
            app_name: "leonida-vk".to_owned(),
            api_version: vk::make_api_version(0, 1, 4, 0),
            surface_mode: SurfaceMode::Headless,
            validation: ValidationMode::Auto,
            synchronization_validation: false,
            request_swapchain_colorspace: true,
        }
    }
}

struct ValidationState {
    error_count: AtomicU64,
    warning_count: AtomicU64,
    captured_errors: Mutex<Vec<String>>,
}

impl ValidationState {
    fn new() -> Self {
        Self {
            error_count: AtomicU64::new(0),
            warning_count: AtomicU64::new(0),
            captured_errors: Mutex::new(Vec::new()),
        }
    }
}

/// Owned Vulkan loader (`ash::Entry`), `ash::Instance`, and optional `VK_EXT_debug_utils`
/// validation messenger with atomic error counting.
pub struct VulkanInstance {
    entry: ash::Entry,
    instance: ash::Instance,
    surface_mode: SurfaceMode,
    api_version: u32,
    validation_active: bool,
    sync_validation_active: bool,
    swapchain_colorspace_enabled: bool,
    get_surface_capabilities2_enabled: bool,
    surface_maintenance1: SurfaceMaintenance1Variant,
    debug_utils: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: vk::DebugUtilsMessengerEXT,
    /// Boxed state pointed to by debug-utils `pUserData`.
    /// Freed strictly AFTER `destroy_debug_utils_messenger` AND `destroy_instance` in `Drop`.
    validation_state: *mut ValidationState,
}

// SAFETY: `VulkanInstance` owns immutable Vulkan handles and an atomic/mutex-protected
// `ValidationState` allocation that outlives both the messenger and the instance.
unsafe impl Send for VulkanInstance {}
// SAFETY: All `ash::Instance` and `ValidationState` accesses are thread-safe or synchronized.
unsafe impl Sync for VulkanInstance {}

impl VulkanInstance {
    /// Dynamically loads `libvulkan` via `ash::Entry::load()` and creates a `VkInstance`.
    pub fn new(config: &InstanceConfig) -> Result<Self, BackendError> {
        // SAFETY: Loads the system Vulkan loader shared library (`libvulkan.so.1` / `vulkan-1.dll`).
        let entry = unsafe { ash::Entry::load() }.map_err(|e| BackendError::Loader(e.to_string()))?;

        // Require at least Vulkan 1.1 loader (for GetPhysicalDeviceProperties2 / Features2).
        // Never clamp a 1.0 loader upward to 1.1 (SHOULD-FIX #1).
        // SAFETY: Valid `ash::Entry` loader.
        let loader_version = unsafe {
            entry
                .try_enumerate_instance_version()
                .vk_ctx("vkEnumerateInstanceVersion")?
                .unwrap_or(vk::API_VERSION_1_0)
        };
        if loader_version < vk::API_VERSION_1_1 {
            return Err(BackendError::UnsupportedCapability(format!(
                "Vulkan loader version {}.{}.{} is below required minimum 1.1.0",
                vk::api_version_major(loader_version),
                vk::api_version_minor(loader_version),
                vk::api_version_patch(loader_version),
            )));
        }
        let target_api_version = config.api_version.min(loader_version);

        // Enumerate available instance extensions and layers.
        // SAFETY: Valid `ash::Entry` loader.
        let avail_ext_props = unsafe {
            entry
                .enumerate_instance_extension_properties(None)
                .vk_ctx("vkEnumerateInstanceExtensionProperties")?
        };
        let mut avail_exts = BTreeSet::new();
        for ext in &avail_ext_props {
            if let Ok(name) = c_char_array_to_str(&ext.extension_name) {
                avail_exts.insert(name.to_owned());
            }
        }

        // SAFETY: Valid `ash::Entry` loader.
        let avail_layer_props = unsafe {
            entry
                .enumerate_instance_layer_properties()
                .vk_ctx("vkEnumerateInstanceLayerProperties")?
        };
        let mut avail_layers = BTreeSet::new();
        for layer in &avail_layer_props {
            if let Ok(name) = c_char_array_to_str(&layer.layer_name) {
                avail_layers.insert(name.to_owned());
            }
        }

        // Required surface extensions (Wayland-only on Linux, Win32 on Windows, none for Headless).
        let required_surface_exts = config.surface_mode.required_extensions()?;
        let mut enabled_exts: Vec<*const std::ffi::c_char> = Vec::new();
        for &ext in required_surface_exts {
            let name = ext.to_str().unwrap_or("");
            if !avail_exts.contains(name) {
                return Err(BackendError::MissingExtension {
                    name: name.to_owned(),
                });
            }
            enabled_exts.push(ext.as_ptr());
        }

        let mut swapchain_colorspace_enabled = false;
        let mut get_surface_capabilities2_enabled = false;
        let mut surface_maintenance1 = SurfaceMaintenance1Variant::None;
        if config.surface_mode != SurfaceMode::Headless {
            if config.request_swapchain_colorspace {
                let cs_name = vk::EXT_SWAPCHAIN_COLORSPACE_NAME;
                if cs_name
                    .to_str()
                    .map(|s| avail_exts.contains(s))
                    .unwrap_or(false)
                {
                    enabled_exts.push(cs_name.as_ptr());
                    swapchain_colorspace_enabled = true;
                }
            }
            if vk::KHR_GET_SURFACE_CAPABILITIES2_NAME
                .to_str()
                .is_ok_and(|s| avail_exts.contains(s))
            {
                enabled_exts.push(vk::KHR_GET_SURFACE_CAPABILITIES2_NAME.as_ptr());
                get_surface_capabilities2_enabled = true;
            }
            surface_maintenance1 =
                select_surface_maintenance1(&avail_exts, get_surface_capabilities2_enabled);
            match surface_maintenance1 {
                SurfaceMaintenance1Variant::Khr => {
                    enabled_exts.push(KHR_SURFACE_MAINTENANCE1_NAME.as_ptr());
                }
                SurfaceMaintenance1Variant::Ext => {
                    enabled_exts.push(vk::EXT_SURFACE_MAINTENANCE1_NAME.as_ptr());
                }
                SurfaceMaintenance1Variant::None => {}
            }
        }

        // Determine validation layer activation.
        let env_validation = env_flag_enabled(ENV_VK_VALIDATION)
            || env_contains_validation_layer("VK_INSTANCE_LAYERS");
        let want_validation = match config.validation {
            ValidationMode::Auto => env_validation,
            ValidationMode::Enabled | ValidationMode::Required => true,
            ValidationMode::Disabled => false,
        };

        let validation_layer_str = VALIDATION_LAYER_NAME.to_str().unwrap_or("");
        let has_validation_layer = avail_layers.contains(validation_layer_str);
        if config.validation == ValidationMode::Required && !has_validation_layer {
            return Err(BackendError::MissingLayer {
                name: validation_layer_str.to_owned(),
            });
        }

        let mut enabled_layers: Vec<*const std::ffi::c_char> = Vec::new();
        let validation_active = want_validation && has_validation_layer;
        if validation_active {
            enabled_layers.push(VALIDATION_LAYER_NAME.as_ptr());
            // `VK_EXT_validation_features` (and sometimes `VK_EXT_debug_utils`) is provided by
            // `VK_LAYER_KHRONOS_validation`, not the core ICD list (`None`). Enumerate layer
            // extensions explicitly so Synchronization Validation actually activates (MUST-FIX #3).
            // SAFETY: Valid `ash::Entry` loader and verified layer name.
            let layer_exts =
                unsafe { entry.enumerate_instance_extension_properties(Some(VALIDATION_LAYER_NAME)) };
            if let Ok(layer_exts) = layer_exts {
                for ext in &layer_exts {
                    if let Ok(name) = c_char_array_to_str(&ext.extension_name) {
                        avail_exts.insert(name.to_owned());
                    }
                }
            }
        }

        let has_debug_utils = ash::ext::debug_utils::NAME
            .to_str()
            .map(|s| avail_exts.contains(s))
            .unwrap_or(false);
        // Always enable `VK_EXT_debug_utils` whenever offered so RenderDoc/PIX object labels and
        // queue/command markers work in non-validation runs too; only attach a validation
        // messenger when `want_validation` is true.
        let enable_debug_utils = has_debug_utils;
        let enable_debug_messenger = want_validation && enable_debug_utils;
        if enable_debug_utils {
            enabled_exts.push(ash::ext::debug_utils::NAME.as_ptr());
        }

        let has_validation_features_ext = vk::EXT_VALIDATION_FEATURES_NAME
            .to_str()
            .map(|s| avail_exts.contains(s))
            .unwrap_or(false);
        let enable_sync_validation =
            validation_active && config.synchronization_validation && has_validation_features_ext;
        if enable_sync_validation {
            enabled_exts.push(vk::EXT_VALIDATION_FEATURES_NAME.as_ptr());
        }

        let validation_state = Box::into_raw(Box::new(ValidationState::new()));

        let app_name_c =
            CString::new(config.app_name.as_str()).unwrap_or_else(|_| CString::new("leonida-vk").unwrap());
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name_c)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"leonida-vulkan-rs")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(target_api_version);

        let mut messenger_ci = build_messenger_create_info(validation_state);
        let sync_enables = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut validation_features_ci =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&sync_enables);

        let mut create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&enabled_exts)
            .enabled_layer_names(&enabled_layers);
        if enable_debug_messenger {
            create_info = create_info.push_next(&mut messenger_ci);
        }
        if enable_sync_validation {
            create_info = create_info.push_next(&mut validation_features_ci);
        }

        // SAFETY: `create_info` and all chained structs remain valid for the duration of the call;
        // `validation_state` outlives both `create_instance` and `destroy_instance`.
        let instance = match unsafe { entry.create_instance(&create_info, None) } {
            Ok(inst) => inst,
            Err(res) => {
                // SAFETY: `create_instance` failed; no messenger or instance references `validation_state`.
                unsafe { drop(Box::from_raw(validation_state)) };
                return Err(BackendError::vk("vkCreateInstance", res));
            }
        };

        let (debug_utils, debug_messenger) = if enable_debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            if enable_debug_messenger {
                let persistent_ci = build_messenger_create_info(validation_state);
                // SAFETY: `instance` is valid and `validation_state` outlives `debug_messenger`.
                match unsafe { loader.create_debug_utils_messenger(&persistent_ci, None) } {
                    Ok(messenger) => (Some(loader), messenger),
                    Err(res) => {
                        // SAFETY: Clean teardown of partially constructed instance before freeing state.
                        unsafe {
                            instance.destroy_instance(None);
                            drop(Box::from_raw(validation_state));
                        }
                        return Err(BackendError::vk("vkCreateDebugUtilsMessengerEXT", res));
                    }
                }
            } else {
                (Some(loader), vk::DebugUtilsMessengerEXT::null())
            }
        } else {
            (None, vk::DebugUtilsMessengerEXT::null())
        };

        Ok(Self {
            entry,
            instance,
            surface_mode: config.surface_mode,
            api_version: target_api_version,
            validation_active,
            sync_validation_active: enable_sync_validation,
            swapchain_colorspace_enabled,
            get_surface_capabilities2_enabled,
            surface_maintenance1,
            debug_utils,
            debug_messenger,
            validation_state,
        })
    }

    /// Returns the dynamic Vulkan loader entry table.
    #[inline]
    pub fn entry(&self) -> &ash::Entry {
        &self.entry
    }

    /// Returns the underlying `ash::Instance`.
    #[inline]
    pub fn raw(&self) -> &ash::Instance {
        &self.instance
    }

    /// Returns the configured [`SurfaceMode`].
    #[inline]
    pub fn surface_mode(&self) -> SurfaceMode {
        self.surface_mode
    }

    /// Returns the negotiated Vulkan instance API version.
    #[inline]
    pub fn api_version(&self) -> u32 {
        self.api_version
    }

    /// Returns `true` if `VK_LAYER_KHRONOS_validation` was activated.
    #[inline]
    pub fn is_validation_active(&self) -> bool {
        self.validation_active
    }

    /// Returns `true` if `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` is active.
    #[inline]
    pub fn is_sync_validation_active(&self) -> bool {
        self.sync_validation_active
    }

    /// Returns `true` if `VK_EXT_swapchain_colorspace` is enabled on this instance.
    #[inline]
    pub fn is_swapchain_colorspace_enabled(&self) -> bool {
        self.swapchain_colorspace_enabled
    }

    /// Returns `true` if `VK_KHR_get_surface_capabilities2` is enabled on this instance.
    #[inline]
    pub fn is_get_surface_capabilities2_enabled(&self) -> bool {
        self.get_surface_capabilities2_enabled
    }

    /// Returns which `surface_maintenance1` instance extension variant (`None`, `Khr`, or `Ext`)
    /// is enabled on this instance.
    #[inline]
    pub fn surface_maintenance1(&self) -> SurfaceMaintenance1Variant {
        self.surface_maintenance1
    }

    /// Returns `true` if `VK_EXT_debug_utils` is enabled on this instance (including when
    /// validation is disabled, enabling RenderDoc/PIX object labels and markers).
    #[inline]
    pub fn is_debug_utils_enabled(&self) -> bool {
        self.debug_utils.is_some()
    }

    /// Returns `true` if a `VkDebugUtilsMessengerEXT` validation callback is registered.
    #[inline]
    pub fn is_debug_messenger_active(&self) -> bool {
        self.debug_messenger != vk::DebugUtilsMessengerEXT::null()
    }

    /// Returns the loaded `VK_EXT_debug_utils` instance loader when enabled.
    #[inline]
    pub fn debug_utils(&self) -> Option<&ash::ext::debug_utils::Instance> {
        self.debug_utils.as_ref()
    }

    /// Returns the atomic count of Vulkan validation error messages observed so far.
    #[inline]
    pub fn validation_error_count(&self) -> u64 {
        // SAFETY: `validation_state` is valid for the entire lifetime of `self`.
        unsafe { (*self.validation_state).error_count.load(Ordering::Acquire) }
    }

    /// Returns the atomic count of Vulkan validation warning messages observed so far.
    #[inline]
    pub fn validation_warning_count(&self) -> u64 {
        // SAFETY: `validation_state` is valid for the entire lifetime of `self`.
        unsafe { (*self.validation_state).warning_count.load(Ordering::Acquire) }
    }

    /// Returns a snapshot of captured validation error strings (bounded to 64 entries).
    pub fn validation_errors(&self) -> Vec<String> {
        // SAFETY: `validation_state` is valid for the entire lifetime of `self`.
        unsafe { (*self.validation_state).captured_errors.lock().clone() }
    }

    /// Resets validation error/warning counters and clears captured messages.
    pub fn reset_validation_counters(&self) {
        // SAFETY: `validation_state` is valid for the entire lifetime of `self`.
        let state = unsafe { &*self.validation_state };
        state.error_count.store(0, Ordering::Release);
        state.warning_count.store(0, Ordering::Release);
        state.captured_errors.lock().clear();
    }

    /// Enumerates physical devices visible to this instance.
    pub fn enumerate_physical_devices(&self) -> Result<Vec<vk::PhysicalDevice>, BackendError> {
        // SAFETY: `self.instance` is valid.
        unsafe {
            self.instance
                .enumerate_physical_devices()
                .vk_ctx("vkEnumeratePhysicalDevices")
        }
    }
}

impl Drop for VulkanInstance {
    fn drop(&mut self) {
        // Teardown order:
        // 1. Destroy persistent debug messenger (if created).
        // 2. Destroy VkInstance (which may still invoke the InstanceCreateInfo pNext messenger).
        // 3. Free `validation_state` strictly AFTER `destroy_instance` completes.
        if let Some(ref debug_utils) = self.debug_utils
            && self.debug_messenger != vk::DebugUtilsMessengerEXT::null()
        {
            // SAFETY: `debug_messenger` was created from `self.instance` and is destroyed once.
            unsafe {
                debug_utils.destroy_debug_utils_messenger(self.debug_messenger, None);
            }
            self.debug_messenger = vk::DebugUtilsMessengerEXT::null();
        }
        // SAFETY: All child `VulkanDevice` instances hold `Arc<VulkanInstance>` so `self.instance`
        // has no remaining live children when `Drop` runs.
        unsafe {
            self.instance.destroy_instance(None);
        }
        if !self.validation_state.is_null() {
            // SAFETY: No Vulkan handle or callback can reference `validation_state` after
            // `destroy_instance` returns.
            unsafe {
                drop(Box::from_raw(self.validation_state));
            }
            self.validation_state = std::ptr::null_mut();
        }
    }
}

fn build_messenger_create_info(
    state: *mut ValidationState,
) -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(debug_utils_callback))
        .user_data(state.cast::<c_void>())
}

unsafe extern "system" fn debug_utils_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _message_types: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    p_user_data: *mut c_void,
) -> vk::Bool32 {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_user_data.is_null() || p_callback_data.is_null() {
            return;
        }
        // SAFETY: `p_user_data` points to `ValidationState` owned by `VulkanInstance` for the
        // full lifetime of both the messenger and instance.
        let state = unsafe { &*(p_user_data.cast::<ValidationState>()) };
        // SAFETY: `p_callback_data` is provided by the Vulkan validation layer for this callback.
        let cb_data = unsafe { &*p_callback_data };

        let message = if !cb_data.p_message.is_null() {
            // SAFETY: Vulkan guarantees `p_message` is a NUL-terminated UTF-8/ASCII C string.
            unsafe { CStr::from_ptr(cb_data.p_message) }
                .to_string_lossy()
                .into_owned()
        } else {
            String::from("<empty validation message>")
        };

        if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
            state.error_count.fetch_add(1, Ordering::AcqRel);
            tracing::error!(target: "vk_validation", "{message}");
            let mut guard = state.captured_errors.lock();
            if guard.len() < MAX_CAPTURED_MESSAGES {
                guard.push(message);
            }
        } else if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
            state.warning_count.fetch_add(1, Ordering::AcqRel);
            tracing::warn!(target: "vk_validation", "{message}");
        }
    }));

    vk::FALSE
}

fn env_flag_enabled(var: &str) -> bool {
    std::env::var(var)
        .ok()
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn env_contains_validation_layer(var: &str) -> bool {
    std::env::var(var)
        .ok()
        .map(|v| v.contains("VK_LAYER_KHRONOS_validation"))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_requires_zero_surface_extensions() {
        let exts = SurfaceMode::Headless
            .required_extensions()
            .expect("headless must succeed on all platforms");
        assert!(exts.is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_surface_mode_is_wayland_only() {
        let exts = SurfaceMode::Wayland
            .required_extensions()
            .expect("wayland supported on linux");
        assert_eq!(exts.len(), 2);
        assert_eq!(exts[0], ash::khr::surface::NAME);
        assert_eq!(exts[1], ash::khr::wayland_surface::NAME);
        assert!(SurfaceMode::Win32.required_extensions().is_err());
    }

    #[cfg(windows)]
    #[test]
    fn windows_surface_mode_is_win32_only() {
        let exts = SurfaceMode::Win32
            .required_extensions()
            .expect("win32 supported on windows");
        assert_eq!(exts.len(), 2);
        assert_eq!(exts[0], ash::khr::surface::NAME);
        assert_eq!(exts[1], ash::khr::win32_surface::NAME);
        assert!(SurfaceMode::Wayland.required_extensions().is_err());
    }
}
