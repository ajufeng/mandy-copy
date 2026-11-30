//! Offline `XGameUiImpl` (`dfcd4649-4ff8-4043-ba07-35d607df98b0`) COM runtime class
//! (`extern "win64"`) and re-exports of [`super::store`] (`XStoreImpl`).

use std::ptr;

use vk_d3d12x::{E_FAIL, E_INVALIDARG, E_POINTER, Guid, HResult, S_OK};

use crate::abi::{hle_ffi_guard, read_ascii_z};
use crate::xgameruntime::{E_ABORT, XAsyncBlock};
use crate::xgameruntime_api::threading::{
    finish_async, finish_async_bytes, get_async_typed_result, xasync_get_result,
    xasync_get_result_size,
};
use crate::xgameruntime_api::{
    RuntimeBinding, RuntimeObject, RuntimeVtable, put_out, runtime_add_ref,
    runtime_query_interface, runtime_release,
};
pub use super::store::{
    CLSID_XSTORE, IID_XSTORE_2, IID_XSTORE_3, IID_XSTORE_4,
    IID_XSTORE_5, IID_XSTORE_6, STORE_OBJECT,
};

type This = *const RuntimeObject;

/// `XGameUiImpl` class GUID (`dfcd4649-4ff8-4043-ba07-35d607df98b0`).
pub const CLSID_XGAMEUI: Guid = Guid::new(
    0xdfcd_4649,
    0x4ff8,
    0x4043,
    [0xba, 0x07, 0x35, 0xd6, 0x07, 0xdf, 0x98, 0xb0],
);
pub const IID_XGAMEUI_1: Guid = Guid::new(
    0x6eea_a73e,
    0x9669,
    0x43ad,
    [0xa2, 0xc7, 0xd0, 0xda, 0x4e, 0x1f, 0x50, 0xa1],
);
pub const IID_XGAMEUI_2: Guid = Guid::new(
    0x36a0_3122,
    0x9ea3,
    0x4a3a,
    [0xa8, 0xa4, 0x89, 0x9c, 0xfd, 0x85, 0xd7, 0xdb],
);
pub const IID_XGAMEUI_3: Guid = Guid::new(
    0xade7_eba1,
    0x2093,
    0x42ce,
    [0xa5, 0x44, 0xa5, 0x23, 0xa6, 0x67, 0x90, 0xe0],
);
pub const IID_XGAMEUI_4: Guid = Guid::new(
    0xeaf6_69df,
    0x5542,
    0x4590,
    [0x99, 0xa3, 0x8d, 0xc0, 0x61, 0xf8, 0x37, 0xcc],
);

// ============================================================================
// XGameUiImpl (Auto-Completing Offline Dialogs)
// ============================================================================

const UI_MAX_TEXT_LENGTH: u32 = 1024;
const UI_INPUT_SCOPE_PASSWORD: u32 = 31;

static ID_UI_MESSAGE: u8 = 0;
static ID_UI_INVITE: u8 = 0;
static ID_UI_PROFILE: u8 = 0;
static ID_UI_ACHIEVEMENTS: u8 = 0;
static ID_UI_PICKER: u8 = 0;
static ID_UI_ERROR: u8 = 0;
static ID_UI_TEXT: u8 = 0;

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn ui_message_dialog_async(
    _: This,
    block: *mut XAsyncBlock,
    _title: *const u8,
    _content: *const u8,
    _first: *const u8,
    _second: *const u8,
    _third: *const u8,
    default_button: u32,
    _cancel_button: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if block.is_null() {
            return E_POINTER;
        }
        if default_button > 2 {
            return E_INVALIDARG;
        }
        finish_async_bytes(
            block,
            (&raw const ID_UI_MESSAGE).cast(),
            Ok(default_button.to_le_bytes().to_vec()),
        )
    })
}

unsafe extern "win64" fn ui_message_dialog_result(
    _: This,
    block: *mut XAsyncBlock,
    out_button: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out_button.is_null() || !out_button.is_aligned() {
            return E_POINTER;
        }
        get_async_typed_result(block, (&raw const ID_UI_MESSAGE).cast(), out_button)
    })
}

unsafe extern "win64" fn ui_send_invite_async(
    _: This,
    block: *mut XAsyncBlock,
    _user: usize,
    _session: *const u8,
    _scid: *const u8,
    _template: *const u8,
    _context: *const u8,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        finish_async(block, (&raw const ID_UI_INVITE).cast(), E_ABORT)
    })
}

unsafe extern "win64" fn ui_send_invite_result(_: This, block: *mut XAsyncBlock) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        xasync_get_result(
            block,
            (&raw const ID_UI_INVITE).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    })
}

unsafe extern "win64" fn ui_profile_card_async(
    _: This,
    block: *mut XAsyncBlock,
    _user: usize,
    _xuid: u64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        finish_async(block, (&raw const ID_UI_PROFILE).cast(), S_OK)
    })
}

unsafe extern "win64" fn ui_profile_card_result(_: This, block: *mut XAsyncBlock) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        xasync_get_result(
            block,
            (&raw const ID_UI_PROFILE).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    })
}

unsafe extern "win64" fn ui_achievements_async(
    _: This,
    block: *mut XAsyncBlock,
    _user: usize,
    _title_id: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        finish_async(block, (&raw const ID_UI_ACHIEVEMENTS).cast(), S_OK)
    })
}

unsafe extern "win64" fn ui_achievements_result(_: This, block: *mut XAsyncBlock) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        xasync_get_result(
            block,
            (&raw const ID_UI_ACHIEVEMENTS).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn ui_player_picker_async(
    _: This,
    block: *mut XAsyncBlock,
    _user: usize,
    _prompt: *const u8,
    _select_from_count: u32,
    _select_from: *const u64,
    _preselected_count: u32,
    _preselected: *const u64,
    _min_count: u32,
    _max_count: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        finish_async(block, (&raw const ID_UI_PICKER).cast(), E_ABORT)
    })
}

unsafe extern "win64" fn ui_player_picker_count(
    _: This,
    block: *mut XAsyncBlock,
    _out: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        xasync_get_result(
            block,
            (&raw const ID_UI_PICKER).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    })
}

unsafe extern "win64" fn ui_player_picker_result(
    _: This,
    block: *mut XAsyncBlock,
    _count: u32,
    _buf: *mut u64,
    _used: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        xasync_get_result(
            block,
            (&raw const ID_UI_PICKER).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    })
}

unsafe extern "win64" fn ui_error_dialog_async(
    _: This,
    block: *mut XAsyncBlock,
    error_code: HResult,
    context: *const u8,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if block.is_null() {
            return E_POINTER;
        }
        // SAFETY: Bounded NUL-terminated ASCII read.
        let ctx = unsafe { read_ascii_z(context, 256) }.unwrap_or_default();
        tracing::warn!(
            hr = format_args!("{:#010x}", error_code as u32),
            context = %ctx,
            "XGameUiShowErrorDialogAsync auto-dismissed (offline)"
        );
        finish_async(block, (&raw const ID_UI_ERROR).cast(), S_OK)
    })
}

unsafe extern "win64" fn ui_error_dialog_result(_: This, block: *mut XAsyncBlock) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        xasync_get_result(
            block,
            (&raw const ID_UI_ERROR).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    })
}

unsafe extern "win64" fn ui_set_notification_position_hint(_: This, _position: u32) -> HResult {
    S_OK
}

unsafe extern "win64" fn ui_text_entry_async(
    _: This,
    block: *mut XAsyncBlock,
    _title: *const u8,
    _description: *const u8,
    default_text: *const u8,
    input_scope: u32,
    max_length: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if block.is_null() {
            return E_POINTER;
        }
        let limit = if max_length == 0 || input_scope == UI_INPUT_SCOPE_PASSWORD {
            UI_MAX_TEXT_LENGTH
        } else {
            max_length.min(UI_MAX_TEXT_LENGTH)
        };
        // SAFETY: Bounded NUL-terminated ASCII/UTF-8 read.
        let text = unsafe { read_ascii_z(default_text, 4096) }.unwrap_or_default();
        let clipped: String = text.chars().take(limit as usize).collect();
        let mut bytes = clipped.into_bytes();
        bytes.push(0);
        finish_async_bytes(block, (&raw const ID_UI_TEXT).cast(), Ok(bytes))
    })
}

unsafe extern "win64" fn ui_text_entry_size(
    _: This,
    block: *mut XAsyncBlock,
    out_size: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let mut sz = 0usize;
        let hr = xasync_get_result_size(block, &mut sz);
        if hr < 0 {
            return hr;
        }
        put_out(out_size, sz as u32)
    })
}

unsafe extern "win64" fn ui_text_entry_result(
    _: This,
    block: *mut XAsyncBlock,
    size: u32,
    buffer: *mut u8,
    used: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let mut written = 0usize;
        let hr = xasync_get_result(
            block,
            (&raw const ID_UI_TEXT).cast(),
            size as usize,
            buffer.cast(),
            &mut written,
        );
        if hr < 0 || used.is_null() {
            return hr;
        }
        put_out(used, written as u32)
    })
}

static GAMEUI_VTABLE: RuntimeVtable<20> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    ui_message_dialog_async as *const (),         // 3: XGameUiShowMessageDialogAsync
    ui_message_dialog_result as *const (),        // 4: XGameUiShowMessageDialogResult
    ui_send_invite_async as *const (),            // 5: XGameUiShowSendGameInviteAsync
    ui_send_invite_result as *const (),           // 6: XGameUiShowSendGameInviteResult
    ui_profile_card_async as *const (),           // 7: XGameUiShowPlayerProfileCardAsync
    ui_profile_card_result as *const (),          // 8: XGameUiShowPlayerProfileCardResult
    ui_achievements_async as *const (),           // 9: XGameUiShowAchievementsAsync
    ui_achievements_result as *const (),          // 10: XGameUiShowAchievementsResult
    ui_player_picker_async as *const (),          // 11: XGameUiShowPlayerPickerAsync
    ui_player_picker_count as *const (),          // 12: XGameUiShowPlayerPickerResultCount
    ui_player_picker_result as *const (),         // 13: XGameUiShowPlayerPickerResult
    ui_error_dialog_async as *const (),           // 14: XGameUiShowErrorDialogAsync
    ui_error_dialog_result as *const (),          // 15: XGameUiShowErrorDialogResult
    ui_set_notification_position_hint as *const (), // 16: XGameUiSetNotificationPositionHint
    ui_text_entry_async as *const (),             // 17: XGameUiShowTextEntryAsync
    ui_text_entry_size as *const (),              // 18: XGameUiShowTextEntryResultSize
    ui_text_entry_result as *const (),            // 19: XGameUiShowTextEntryResult
]);

const GAMEUI_IIDS: &[Guid] = &[
    IID_XGAMEUI_1,
    IID_XGAMEUI_2,
    IID_XGAMEUI_3,
    IID_XGAMEUI_4,
];

pub static GAMEUI_OBJECT: RuntimeObject =
    RuntimeObject::new("game_ui", CLSID_XGAMEUI, GAMEUI_IIDS, &GAMEUI_VTABLE);

pub const BINDINGS: &[RuntimeBinding] = &[
    (CLSID_XSTORE, CLSID_XSTORE, &STORE_OBJECT),
    (CLSID_XSTORE, IID_XSTORE_2, &STORE_OBJECT),
    (CLSID_XSTORE, IID_XSTORE_3, &STORE_OBJECT),
    (CLSID_XSTORE, IID_XSTORE_4, &STORE_OBJECT),
    (CLSID_XSTORE, IID_XSTORE_5, &STORE_OBJECT),
    (CLSID_XSTORE, IID_XSTORE_6, &STORE_OBJECT),
    (CLSID_XGAMEUI, CLSID_XGAMEUI, &GAMEUI_OBJECT),
    (CLSID_XGAMEUI, IID_XGAMEUI_1, &GAMEUI_OBJECT),
    (CLSID_XGAMEUI, IID_XGAMEUI_2, &GAMEUI_OBJECT),
    (CLSID_XGAMEUI, IID_XGAMEUI_3, &GAMEUI_OBJECT),
    (CLSID_XGAMEUI, IID_XGAMEUI_4, &GAMEUI_OBJECT),
];
