//! Leonida: the keyboard and mouse as the title's pad, in Grand Theft Auto V's PC layout.
//!
//! The title reads an Xbox pad only, and a pad button means different things on foot and in a vehicle: the right
//! trigger shoots on foot and accelerates in a car, the left trigger aims and brakes. One table of keys cannot be
//! a PC layout then (W would have to be the left stick and the right trigger at once), so there are two, one on
//! foot and one in a vehicle (`SHARED` with `FOOT_ONLY` or with `VEHICLE_ONLY`), and which one counts follows what
//! the player is in ([`PlayerContext`]): told from outside with [`set_player_context`] (the runtime reads it from
//! the title), and while nobody tells, the on-foot table with Caps Lock as the switch to the driving one by hand
//! (only then: Caps Lock is GTA V's special ability, and a press out of habit must not change the keys).
//!
//! The keys are Grand Theft Auto V's defaults (its Settings > Key Bindings, as listed in BisectHosting's and
//! StrategyWiki's control guides); the pad button of each action is the title's own default pad layout as far as
//! it is known (`docs/gameinput.md`). A GTA V key whose action has no known pad button here is left out.
//!
//! The hand-over rule, when the table changes: a key whose pad input differs between the tables and that is down
//! at that moment gives nothing until it has been let go and pressed again, and no such key gives anything for
//! a short pause (`Config::settle`) after the change. So the left mouse button, held on foot to shoot, never
//! becomes the accelerator, and W, held to accelerate, never becomes a shot. A key that is the same pad input in
//! both tables (A and D, Space, F) carries over, as the button of a real pad would.
//!
//! `LEONIDA_KBM=classic` brings back the single table of before ([`super::fallback`]);
//! `LEONIDA_KBM_DRIVE=on|off|auto` forces the driving table on or off (a test), `auto` being the default;
//! `LEONIDA_KBM_SETTLE_MS` (400; 0..3000) is the pause after a change.
//!
//! `LEONIDA_KBM_BINDS` changes the keys without a rebuild: entries `scope:key=action` separated by `;`, the scope
//! `foot`, `vehicle` or `both`, the key a letter, a digit or a name (`Space`, `LShift`, `Numpad8`, `F5`,
//! `MouseLeft`, ...: [`key_named`]), the action a pad input (`A`, `RB`, `LT`, `DpadUp`, `LeftY+`, ...:
//! [`action_named`]) or `none`. An entry replaces every default bind of its key in its scope (so `foot:R=none`
//! unbinds R on foot only), several keys may give one action, and the hand-over rule above holds for the keys as
//! bound. An entry that does not read, or names a key of the runtime's own ([`RESERVED`]: F1, F3, F4, F8, F9, Alt,
//! Caps Lock), is skipped with a warning. Unset, the tables are the defaults below; `classic` ignores it.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, UP,
    VIEW, VK_MOUSE_LEFT, VK_MOUSE_RIGHT, X, Y,
};

const VK_BACK: u8 = 0x08;
const VK_TAB: u8 = 0x09;
const VK_RETURN: u8 = 0x0D;
const VK_CAPITAL: u8 = 0x14;
const VK_ESCAPE: u8 = 0x1B;
const VK_SPACE: u8 = 0x20;
const VK_LEFT: u8 = 0x25;
const VK_UP: u8 = 0x26;
const VK_RIGHT: u8 = 0x27;
const VK_DOWN: u8 = 0x28;
const VK_NUMPAD0: u8 = 0x60;
const VK_NUMPAD4: u8 = 0x64;
const VK_NUMPAD5: u8 = 0x65;
const VK_NUMPAD6: u8 = 0x66;
const VK_NUMPAD8: u8 = 0x68;
const VK_LSHIFT: u8 = 0xA0;
const VK_LCONTROL: u8 = 0xA2;
const VK_LMENU: u8 = 0xA4;
const VK_RMENU: u8 = 0xA5;

/// The key that enters and leaves a vehicle (Y on the pad, in both tables).
const VK_ENTER_EXIT: u8 = b'F';
/// Keys that give nothing while an Alt key is down: with it they are shortcuts of Windows.
const WITH_ALT: [u8; 4] = [VK_TAB, VK_RETURN, VK_SPACE, VK_ESCAPE];

/// What the player is in, as far as the runtime can tell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayerContext {
    /// Nobody has told, or not for [`STALE`]: the on-foot table, and Caps Lock switches by hand.
    Unknown = 0,
    OnFoot = 1,
    InVehicle = 2,
}

/// A context that was not set again for this long is unknown: 500 ms, in the clock of [`super::now`].
const STALE: u64 = 500_000;
/// And the stand-in pad only lets go of a known context once it has seen it unknown for this long (100 ms): after
/// a stall of the whole process the poll may run before whoever sets the context does.
const UNKNOWN_AFTER: u64 = 100_000;

/// The context and when it was set, in one word: no lock between the thread that sets it and the poll.
pub(super) struct Shared(AtomicU64);

impl Shared {
    pub(super) const fn new() -> Shared {
        Shared(AtomicU64::new(0))
    }

    /// `now`: microseconds ([`super::now`]).
    pub(super) fn set(&self, context: PlayerContext, now: u64) {
        self.0.store((now << 2) | context as u64, Ordering::Relaxed);
    }

    pub(super) fn get(&self, now: u64) -> PlayerContext {
        let word = self.0.load(Ordering::Relaxed);
        if now.saturating_sub(word >> 2) > STALE {
            return PlayerContext::Unknown;
        }
        match word & 3 {
            1 => PlayerContext::OnFoot,
            2 => PlayerContext::InVehicle,
            _ => PlayerContext::Unknown,
        }
    }
}

static CONTEXT: Shared = Shared::new();
/// Whether the driving table is the one in use now (what the stand-in pad last decided).
static DRIVING: AtomicBool = AtomicBool::new(false);

/// Tells the stand-in pad what the player is in. It holds for half a second, so whoever knows says it again and
/// again (once a frame); a context nobody renews becomes [`PlayerContext::Unknown`]. Lock-free; any thread.
pub fn set_player_context(context: PlayerContext) {
    CONTEXT.set(context, super::now());
}

/// The context last set, [`PlayerContext::Unknown`] once it is stale.
pub fn player_context() -> PlayerContext {
    CONTEXT.get(super::now())
}

/// Whether the keyboard and mouse are on the driving table now (W accelerates, the left mouse button shoots from
/// the vehicle): the measured context, or Caps Lock, or `LEONIDA_KBM_DRIVE`. For whoever shows key prompts.
pub fn driving_controls() -> bool {
    DRIVING.load(Ordering::Relaxed)
}

/// Whether the stand-in pad follows the player's context at all: not with `LEONIDA_KBM=classic` nor with
/// `LEONIDA_KBM_DRIVE=on|off`. Whoever would measure the context need not when this is false.
pub fn player_context_wanted() -> bool {
    let config = Config::from_env();
    config.layout == Layout::GtaV && config.drive == Drive::Auto
}

/// What a key does to the pad.
#[derive(Clone, Copy, Debug, PartialEq)]
enum To {
    Button(u32),
    LeftTrigger,
    RightTrigger,
    /// A push of the left stick: -1 or 1 (x right, y up).
    LeftX(f32),
    LeftY(f32),
    RightX(f32),
    RightY(f32),
}

type Bind = (u8, To);

/// The keys that mean the same in both tables. GTA V's key, the pad input, and what it does in the title.
const SHARED: &[Bind] = &[
    // Move, steer (the left stick's x in a vehicle).
    (b'A', To::LeftX(-1.0)),
    (b'D', To::LeftX(1.0)),
    // Jump and climb on foot, the handbrake in a vehicle: the title's A.
    (VK_SPACE, To::Button(A)),
    // Enter a vehicle, leave it: the title's Y.
    (VK_ENTER_EXIT, To::Button(Y)),
    // Reload (GTA V's R; melee too): the title's X. In a vehicle GTA V has the cinematic camera on R, which has no
    // known button here, so R stays the same pad button there.
    (b'R', To::Button(X)),
    // The weapon wheel: the title's loadout wheel (hold), holster (tap).
    (VK_TAB, To::Button(LEFT_SHOULDER)),
    // Look behind; zoom while aiming.
    (b'C', To::Button(RIGHT_STICK)),
    // Pause: Esc and P.
    (VK_ESCAPE, To::Button(MENU)),
    (b'P', To::Button(MENU)),
    // The map (the title's View button).
    (b'M', To::Button(VIEW)),
    // The phone (up) and its menus; down is the title's HUD and objective, left its radio menu, right its partner
    // menu.
    (VK_UP, To::Button(UP)),
    (VK_DOWN, To::Button(DOWN)),
    (VK_LEFT, To::Button(LEFT)),
    (VK_RIGHT, To::Button(RIGHT)),
    // Phone and menus: accept, back.
    (VK_RETURN, To::Button(A)),
    (VK_BACK, To::Button(B)),
    // GTA V's radar zoom and info: the same d-pad press as on its pad.
    (b'Z', To::Button(DOWN)),
    // (GTA V's character switch, Left Alt, would be the title's partner menu, d-pad right. It is left out: every
    // Alt+Tab would press it. The right arrow is that button.)
    // Not GTA V's: the pad-named keys of the layout before, where GTA V has nothing on them.
    (b'Y', To::Button(Y)),
    (b'I', To::RightY(1.0)),
    (b'K', To::RightY(-1.0)),
    (b'J', To::RightX(-1.0)),
    (b'L', To::RightX(1.0)),
    // (The mouse itself is the right stick: `MouseLook`.)
];

/// On foot.
const FOOT_ONLY: &[Bind] = &[
    (b'W', To::LeftY(1.0)),
    (b'S', To::LeftY(-1.0)),
    // Shoot, aim.
    (VK_MOUSE_LEFT, To::RightTrigger),
    (VK_MOUSE_RIGHT, To::LeftTrigger),
    // Sprint: the title runs on a click of the left stick.
    (VK_LSHIFT, To::Button(LEFT_STICK)),
    // GTA V's stealth: the title's crouch.
    (VK_LCONTROL, To::Button(B)),
    // Cover.
    (b'Q', To::Button(RIGHT_SHOULDER)),
    // GTA V's context action: the title interacts with Y.
    (b'E', To::Button(Y)),
];

/// In a vehicle.
const VEHICLE_ONLY: &[Bind] = &[
    // Accelerate; brake and reverse.
    (b'W', To::RightTrigger),
    (b'S', To::LeftTrigger),
    // Lean forward and back on a bike, the nose of an aircraft: the left stick's y. Num 4 and 6 roll.
    (VK_LSHIFT, To::LeftY(1.0)),
    (VK_NUMPAD8, To::LeftY(1.0)),
    (VK_LCONTROL, To::LeftY(-1.0)),
    (VK_NUMPAD5, To::LeftY(-1.0)),
    (VK_NUMPAD4, To::LeftX(-1.0)),
    (VK_NUMPAD6, To::LeftX(1.0)),
    // The horn.
    (b'E', To::Button(LEFT_STICK)),
    // Shoot from the vehicle. (Aiming from it, GTA V's right mouse button, has no known button here.)
    (VK_MOUSE_LEFT, To::Button(RIGHT_SHOULDER)),
    // Duck; the headlights.
    (b'X', To::Button(B)),
    (b'H', To::Button(B)),
    // GTA V's radio wheel: the title's radio menu.
    (b'Q', To::Button(LEFT)),
];

const VK_RSHIFT: u8 = 0xA1;
const VK_RCONTROL: u8 = 0xA3;
const VK_F1: u8 = 0x70;

/// The keys `LEONIDA_KBM_BINDS` may not bind, and whose they are: the runtime reads them itself (the F1 settings
/// menu, `leonida-gpu/src/host/menu.rs`; F3 its numbers panel, `host/panel.rs`; F4 the trainer menu,
/// `leonida-menu/src/input.rs`; F8 the ped dump of `LEONIDA_PED_DUMP`, `apps/leonida/src/player_context.rs`; F9 the
/// frame capture of `LEONIDA_CAPTURE`, `leonida-gpu/src/capture.rs`), Windows has the Alt keys ([`WITH_ALT`]), and
/// Caps Lock is the switch to the driving table while the context is unknown.
const RESERVED: [(u8, &str); 8] = [
    (VK_F1, "F1 opens the settings menu"),
    (VK_F1 + 2, "F3 shows the numbers panel"),
    (VK_F1 + 3, "F4 opens the trainer menu"),
    (VK_F1 + 7, "F8 is the ped dump of LEONIDA_PED_DUMP"),
    (VK_F1 + 8, "F9 is the frame capture of LEONIDA_CAPTURE"),
    (VK_LMENU, "Alt is Windows' (Alt+Tab, Alt+Enter)"),
    (VK_RMENU, "Alt is Windows' (Alt+Tab, Alt+Enter)"),
    (VK_CAPITAL, "Caps Lock switches to the driving keys while the context is unknown"),
];

/// The virtual key of a key's name in `LEONIDA_KBM_BINDS`, any case: a letter or a digit, `Space`, `Enter`, `Tab`,
/// `Esc`, `Backspace`, `LShift`, `RShift`, `LCtrl`, `RCtrl`, `LAlt`, `RAlt`, `CapsLock`, `Up`, `Down`, `Left`,
/// `Right`, `Insert`, `Delete`, `Home`, `End`, `PageUp`, `PageDown`, `Numpad0`..`Numpad9` (or `Num0`..`Num9`),
/// `F1`..`F12`, `MouseLeft`, `MouseRight`. (Generic Shift, Ctrl and Alt are not: the host reports the left and
/// right keys only.)
fn key_named(name: &str) -> Option<u8> {
    let name = name.to_ascii_lowercase();
    if let &[c] = name.as_bytes()
        && c.is_ascii_alphanumeric()
    {
        return Some(c.to_ascii_uppercase());
    }
    let number = |rest: &str| rest.parse::<u8>().ok().filter(|_| rest.bytes().all(|b| b.is_ascii_digit()));
    if let Some(digit) = name.strip_prefix("numpad").or_else(|| name.strip_prefix("num")).and_then(number) {
        return (digit <= 9).then(|| VK_NUMPAD0 + digit);
    }
    if let Some(n) = name.strip_prefix('f').and_then(number) {
        return (1..=12).contains(&n).then(|| VK_F1 + n - 1);
    }
    Some(match name.as_str() {
        "space" => VK_SPACE,
        "enter" | "return" => VK_RETURN,
        "tab" => VK_TAB,
        "esc" | "escape" => VK_ESCAPE,
        "backspace" => VK_BACK,
        "lshift" => VK_LSHIFT,
        "rshift" => VK_RSHIFT,
        "lctrl" => VK_LCONTROL,
        "rctrl" => VK_RCONTROL,
        "lalt" => VK_LMENU,
        "ralt" => VK_RMENU,
        "capslock" => VK_CAPITAL,
        "up" => VK_UP,
        "down" => VK_DOWN,
        "left" => VK_LEFT,
        "right" => VK_RIGHT,
        "pageup" => 0x21,
        "pagedown" => 0x22,
        "end" => 0x23,
        "home" => 0x24,
        "insert" => 0x2D,
        "delete" => 0x2E,
        "mouseleft" => VK_MOUSE_LEFT,
        "mouseright" => VK_MOUSE_RIGHT,
        _ => return None,
    })
}

/// The pad input of an action's name in `LEONIDA_KBM_BINDS`, any case: `A`, `B`, `X`, `Y` (or `Cross`, `Circle`,
/// `Square`, `Triangle`), `LB`, `RB`, `LS`, `RS` (the stick clicks), `View`, `Menu`, `DpadUp`, `DpadDown`,
/// `DpadLeft`, `DpadRight`, `LT`, `RT`, and a full push of a stick: `LeftX+` (right), `LeftX-`, `LeftY+` (up),
/// `LeftY-`, `RightX+`, `RightX-`, `RightY+`, `RightY-`.
fn action_named(name: &str) -> Option<To> {
    Some(match name.to_ascii_lowercase().as_str() {
        "a" | "cross" => To::Button(A),
        "b" | "circle" => To::Button(B),
        "x" | "square" => To::Button(X),
        "y" | "triangle" => To::Button(Y),
        "lb" => To::Button(LEFT_SHOULDER),
        "rb" => To::Button(RIGHT_SHOULDER),
        "ls" => To::Button(LEFT_STICK),
        "rs" => To::Button(RIGHT_STICK),
        "view" => To::Button(VIEW),
        "menu" => To::Button(MENU),
        "dpadup" => To::Button(UP),
        "dpaddown" => To::Button(DOWN),
        "dpadleft" => To::Button(LEFT),
        "dpadright" => To::Button(RIGHT),
        "lt" => To::LeftTrigger,
        "rt" => To::RightTrigger,
        "leftx+" => To::LeftX(1.0),
        "leftx-" => To::LeftX(-1.0),
        "lefty+" => To::LeftY(1.0),
        "lefty-" => To::LeftY(-1.0),
        "rightx+" => To::RightX(1.0),
        "rightx-" => To::RightX(-1.0),
        "righty+" => To::RightY(1.0),
        "righty-" => To::RightY(-1.0),
        _ => return None,
    })
}

/// Which tables an entry of `LEONIDA_KBM_BINDS` is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scope {
    Foot,
    Vehicle,
    Both,
}

impl Scope {
    fn covers(self, driving: bool) -> bool {
        match self {
            Scope::Foot => !driving,
            Scope::Vehicle => driving,
            Scope::Both => true,
        }
    }
}

/// One entry of `LEONIDA_KBM_BINDS`: in `scope`, `key` gives `to` (`None`: nothing).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Entry {
    scope: Scope,
    key: u8,
    to: Option<To>,
}

/// An entry, `scope:key=action`, or why it is no entry.
fn entry(text: &str) -> Result<Entry, String> {
    let (scope, rest) = text.split_once(':').ok_or("no scope (`foot:`, `vehicle:` or `both:`)")?;
    let (key, action) = rest.split_once('=').ok_or("no `=action`")?;
    let (scope, key, action) = (scope.trim(), key.trim(), action.trim());
    let scope = match scope.to_ascii_lowercase().as_str() {
        "foot" => Scope::Foot,
        "vehicle" => Scope::Vehicle,
        "both" => Scope::Both,
        _ => return Err(format!("unknown scope `{scope}` (foot, vehicle or both)")),
    };
    let vk = key_named(key).ok_or_else(|| format!("unknown key `{key}`"))?;
    if let Some((_, why)) = RESERVED.iter().find(|(k, _)| *k == vk) {
        return Err(format!("`{key}` is the runtime's own key: {why}"));
    }
    let to = if action.eq_ignore_ascii_case("none") {
        None
    } else {
        Some(action_named(action).ok_or_else(|| format!("unknown action `{action}`"))?)
    };
    Ok(Entry { scope, key: vk, to })
}

/// The two tables in use: each the shared keys then the context's own, with `LEONIDA_KBM_BINDS` applied.
#[derive(Debug, PartialEq)]
pub(super) struct Binds {
    foot: Vec<Bind>,
    vehicle: Vec<Bind>,
}

impl Binds {
    /// The tables of the consts above.
    fn defaults() -> Binds {
        Binds {
            foot: SHARED.iter().chain(FOOT_ONLY).copied().collect(),
            vehicle: SHARED.iter().chain(VEHICLE_ONLY).copied().collect(),
        }
    }

    /// The defaults with the entries of `spec` (the value of `LEONIDA_KBM_BINDS`), and one line for each entry
    /// that was skipped, naming it.
    fn parse(spec: Option<&str>) -> (Binds, Vec<String>) {
        let mut entries = Vec::new();
        let mut skipped = Vec::new();
        for text in spec.unwrap_or_default().split(';').map(str::trim).filter(|t| !t.is_empty()) {
            match entry(text) {
                Ok(entry) => entries.push(entry),
                Err(why) => skipped.push(format!("LEONIDA_KBM_BINDS: `{text}` skipped: {why}")),
            }
        }
        let defaults = Binds::defaults();
        let table = |driving: bool, default: Vec<Bind>| {
            let ours: Vec<&Entry> = entries.iter().filter(|e| e.scope.covers(driving)).collect();
            // A key an entry names loses every default bind in that table, then gets the entries' own.
            let mut table: Vec<Bind> =
                default.into_iter().filter(|(key, _)| ours.iter().all(|e| e.key != *key)).collect();
            for bind in ours.iter().filter_map(|e| Some((e.key, e.to?))) {
                if !table.contains(&bind) {
                    table.push(bind);
                }
            }
            table
        };
        let binds = Binds { foot: table(false, defaults.foot), vehicle: table(true, defaults.vehicle) };
        (binds, skipped)
    }

    /// The tables of `LEONIDA_KBM_BINDS`, read and built once (with a warning for each entry skipped).
    fn from_env() -> &'static Binds {
        static BINDS: std::sync::LazyLock<Binds> = std::sync::LazyLock::new(|| {
            let spec = std::env::var("LEONIDA_KBM_BINDS").ok();
            let (binds, skipped) = Binds::parse(spec.as_deref());
            for line in &skipped {
                tracing::warn!("{line}");
            }
            if spec.is_some_and(|s| !s.trim().is_empty()) {
                tracing::info!(
                    "keyboard and mouse: LEONIDA_KBM_BINDS applied ({} skipped); on foot {} binds, in a vehicle {}",
                    skipped.len(),
                    binds.foot.len(),
                    binds.vehicle.len()
                );
            }
            binds
        });
        &BINDS
    }

    /// A table: on foot, or in a vehicle.
    fn table(&self, driving: bool) -> &[Bind] {
        if driving { &self.vehicle } else { &self.foot }
    }

    /// What `key` does in a table, in the table's order.
    fn outputs(&self, driving: bool, key: u8) -> impl Iterator<Item = To> + '_ {
        self.table(driving).iter().filter(move |(k, _)| *k == key).map(|(_, to)| *to)
    }

    /// Whether `key` is another pad input in a vehicle than on foot: the keys the hand-over rule is about. The
    /// same inputs in another order (an entry of `both` appends to each table) are no change.
    fn changes(&self, key: u8) -> bool {
        let foot: Vec<To> = self.outputs(false, key).collect();
        let vehicle: Vec<To> = self.outputs(true, key).collect();
        foot.len() != vehicle.len() || foot.iter().any(|to| !vehicle.contains(to))
    }

    /// A key just pressed (`pressed`) that is the pad's Y in the driving table: it leaves the vehicle.
    fn exit_pressed(&self, pressed: impl Fn(u8) -> bool) -> Option<u8> {
        self.vehicle.iter().find(|&&(key, to)| to == To::Button(Y) && pressed(key)).map(|&(key, _)| key)
    }

    /// The pad of a table, with the keys `on` says are down.
    fn pad(&self, driving: bool, on: impl Fn(u8) -> bool) -> PadState {
        let mut pad = PadState::default();
        for &(key, to) in self.table(driving) {
            if !on(key) {
                continue;
            }
            match to {
                To::Button(bit) => pad.buttons |= bit,
                To::LeftTrigger => pad.left_trigger = 1.0,
                To::RightTrigger => pad.right_trigger = 1.0,
                To::LeftX(push) => pad.left_x += push,
                To::LeftY(push) => pad.left_y += push,
                To::RightX(push) => pad.right_x += push,
                To::RightY(push) => pad.right_y += push,
            }
        }
        for axis in [&mut pad.left_x, &mut pad.left_y, &mut pad.right_x, &mut pad.right_y] {
            *axis = axis.clamp(-1.0, 1.0);
        }
        pad
    }
}

/// What `key` does in a table in use (`LEONIDA_KBM_BINDS` applied), in the table's order.
#[cfg_attr(not(windows), allow(dead_code))]
fn outputs(driving: bool, key: u8) -> impl Iterator<Item = To> {
    Binds::from_env().outputs(driving, key)
}

/// The button a scripted key (`LEONIDA_KEYS`) presses on a real pad: the on-foot table's, or with
/// `LEONIDA_KBM=classic` the old table's.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn scripted_button(key: u8) -> Option<u32> {
    if Config::from_env().layout == Layout::Classic {
        return super::FALLBACK_BUTTONS.iter().find(|(k, _)| *k == key).map(|(_, bit)| *bit);
    }
    outputs(false, key).find_map(|to| match to {
        To::Button(bit) => Some(bit),
        _ => None,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Layout {
    GtaV,
    Classic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Drive {
    Auto,
    On,
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Config {
    pub(super) layout: Layout,
    pub(super) drive: Drive,
    /// Microseconds after a change of table in which no key that changes with it counts.
    pub(super) settle: u64,
}

impl Default for Config {
    fn default() -> Config {
        Config { layout: Layout::GtaV, drive: Drive::Auto, settle: 400_000 }
    }
}

impl Config {
    /// From the values of `LEONIDA_KBM`, `LEONIDA_KBM_DRIVE` and `LEONIDA_KBM_SETTLE_MS`; what does not read is
    /// the default.
    pub(super) fn parse(kbm: Option<&str>, drive: Option<&str>, settle_ms: Option<&str>) -> Config {
        let default = Config::default();
        let word = |v: Option<&str>| v.map(|v| v.trim().to_ascii_lowercase());
        Config {
            layout: match word(kbm).as_deref() {
                Some("classic") => Layout::Classic,
                _ => Layout::GtaV,
            },
            drive: match word(drive).as_deref() {
                Some("on" | "1") => Drive::On,
                Some("off" | "0") => Drive::Off,
                _ => Drive::Auto,
            },
            settle: settle_ms
                .and_then(|v| v.trim().parse::<u64>().ok())
                .map_or(default.settle, |ms| ms.min(3000) * 1000),
        }
    }

    pub(super) fn from_env() -> Config {
        static CONFIG: std::sync::LazyLock<Config> = std::sync::LazyLock::new(|| {
            let var = |name: &str| std::env::var(name).ok();
            Config::parse(
                var("LEONIDA_KBM").as_deref(),
                var("LEONIDA_KBM_DRIVE").as_deref(),
                var("LEONIDA_KBM_SETTLE_MS").as_deref(),
            )
        });
        *CONFIG
    }
}

/// A set of virtual keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Keys([u64; 4]);

impl Keys {
    fn of(keys: &[KeyState]) -> Keys {
        let mut set = Keys::default();
        for key in keys {
            set.0[usize::from(key.virtual_key >> 6)] |= 1 << (key.virtual_key & 63);
        }
        set
    }

    fn has(&self, key: u8) -> bool {
        self.0[usize::from(key >> 6)] & (1 << (key & 63)) != 0
    }

    fn both(&self, other: &Keys) -> Keys {
        Keys(std::array::from_fn(|i| self.0[i] & other.0[i]))
    }

    fn either(&self, other: &Keys) -> Keys {
        Keys(std::array::from_fn(|i| self.0[i] | other.0[i]))
    }

    /// Those of the set `keep` says yes to.
    fn only(&self, keep: impl Fn(u8) -> bool) -> Keys {
        let mut set = Keys::default();
        for key in 0..=u8::MAX {
            if self.has(key) && keep(key) {
                set.0[usize::from(key >> 6)] |= 1 << (key & 63);
            }
        }
        set
    }
}

/// The stand-in pad's keyboard and mouse half: which table counts, and the hand-over between them.
#[derive(Debug)]
pub(super) struct Kbm {
    config: Config,
    /// The two tables (`LEONIDA_KBM_BINDS` applied).
    binds: &'static Binds,
    /// The table in use.
    driving: bool,
    /// Caps Lock's say while no context is measured: the driving table, until Caps Lock again or a key that is the
    /// pad's Y (enter and leave a vehicle) in the driving table, F unless remapped.
    by_hand: bool,
    /// That key, held down while it leaves the vehicle by hand and is another input on foot: the driving table stays
    /// until it is let go, so its Y reaches the title first.
    leaving: Option<u8>,
    /// Whether that key's Y reached the pad (not held back by the hand-over pause or a latch): only then does letting
    /// it go switch to the on-foot table; a tap the pause swallowed leaves the player in the vehicle, driving.
    leaving_sent: bool,
    /// The measured context as it counts (see [`UNKNOWN_AFTER`]).
    measured: PlayerContext,
    unknown_since: Option<u64>,
    /// The keys down at the last poll.
    down: Keys,
    /// Keys that were down when the table changed: nothing from them until they are let go.
    latched: Keys,
    /// Until then (microseconds) no key that changes with the table counts.
    settle_until: u64,
}

impl Kbm {
    pub(super) fn new(config: Config) -> Kbm {
        // The classic layout has a table of its own: `LEONIDA_KBM_BINDS` is not even read then.
        static DEFAULTS: std::sync::LazyLock<Binds> = std::sync::LazyLock::new(Binds::defaults);
        let binds = if config.layout == Layout::Classic { &*DEFAULTS } else { Binds::from_env() };
        Kbm::with_binds(config, binds)
    }

    fn with_binds(config: Config, binds: &'static Binds) -> Kbm {
        Kbm {
            config,
            binds,
            driving: false,
            by_hand: false,
            leaving: None,
            leaving_sent: false,
            measured: PlayerContext::Unknown,
            unknown_since: None,
            down: Keys::default(),
            latched: Keys::default(),
            settle_until: 0,
        }
    }

    /// The pad the keys held make, with the context measured now (`now`: microseconds).
    pub(super) fn pad(&mut self, keys: &[KeyState], measured: PlayerContext, now: u64) -> PadState {
        if self.config.layout == Layout::Classic {
            return super::fallback(keys);
        }
        let (mut down, was) = (Keys::of(keys), self.down);
        // With Alt down these are Windows' own (Alt+Tab, Alt+Enter, Alt+Space, Alt+Esc), not the game's.
        if down.has(VK_LMENU) || down.has(VK_RMENU) {
            down = down.only(|key| !WITH_ALT.contains(&key));
        }
        let pressed = |key: u8| down.has(key) && !was.has(key);
        let (wanted, why) = match self.config.drive {
            Drive::On => (true, "LEONIDA_KBM_DRIVE=on"),
            Drive::Off => (false, "LEONIDA_KBM_DRIVE=off"),
            Drive::Auto => {
                let measured = self.settled(measured, now);
                if measured != self.measured {
                    // What is measured counts; driving by hand is for when nothing is, and starts anew then.
                    self.measured = measured;
                    self.by_hand = false;
                    self.leaving = None;
                    self.leaving_sent = false;
                }
                match self.measured {
                    PlayerContext::InVehicle => (true, "the player is in a vehicle"),
                    PlayerContext::OnFoot => (false, "the player is on foot"),
                    PlayerContext::Unknown if pressed(VK_CAPITAL) => {
                        self.by_hand = !self.by_hand;
                        self.leaving = None;
                        self.leaving_sent = false;
                        (self.by_hand, "Caps Lock")
                    }
                    PlayerContext::Unknown if self.by_hand => match self.leaving {
                        // The key that leaves, another input on foot, let go: now the on-foot table, if its Y was
                        // sent; a tap the hand-over pause swallowed left nobody, so driving goes on.
                        Some(key) if !down.has(key) => {
                            self.leaving = None;
                            if std::mem::take(&mut self.leaving_sent) {
                                self.by_hand = false;
                                (false, "the key that leaves the vehicle was let go; Caps Lock is the driving keys")
                            } else {
                                (true, "the key that leaves the vehicle was let go before its Y was sent")
                            }
                        }
                        Some(_) => (true, "leaving the vehicle"),
                        // Driving by hand, and the player leaves the vehicle (the driving table's Y, F unless
                        // remapped): W must not stay the right trigger. A key that is Y on foot too switches now;
                        // one that is another input on foot keeps the driving table until let go, so its Y is sent.
                        None => match self.binds.exit_pressed(pressed) {
                            Some(key) if self.binds.changes(key) => {
                                self.leaving = Some(key);
                                self.leaving_sent = false;
                                (true, "leaving the vehicle")
                            }
                            Some(_) => {
                                self.by_hand = false;
                                (false, "the key that leaves the vehicle; Caps Lock is the driving keys")
                            }
                            None => (true, "what the player is in is not known"),
                        },
                    },
                    PlayerContext::Unknown => (false, "what the player is in is not known"),
                }
            }
        };
        let binds = self.binds;
        let changes = |key: u8| binds.changes(key);
        if wanted != self.driving {
            self.driving = wanted;
            DRIVING.store(wanted, Ordering::Relaxed);
            self.latched = self.latched.either(&down.only(changes));
            self.settle_until = now + self.config.settle;
            tracing::info!(
                "keyboard and mouse: {} controls ({why})",
                if wanted { "driving" } else { "on-foot" }
            );
        }
        self.latched = self.latched.both(&down);
        self.down = down;
        let settling = now < self.settle_until;
        let latched = self.latched;
        let counts = |key: u8| down.has(key) && !latched.has(key) && !(settling && changes(key));
        if let Some(key) = self.leaving
            && self.driving
            && counts(key)
        {
            self.leaving_sent = true;   // its Y is in this pad (the driving table's)
        }
        binds.pad(self.driving, counts)
    }

    /// The measured context, an unknown one only once it has been unknown for [`UNKNOWN_AFTER`].
    fn settled(&mut self, measured: PlayerContext, now: u64) -> PlayerContext {
        if measured != PlayerContext::Unknown || self.measured == PlayerContext::Unknown {
            self.unknown_since = None;
            return measured;
        }
        let since = *self.unknown_since.get_or_insert(now);
        if now.saturating_sub(since) < UNKNOWN_AFTER { self.measured } else { measured }
    }
}

/// The context for the poll at `now`.
pub(super) fn measured(now: u64) -> PlayerContext {
    CONTEXT.get(now)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1000;
    const FOOT: PlayerContext = PlayerContext::OnFoot;
    const CAR: PlayerContext = PlayerContext::InVehicle;
    const UNKNOWN: PlayerContext = PlayerContext::Unknown;

    /// The tables in use (`LEONIDA_KBM_BINDS` applied, unset in a test run): what is shared, then the context's own.
    fn table(driving: bool) -> impl Iterator<Item = &'static Bind> {
        Binds::from_env().table(driving).iter()
    }

    fn changes(key: u8) -> bool {
        Binds::from_env().changes(key)
    }

    fn pad_of(driving: bool, on: impl Fn(u8) -> bool) -> PadState {
        Binds::from_env().pad(driving, on)
    }

    fn keys(held: &[u8]) -> Vec<KeyState> {
        held.iter().map(|&vk| KeyState { virtual_key: vk, ..Default::default() }).collect()
    }

    fn foot(held: &[u8]) -> PadState {
        pad_of(false, |key| held.contains(&key))
    }

    fn car(held: &[u8]) -> PadState {
        pad_of(true, |key| held.contains(&key))
    }

    fn button(bit: u32) -> PadState {
        PadState { buttons: bit, ..Default::default() }
    }

    fn kbm() -> Kbm {
        Kbm::new(Config::default())
    }

    /// Whether the pad pulls a trigger or presses the button that shoots from a vehicle.
    fn fires_or_drives(pad: &PadState) -> bool {
        pad.left_trigger != 0.0 || pad.right_trigger != 0.0 || pad.buttons & RIGHT_SHOULDER != 0
    }

    #[test]
    fn on_foot_is_gta_vs_layout() {
        // Movement is W A S D, and nothing else of them.
        assert_eq!(foot(b"W"), PadState { left_y: 1.0, ..Default::default() });
        assert_eq!(foot(b"S"), PadState { left_y: -1.0, ..Default::default() });
        assert_eq!(foot(b"A"), PadState { left_x: -1.0, ..Default::default() });
        assert_eq!(foot(b"D"), PadState { left_x: 1.0, ..Default::default() });
        assert_eq!(foot(b"WS"), PadState::default());
        // Shooting and aiming are the mouse, and nothing else of it.
        assert_eq!(foot(&[VK_MOUSE_LEFT]), PadState { right_trigger: 1.0, ..Default::default() });
        assert_eq!(foot(&[VK_MOUSE_RIGHT]), PadState { left_trigger: 1.0, ..Default::default() });
        for (key, bit) in [
            (VK_SPACE, A),
            (VK_LSHIFT, LEFT_STICK),
            (VK_LCONTROL, B),
            (b'Q', RIGHT_SHOULDER),
            (b'R', X),
            (b'F', Y),
            (b'E', Y),
            (VK_TAB, LEFT_SHOULDER),
            (b'C', RIGHT_STICK),
            (b'M', VIEW),
            (VK_ESCAPE, MENU),
            (b'P', MENU),
            (VK_UP, UP),
            (VK_DOWN, DOWN),
            (VK_LEFT, LEFT),
            (VK_RIGHT, RIGHT),
            (VK_RETURN, A),
            (VK_BACK, B),
            (b'Z', DOWN),
            (b'Y', Y),
        ] {
            assert_eq!(foot(&[key]), button(bit), "key {key:#x}");
        }
        assert_eq!(foot(b"IL"), PadState { right_x: 1.0, right_y: 1.0, ..Default::default() });
        // GTA V keys whose action has no known pad button: nothing. So are the old layout's trigger keys.
        for key in *b"VGXHOTBN1234567890" {
            assert_eq!(foot(&[key]), PadState::default(), "key {}", key as char);
        }
        assert_eq!(foot(&[VK_CAPITAL, VK_NUMPAD8, VK_NUMPAD5, VK_LMENU, VK_RMENU]), PadState::default());
    }

    #[test]
    fn alt_tab_presses_nothing() {
        let mut k = kbm();
        // Alt, then Tab (or Enter, Space, Esc) with it: Windows' shortcuts, no button of the pad.
        assert_eq!(k.pad(&keys(&[VK_LMENU]), FOOT, 0), PadState::default());
        for key in [VK_TAB, VK_RETURN, VK_SPACE, VK_ESCAPE] {
            assert_eq!(k.pad(&keys(&[VK_LMENU, key]), FOOT, 8 * MS), PadState::default(), "key {key:#x}");
            assert_eq!(k.pad(&keys(&[VK_RMENU, key]), FOOT, 16 * MS), PadState::default(), "key {key:#x}");
        }
        // Other keys are not held back, and without Alt Tab is the weapon wheel.
        assert_eq!(k.pad(&keys(&[VK_LMENU, b'W']), FOOT, 24 * MS), PadState { left_y: 1.0, ..Default::default() });
        assert_eq!(k.pad(&keys(&[VK_TAB]), FOOT, 32 * MS), button(LEFT_SHOULDER));
    }

    #[test]
    fn in_a_vehicle_w_and_s_are_the_triggers_and_the_mouse_shoots() {
        // W accelerates, S brakes: the triggers, fully, and not the stick.
        assert_eq!(car(b"W"), PadState { right_trigger: 1.0, ..Default::default() });
        assert_eq!(car(b"S"), PadState { left_trigger: 1.0, ..Default::default() });
        assert_eq!(car(b"WS"), PadState { left_trigger: 1.0, right_trigger: 1.0, ..Default::default() });
        // A and D steer.
        assert_eq!(car(b"A"), PadState { left_x: -1.0, ..Default::default() });
        assert_eq!(car(b"D"), PadState { left_x: 1.0, ..Default::default() });
        // Bikes and aircraft: Shift and Ctrl (and the number pad) are the stick's other axis.
        assert_eq!(car(&[VK_LSHIFT]), PadState { left_y: 1.0, ..Default::default() });
        assert_eq!(car(&[VK_LCONTROL]), PadState { left_y: -1.0, ..Default::default() });
        assert_eq!(car(&[VK_LSHIFT, VK_NUMPAD8]), PadState { left_y: 1.0, ..Default::default() });
        assert_eq!(car(&[VK_NUMPAD5, VK_NUMPAD6]), PadState { left_x: 1.0, left_y: -1.0, ..Default::default() });
        assert_eq!(car(&[VK_NUMPAD4]), PadState { left_x: -1.0, ..Default::default() });
        // The left mouse button shoots from the vehicle, which is a button and no trigger. The right one has no
        // known button.
        assert_eq!(car(&[VK_MOUSE_LEFT]), button(RIGHT_SHOULDER));
        assert_eq!(car(&[VK_MOUSE_RIGHT]), PadState::default());
        for (key, bit) in [
            (VK_SPACE, A),
            (b'F', Y),
            (b'E', LEFT_STICK),
            (b'X', B),
            (b'H', B),
            (b'Q', LEFT),
            (b'R', X),
            (b'C', RIGHT_STICK),
            (VK_TAB, LEFT_SHOULDER),
            (b'M', VIEW),
            (VK_ESCAPE, MENU),
            (VK_UP, UP),
            (VK_RETURN, A),
            (VK_BACK, B),
        ] {
            assert_eq!(car(&[key]), button(bit), "key {key:#x}");
        }
        for key in *b"VGOTBN1234567890" {
            assert_eq!(car(&[key]), PadState::default(), "key {}", key as char);
        }
    }

    /// The two rules the layout stands on, read off the tables: no table makes a mouse button the accelerator or
    /// the brake, and no table makes W or S a shot.
    #[test]
    fn the_mouse_never_drives_and_w_never_shoots() {
        for mouse in [VK_MOUSE_LEFT, VK_MOUSE_RIGHT] {
            assert!(outputs(true, mouse).all(|to| !matches!(to, To::LeftTrigger | To::RightTrigger)));
            assert!(outputs(false, mouse).all(|to| matches!(to, To::LeftTrigger | To::RightTrigger)));
        }
        for key in *b"WASD" {
            assert!(outputs(false, key).all(|to| matches!(to, To::LeftX(_) | To::LeftY(_))), "{}", key as char);
            assert!(outputs(true, key).all(|to| to != To::Button(RIGHT_SHOULDER)), "{}", key as char);
        }
        // What changes with the table, and what does not.
        for key in [b'W', b'S', VK_MOUSE_LEFT, VK_MOUSE_RIGHT, VK_LSHIFT, VK_LCONTROL, b'Q', b'E', b'X', b'H'] {
            assert!(changes(key), "key {key:#x}");
        }
        for key in [b'A', b'D', VK_SPACE, b'F', b'R', b'C', VK_TAB, VK_ESCAPE, VK_UP, b'M', b'V'] {
            assert!(!changes(key), "key {key:#x}");
        }
        // No key is bound twice to the same thing, and the tables are not empty.
        for driving in [false, true] {
            let all: Vec<&Bind> = table(driving).collect();
            assert!(all.len() > 25);
            for (i, a) in all.iter().enumerate() {
                assert!(all[i + 1..].iter().all(|b| a != b), "{a:?} twice");
            }
        }
    }

    #[test]
    fn entering_a_vehicle_with_keys_held_neither_shoots_nor_accelerates() {
        let mut k = kbm();
        // On foot: walking forward and shooting.
        let held = keys(&[b'W', VK_MOUSE_LEFT, b'A']);
        let pad = k.pad(&held, FOOT, 0);
        assert_eq!(pad, PadState { left_x: -1.0, left_y: 1.0, right_trigger: 1.0, ..Default::default() });
        // The player is in a vehicle now, the keys still down: neither W nor the mouse button gives anything,
        // however long they stay down. A (the same stick push in both) carries over.
        for ms in [8, 100, 399, 400, 1000, 60_000] {
            let pad = k.pad(&held, CAR, ms * MS);
            assert_eq!(pad, PadState { left_x: -1.0, ..Default::default() }, "{ms} ms");
        }
        // The mouse button let go and pressed again: it shoots from the vehicle, and is still no accelerator.
        k.pad(&keys(b"WA"), CAR, 60_008 * MS);
        let pad = k.pad(&held, CAR, 60_016 * MS);
        assert_eq!(pad, PadState { buttons: RIGHT_SHOULDER, left_x: -1.0, ..Default::default() });
        // W let go and pressed again: it accelerates.
        k.pad(&keys(&[]), CAR, 60_024 * MS);
        let pad = k.pad(&keys(b"W"), CAR, 60_032 * MS);
        assert_eq!(pad, PadState { right_trigger: 1.0, ..Default::default() });
    }

    #[test]
    fn leaving_a_vehicle_with_keys_held_neither_shoots_nor_walks() {
        let mut k = kbm();
        k.pad(&keys(&[]), CAR, 0);
        // Accelerating, steering, the handbrake on.
        let held = keys(&[b'W', b'D', VK_SPACE]);
        let pad = k.pad(&held, CAR, 1000 * MS);
        assert_eq!(pad, PadState { buttons: A, left_x: 1.0, right_trigger: 1.0, ..Default::default() });
        // On foot now with W still down: no trigger (it would be a shot), and no walking until W is pressed
        // again. D and Space are the same pad input in both.
        for ms in [1008, 1200, 1400, 5000] {
            let pad = k.pad(&held, FOOT, ms * MS);
            assert_eq!(pad, PadState { buttons: A, left_x: 1.0, ..Default::default() }, "{ms} ms");
        }
        k.pad(&keys(&[]), FOOT, 5008 * MS);
        assert_eq!(k.pad(&keys(b"W"), FOOT, 5016 * MS), PadState { left_y: 1.0, ..Default::default() });
    }

    #[test]
    fn a_key_pressed_right_after_the_change_waits_for_the_pause() {
        let mut k = kbm();
        k.pad(&keys(&[]), FOOT, 0);
        k.pad(&keys(&[]), CAR, 1000 * MS);
        // Pressed 50 ms after the change: nothing until 400 ms after it, then what the new table says.
        for ms in [1050, 1200, 1399] {
            assert_eq!(k.pad(&keys(&[b'W', VK_MOUSE_LEFT]), CAR, ms * MS), PadState::default(), "{ms} ms");
        }
        let pad = k.pad(&keys(&[b'W', VK_MOUSE_LEFT]), CAR, 1400 * MS);
        assert_eq!(pad, PadState { buttons: RIGHT_SHOULDER, right_trigger: 1.0, ..Default::default() });
        // A key that is the same in both tables does not wait.
        let mut k = kbm();
        k.pad(&keys(&[]), CAR, 0);
        k.pad(&keys(&[]), FOOT, 1000 * MS);
        assert_eq!(k.pad(&keys(b"F"), FOOT, 1008 * MS), button(Y));
        assert_eq!(k.pad(&keys(&[b'F', VK_MOUSE_LEFT]), FOOT, 1100 * MS), button(Y));
        // With no pause set, a fresh press counts at once; a held key still does not.
        let mut k = Kbm::new(Config { settle: 0, ..Config::default() });
        k.pad(&keys(b"S"), FOOT, 0);
        assert_eq!(k.pad(&keys(b"S"), CAR, 8 * MS), PadState::default());
        assert_eq!(k.pad(&keys(b"SW"), CAR, 16 * MS), PadState { right_trigger: 1.0, ..Default::default() });
    }

    /// Whatever is held when the table changes, in either direction: until a key is pressed anew, nothing pulls
    /// a trigger and nothing shoots from the vehicle.
    #[test]
    fn no_set_of_held_keys_fires_or_drives_across_a_change() {
        let changing = [b'W', b'S', VK_MOUSE_LEFT, VK_MOUSE_RIGHT, VK_LSHIFT, VK_LCONTROL, b'Q', b'E', b'X', b'H'];
        for (from, to) in [(FOOT, CAR), (CAR, FOOT), (UNKNOWN, CAR), (CAR, UNKNOWN)] {
            for mask in 0u32..1 << changing.len() {
                let held: Vec<u8> =
                    changing.iter().enumerate().filter(|(i, _)| mask & (1 << i) != 0).map(|(_, k)| *k).collect();
                let held = keys(&held);
                let mut k = kbm();
                k.pad(&keys(&[]), from, 0);
                k.pad(&held, from, 1000 * MS);
                for ms in [1008, 1100, 1399, 1400, 1500, 9000] {
                    let pad = k.pad(&held, to, ms * MS);
                    // (An unknown context counts 100 ms late; until then the pad is the old table's.)
                    if to == UNKNOWN && ms < 1108 {
                        continue;
                    }
                    assert_eq!(pad, PadState::default(), "{from:?} to {to:?}, keys {mask:#b}, {ms} ms");
                    assert!(!fires_or_drives(&pad));
                }
            }
        }
    }

    #[test]
    fn caps_lock_switches_by_hand_while_the_context_is_unknown() {
        let mut k = kbm();
        // Unknown: on foot.
        assert_eq!(k.pad(&keys(b"W"), UNKNOWN, 0), PadState { left_y: 1.0, ..Default::default() });
        k.pad(&keys(&[]), UNKNOWN, 8 * MS);
        // Caps Lock: driving, once per press however long it is held.
        for ms in [16, 24, 500, 2000] {
            k.pad(&keys(&[VK_CAPITAL]), UNKNOWN, ms * MS);
            assert!(k.driving, "{ms} ms");
        }
        k.pad(&keys(&[]), UNKNOWN, 2008 * MS);
        assert_eq!(k.pad(&keys(b"W"), UNKNOWN, 2016 * MS), PadState { right_trigger: 1.0, ..Default::default() });
        // Caps Lock again, W still down: on foot, and W gives nothing until pressed again.
        assert_eq!(k.pad(&keys(&[b'W', VK_CAPITAL]), UNKNOWN, 3000 * MS), PadState::default());
        assert!(!k.driving);
        k.pad(&keys(&[]), UNKNOWN, 3008 * MS);
        // Driving by hand ends when F leaves the vehicle: W must not stay the trigger on foot.
        k.pad(&keys(&[VK_CAPITAL]), UNKNOWN, 4000 * MS);
        k.pad(&keys(&[]), UNKNOWN, 4008 * MS);
        assert!(k.driving);
        assert_eq!(k.pad(&keys(b"WF"), UNKNOWN, 5000 * MS), button(Y));
        assert!(!k.driving);
        // On foot F is just F.
        k.pad(&keys(&[]), UNKNOWN, 5008 * MS);
        k.pad(&keys(b"F"), UNKNOWN, 6000 * MS);
        assert!(!k.driving);
    }

    #[test]
    fn a_measured_context_wins_and_caps_lock_is_no_switch_then() {
        let mut k = kbm();
        // Driving by hand, then the runtime starts to tell: its word counts.
        k.pad(&keys(&[VK_CAPITAL]), UNKNOWN, 0);
        k.pad(&keys(&[]), UNKNOWN, 8 * MS);
        assert!(k.driving);
        k.pad(&keys(&[]), FOOT, 16 * MS);
        assert!(!k.driving);
        // Caps Lock (GTA V's special ability, pressed out of habit) does nothing on foot: W stays the stick.
        k.pad(&keys(&[VK_CAPITAL]), FOOT, 500 * MS);
        assert!(!k.driving);
        assert_eq!(k.pad(&keys(&[VK_CAPITAL, b'W']), FOOT, 600 * MS), PadState { left_y: 1.0, ..Default::default() });
        k.pad(&keys(&[]), FOOT, 700 * MS);
        // Nor in a vehicle, and F is just the Y button there.
        k.pad(&keys(&[]), CAR, 1000 * MS);
        assert!(k.driving);
        k.pad(&keys(&[VK_CAPITAL]), CAR, 2000 * MS);
        k.pad(&keys(b"F"), CAR, 2100 * MS);
        assert!(k.driving);
        k.pad(&keys(&[]), CAR, 2200 * MS);
        // The context is lost (nobody tells any more): on foot, not the driving by hand of before.
        k.pad(&keys(&[]), UNKNOWN, 3000 * MS);
        k.pad(&keys(&[]), UNKNOWN, 3100 * MS);
        assert!(!k.driving);
        // And Caps Lock is the switch again.
        k.pad(&keys(&[VK_CAPITAL]), UNKNOWN, 4000 * MS);
        assert!(k.driving);
    }

    #[test]
    fn a_context_nobody_renews_is_unknown() {
        let shared = Shared::new();
        assert_eq!(shared.get(0), UNKNOWN);
        assert_eq!(shared.get(10_000 * MS), UNKNOWN);
        shared.set(CAR, 1000 * MS);
        assert_eq!(shared.get(1000 * MS), CAR);
        assert_eq!(shared.get(1500 * MS), CAR);
        assert_eq!(shared.get(1501 * MS), UNKNOWN);
        shared.set(FOOT, 1600 * MS);
        assert_eq!(shared.get(1700 * MS), FOOT);
        shared.set(UNKNOWN, 1800 * MS);
        assert_eq!(shared.get(1800 * MS), UNKNOWN);
        // A reader whose clock is behind the writer's does not go wrong.
        shared.set(CAR, 5000 * MS);
        assert_eq!(shared.get(4000 * MS), CAR);
        // The stand-in pad lets go of a known context only after 100 ms of unknown, and then as on any change.
        let mut k = kbm();
        k.pad(&keys(&[]), CAR, 0);
        assert_eq!(k.pad(&keys(b"W"), CAR, 1000 * MS), PadState { right_trigger: 1.0, ..Default::default() });
        assert_eq!(k.pad(&keys(b"W"), UNKNOWN, 1010 * MS), PadState { right_trigger: 1.0, ..Default::default() });
        assert_eq!(k.pad(&keys(b"W"), UNKNOWN, 1100 * MS), PadState { right_trigger: 1.0, ..Default::default() });
        // Known again in time: nothing happened.
        assert_eq!(k.pad(&keys(b"W"), CAR, 1105 * MS), PadState { right_trigger: 1.0, ..Default::default() });
        assert_eq!(k.pad(&keys(b"W"), UNKNOWN, 2000 * MS), PadState { right_trigger: 1.0, ..Default::default() });
        assert_eq!(k.pad(&keys(b"W"), UNKNOWN, 2100 * MS), PadState::default());
        assert!(!k.driving);
    }

    #[test]
    fn the_switches_read() {
        assert_eq!(Config::parse(None, None, None), Config::default());
        assert_eq!(Config::default().layout, Layout::GtaV);
        assert_eq!(Config::default().drive, Drive::Auto);
        assert_eq!(Config::parse(Some("classic"), None, None).layout, Layout::Classic);
        assert_eq!(Config::parse(Some(" Classic "), None, None).layout, Layout::Classic);
        assert_eq!(Config::parse(Some("gta5"), None, None).layout, Layout::GtaV);
        assert_eq!(Config::parse(None, Some("on"), None).drive, Drive::On);
        assert_eq!(Config::parse(None, Some("OFF"), None).drive, Drive::Off);
        assert_eq!(Config::parse(None, Some("auto"), None).drive, Drive::Auto);
        assert_eq!(Config::parse(None, Some("what"), None).drive, Drive::Auto);
        assert_eq!(Config::parse(None, None, Some("0")).settle, 0);
        assert_eq!(Config::parse(None, None, Some("250")).settle, 250 * MS);
        assert_eq!(Config::parse(None, None, Some("99999")).settle, 3000 * MS);
        assert_eq!(Config::parse(None, None, Some("soon")).settle, 400 * MS);
    }

    #[test]
    fn the_forced_tables_and_the_classic_one() {
        // Forced on: driving whatever is measured, and Caps Lock is no switch.
        let mut k = Kbm::new(Config { drive: Drive::On, ..Config::default() });
        k.pad(&keys(&[]), FOOT, 0);
        assert_eq!(k.pad(&keys(b"W"), FOOT, 1000 * MS), PadState { right_trigger: 1.0, ..Default::default() });
        k.pad(&keys(&[VK_CAPITAL]), UNKNOWN, 2000 * MS);
        assert!(k.driving);
        // Forced off.
        let mut k = Kbm::new(Config { drive: Drive::Off, ..Config::default() });
        assert_eq!(k.pad(&keys(b"W"), CAR, 0), PadState { left_y: 1.0, ..Default::default() });
        k.pad(&keys(&[b'W', VK_CAPITAL]), CAR, 1000 * MS);
        assert!(!k.driving);
        // Classic: the table of before, whatever the context.
        let mut k = Kbm::new(Config { layout: Layout::Classic, ..Config::default() });
        for context in [UNKNOWN, FOOT, CAR] {
            let held = keys(&[b'W', b'V', b'Q', VK_MOUSE_RIGHT, VK_CAPITAL]);
            assert_eq!(k.pad(&held, context, 0), super::super::fallback(&held));
            assert_eq!(
                k.pad(&held, context, 0),
                PadState {
                    buttons: LEFT_SHOULDER,
                    left_y: 1.0,
                    left_trigger: 1.0,
                    right_trigger: 1.0,
                    ..Default::default()
                }
            );
        }
    }

    #[test]
    fn scripted_keys_press_the_on_foot_buttons() {
        assert_eq!(scripted_button(VK_RETURN), Some(A));
        assert_eq!(scripted_button(VK_ESCAPE), Some(MENU));
        assert_eq!(scripted_button(VK_BACK), Some(B));
        assert_eq!(scripted_button(VK_UP), Some(UP));
        assert_eq!(scripted_button(b'F'), Some(Y));
        // A stick or a trigger is no button; an unbound key is none.
        assert_eq!(scripted_button(b'W'), None);
        assert_eq!(scripted_button(VK_MOUSE_LEFT), None);
        assert_eq!(scripted_button(b'V'), None);
    }

    /// The tables `spec` makes, kept for the rest of the run (a [`Kbm`] holds them by a static reference).
    fn binds(spec: &str) -> &'static Binds {
        let (binds, skipped) = Binds::parse(Some(spec));
        assert!(skipped.is_empty(), "{skipped:?}");
        Box::leak(Box::new(binds))
    }

    /// What `key` does in the consts themselves, as `table` read them before `LEONIDA_KBM_BINDS`.
    fn const_outputs(driving: bool, key: u8) -> Vec<To> {
        let own = if driving { VEHICLE_ONLY } else { FOOT_ONLY };
        SHARED.iter().chain(own).filter(|(k, _)| *k == key).map(|(_, to)| *to).collect()
    }

    #[test]
    fn unset_binds_are_the_default_tables() {
        let consts = |driving: bool| -> Vec<Bind> {
            SHARED.iter().chain(if driving { VEHICLE_ONLY } else { FOOT_ONLY }).copied().collect()
        };
        for spec in [None, Some(""), Some("  "), Some(" ; ;; ")] {
            let (binds, skipped) = Binds::parse(spec);
            assert!(skipped.is_empty(), "{spec:?}");
            // The same binds in the same order, bind for bind.
            assert_eq!(binds.foot, consts(false), "{spec:?}");
            assert_eq!(binds.vehicle, consts(true), "{spec:?}");
            assert_eq!(binds, Binds::defaults());
            // And so every key gives what it gave, and changes with the table as it did (the old rule: the two
            // sequences of outputs differ).
            for key in 0..=u8::MAX {
                for driving in [false, true] {
                    assert_eq!(binds.outputs(driving, key).collect::<Vec<_>>(), const_outputs(driving, key));
                }
                assert_eq!(binds.changes(key), const_outputs(false, key) != const_outputs(true, key), "{key:#x}");
            }
        }
        // The tables in use, in a test run without the variable, are those.
        if std::env::var_os("LEONIDA_KBM_BINDS").is_none() {
            assert_eq!(Binds::from_env(), &Binds::defaults());
            assert!(table(false).eq(consts(false).iter()) && table(true).eq(consts(true).iter()));
        }
    }

    #[test]
    fn bind_entries_read() {
        let ok = |text: &str| entry(text).unwrap_or_else(|why| panic!("`{text}`: {why}"));
        let e = |scope, key, to| Entry { scope, key, to };
        assert_eq!(ok("foot:G=RT"), e(Scope::Foot, b'G', Some(To::RightTrigger)));
        // Any case, spaces around the parts.
        assert_eq!(ok(" Vehicle : numpad7 = lefty+ "), e(Scope::Vehicle, 0x67, Some(To::LeftY(1.0))));
        assert_eq!(ok("BOTH:g=square"), e(Scope::Both, b'G', Some(To::Button(X))));
        assert_eq!(ok("both:7=DpadUp"), e(Scope::Both, b'7', Some(To::Button(UP))));
        assert_eq!(ok("foot:Space=Cross"), e(Scope::Foot, VK_SPACE, Some(To::Button(A))));
        assert_eq!(ok("foot:LShift=LS"), e(Scope::Foot, VK_LSHIFT, Some(To::Button(LEFT_STICK))));
        assert_eq!(ok("foot:RCtrl=B"), e(Scope::Foot, VK_RCONTROL, Some(To::Button(B))));
        assert_eq!(ok("vehicle:MouseRight=LT"), e(Scope::Vehicle, VK_MOUSE_RIGHT, Some(To::LeftTrigger)));
        assert_eq!(ok("foot:MouseLeft=RT"), e(Scope::Foot, VK_MOUSE_LEFT, Some(To::RightTrigger)));
        assert_eq!(ok("foot:F5=View"), e(Scope::Foot, 0x74, Some(To::Button(VIEW))));
        assert_eq!(ok("foot:F12=Menu"), e(Scope::Foot, 0x7B, Some(To::Button(MENU))));
        assert_eq!(ok("foot:F=Y"), e(Scope::Foot, b'F', Some(To::Button(Y))));
        assert_eq!(ok("foot:Num0=RightX-"), e(Scope::Foot, VK_NUMPAD0, Some(To::RightX(-1.0))));
        assert_eq!(ok("vehicle:Esc=Menu"), e(Scope::Vehicle, VK_ESCAPE, Some(To::Button(MENU))));
        assert_eq!(ok("both:Enter=A"), e(Scope::Both, VK_RETURN, Some(To::Button(A))));
        assert_eq!(ok("both:Backspace=B"), e(Scope::Both, VK_BACK, Some(To::Button(B))));
        assert_eq!(ok("both:PageUp=RightY+"), e(Scope::Both, 0x21, Some(To::RightY(1.0))));
        assert_eq!(ok("foot:Tab=none"), e(Scope::Foot, VK_TAB, None));
        assert_eq!(ok("foot:Q=NONE"), e(Scope::Foot, b'Q', None));
        let named = [("Up", VK_UP), ("Down", VK_DOWN), ("Left", VK_LEFT), ("Right", VK_RIGHT), ("Numpad9", 0x69)];
        for (name, vk) in named {
            assert_eq!(ok(&format!("foot:{name}=A")).key, vk, "{name}");
        }
        // What does not read, each with why.
        for (text, why) in [
            ("G=RT", "no scope"),
            ("foot:G", "no `=action`"),
            ("feet:G=RT", "unknown scope"),
            ("foot:=RT", "unknown key"),
            ("foot:GG=RT", "unknown key"),
            ("foot:Shift=RT", "unknown key"),
            ("foot:F13=RT", "unknown key"),
            ("foot:F0=RT", "unknown key"),
            ("foot:F+1=RT", "unknown key"),
            ("foot:Numpad10=RT", "unknown key"),
            // Out of range before any arithmetic: no u8 overflow (a panic with overflow checks).
            ("foot:F144=RT", "unknown key"),
            ("foot:F255=RT", "unknown key"),
            ("foot:Numpad160=RT", "unknown key"),
            ("foot:Num250=RT", "unknown key"),
            ("foot:Numpad=RT", "unknown key"),
            ("foot:G=", "unknown action"),
            ("foot:G=Jump", "unknown action"),
            ("foot:G=LeftX", "unknown action"),
            ("foot:G=RT=LT", "unknown action"),
            ("::==", "unknown scope"),
        ] {
            let got = entry(text).expect_err(text);
            assert!(got.contains(why), "`{text}`: {got}");
        }
        // The runtime's own keys, bound or unbound.
        for key in ["F1", "f3", "F4", "F8", "F9", "LAlt", "RAlt", "CapsLock"] {
            for action in ["A", "none"] {
                let text = format!("both:{key}={action}");
                let got = entry(&text).expect_err(&text);
                assert!(got.contains("the runtime's own key"), "`{text}`: {got}");
            }
        }
    }

    #[test]
    fn a_bad_entry_is_skipped_by_name_and_the_others_count() {
        let (binds, skipped) =
            Binds::parse(Some("foot:G=RT; nonsense ;foot:F1=A;vehicle:G=Jump;both:T=Square;;foot:LAlt=none"));
        assert_eq!(
            skipped,
            [
                "LEONIDA_KBM_BINDS: `nonsense` skipped: no scope (`foot:`, `vehicle:` or `both:`)",
                "LEONIDA_KBM_BINDS: `foot:F1=A` skipped: `F1` is the runtime's own key: F1 opens the settings menu",
                "LEONIDA_KBM_BINDS: `vehicle:G=Jump` skipped: unknown action `Jump`",
                "LEONIDA_KBM_BINDS: `foot:LAlt=none` skipped: `LAlt` is the runtime's own key: Alt is Windows' (Alt+Tab, Alt+Enter)",
            ]
        );
        assert_eq!(binds.outputs(false, b'G').collect::<Vec<_>>(), [To::RightTrigger]);
        assert_eq!(binds.outputs(true, b'G').count(), 0);
        assert_eq!(binds.outputs(false, b'T').collect::<Vec<_>>(), [To::Button(X)]);
        assert_eq!(binds.outputs(true, b'T').collect::<Vec<_>>(), [To::Button(X)]);
        // Nothing else moved.
        for key in (0..=u8::MAX).filter(|k| !b"GT".contains(k)) {
            for driving in [false, true] {
                assert_eq!(binds.outputs(driving, key).collect::<Vec<_>>(), const_outputs(driving, key));
            }
        }
        // Whatever the text, no panic, and a reserved key is never in a table.
        for spec in [":", "=", ";", "a:b=c", "foot:\u{e9}=A", "both:F9=RT;both:CapsLock=LT", "foot:G=RT=LT;;;:=:"] {
            let (binds, _) = Binds::parse(Some(spec));
            for (vk, _) in RESERVED {
                assert!(binds.outputs(false, vk).chain(binds.outputs(true, vk)).next().is_none(), "{spec}");
            }
        }
    }

    #[test]
    fn none_unbinds_a_key_in_its_scope_only() {
        let b = binds("foot:R=none");
        assert_eq!(b.pad(false, |k| k == b'R'), PadState::default());
        assert_eq!(b.pad(true, |k| k == b'R'), button(X));
        assert!(b.changes(b'R'));
        let b = binds("vehicle:LShift=none");
        assert_eq!(b.pad(false, |k| k == VK_LSHIFT), button(LEFT_STICK));
        assert_eq!(b.pad(true, |k| k == VK_LSHIFT), PadState::default());
        let b = binds("both:Q=none");
        assert_eq!(b.pad(false, |k| k == b'Q'), PadState::default());
        assert_eq!(b.pad(true, |k| k == b'Q'), PadState::default());
        assert!(!b.changes(b'Q'));
        // An entry that names a default bind again changes nothing.
        let b = binds("foot:W=LeftY+;both:R=X");
        assert_eq!(b.outputs(false, b'W').collect::<Vec<_>>(), [To::LeftY(1.0)]);
        assert_eq!(b.outputs(true, b'W').collect::<Vec<_>>(), [To::RightTrigger]);
        assert!(!b.changes(b'R'));
    }

    #[test]
    fn several_keys_give_one_action_and_square_moves() {
        // R stays Square (the pad's X) and G and T are Square too, on foot only.
        let b = binds("foot:G=Square;foot:T=X");
        for &key in b"RGT" {
            assert_eq!(b.pad(false, |k| k == key), button(X), "{}", key as char);
        }
        assert_eq!(b.pad(false, |k| b"RGT".contains(&k)), button(X));
        assert_eq!(b.pad(true, |k| k == b'G'), PadState::default());
        // One key, several actions: both pressed at once.
        let b = binds("foot:G=A;foot:G=LeftX+;foot:G=A");
        assert_eq!(b.pad(false, |k| k == b'G'), PadState { buttons: A, left_x: 1.0, ..Default::default() });
        assert_eq!(b.outputs(false, b'G').count(), 2);
        // Square moved from R to G everywhere: R gives nothing, G is Square in both tables and carries over.
        let b = binds("both:R=none;both:G=Square");
        for driving in [false, true] {
            assert_eq!(b.pad(driving, |k| k == b'R'), PadState::default());
            assert_eq!(b.pad(driving, |k| k == b'G'), button(X));
        }
        assert!(!b.changes(b'G') && !b.changes(b'R'));
    }

    #[test]
    fn the_hand_over_covers_remapped_keys() {
        // R is Square in both tables by default and carries over a change of table...
        let mut k = kbm();
        k.pad(&keys(&[]), CAR, 0);
        assert_eq!(k.pad(&keys(b"R"), CAR, 1000 * MS), button(X));
        assert_eq!(k.pad(&keys(b"R"), FOOT, 1008 * MS), button(X));
        // ...but bound to RB on foot only, it is another input there: held across the change it gives nothing, nor
        // pressed during the pause, until it is let go and pressed again.
        let b = binds("foot:R=RB");
        assert!(b.changes(b'R'));
        let mut k = Kbm::with_binds(Config::default(), b);
        k.pad(&keys(&[]), CAR, 0);
        assert_eq!(k.pad(&keys(b"R"), CAR, 1000 * MS), button(X));
        for ms in [1008, 1200, 1400, 5000] {
            assert_eq!(k.pad(&keys(b"R"), FOOT, ms * MS), PadState::default(), "{ms} ms");
        }
        k.pad(&keys(&[]), FOOT, 5008 * MS);
        assert_eq!(k.pad(&keys(b"R"), FOOT, 5016 * MS), button(RIGHT_SHOULDER));
        // A key made a trigger in both tables, another one in each: never a shot that becomes the accelerator.
        let b = binds("foot:G=RT;vehicle:G=LT;foot:V=RT");
        let mut k = Kbm::with_binds(Config::default(), b);
        k.pad(&keys(&[]), FOOT, 0);
        assert_eq!(k.pad(&keys(b"GV"), FOOT, 1000 * MS), PadState { right_trigger: 1.0, ..Default::default() });
        for ms in [1008, 1399, 1400, 9000] {
            let pad = k.pad(&keys(b"GV"), CAR, ms * MS);
            assert_eq!(pad, PadState::default(), "{ms} ms");
        }
        k.pad(&keys(&[]), CAR, 9008 * MS);
        assert_eq!(k.pad(&keys(b"GV"), CAR, 9016 * MS), PadState { left_trigger: 1.0, ..Default::default() });
        // A key the same in both tables after the entries (`both:`) carries over as before.
        let mut k = Kbm::with_binds(Config::default(), binds("both:T=RS"));
        k.pad(&keys(&[]), FOOT, 0);
        assert_eq!(k.pad(&keys(b"T"), FOOT, 1000 * MS), button(RIGHT_STICK));
        assert_eq!(k.pad(&keys(b"T"), CAR, 1008 * MS), button(RIGHT_STICK));
        // The classic layout does not see the entries.
        let mut k = Kbm::with_binds(Config { layout: Layout::Classic, ..Config::default() }, binds("both:V=none"));
        let held = keys(b"V");
        assert_eq!(k.pad(&held, CAR, 0), super::super::fallback(&held));
        assert_eq!(k.pad(&held, CAR, 0).right_trigger, 1.0);
    }

    /// Caps Lock's driving table (no context measured), then `held` pressed at 1 s: the pad then and whether the
    /// driving table is still in use.
    fn by_hand_press(k: &mut Kbm, held: &[u8]) -> (PadState, bool) {
        k.pad(&keys(&[VK_CAPITAL]), UNKNOWN, 0);
        k.pad(&keys(&[]), UNKNOWN, 8 * MS);
        assert!(k.driving);
        let pad = k.pad(&keys(held), UNKNOWN, 1000 * MS);
        (pad, k.driving)
    }

    #[test]
    fn leaving_a_vehicle_by_hand_follows_the_remap() {
        // F remapped to RB in a vehicle: it is RB there and no longer leaves the driving table.
        let mut k = Kbm::with_binds(Config::default(), binds("vehicle:F=RB"));
        assert_eq!(by_hand_press(&mut k, b"F"), (button(RIGHT_SHOULDER), true));
        // G made Y in both tables, F RB: G leaves at once (its Y sent), F stays RB.
        let mut k = Kbm::with_binds(Config::default(), binds("both:F=RB;both:G=Y"));
        assert_eq!(by_hand_press(&mut k, b"G"), (button(Y), false));
        let mut k = Kbm::with_binds(Config::default(), binds("both:F=RB;both:G=Y"));
        assert_eq!(by_hand_press(&mut k, b"F"), (button(RIGHT_SHOULDER), true));
        // G Y in a vehicle only (RB on foot): the driving table stays while it is held, so the title gets its Y,
        // and the on-foot table comes when it is let go; G then gives nothing until pressed again... it is let go.
        let mut k = Kbm::with_binds(Config::default(), binds("vehicle:G=Y;foot:G=RB"));
        assert_eq!(by_hand_press(&mut k, b"G"), (button(Y), true));
        assert_eq!(k.pad(&keys(b"G"), UNKNOWN, 1100 * MS), button(Y));
        assert!(k.driving);
        k.pad(&keys(&[]), UNKNOWN, 1200 * MS);
        assert!(!k.driving);
        // On foot G is RB; W is the stick again, not the trigger.
        assert_eq!(k.pad(&keys(b"W"), UNKNOWN, 2000 * MS), PadState { left_y: 1.0, ..Default::default() });
        k.pad(&keys(&[]), UNKNOWN, 2008 * MS);
        assert_eq!(k.pad(&keys(b"G"), UNKNOWN, 2016 * MS), button(RIGHT_SHOULDER));
        // A tap of G inside the hand-over pause after Caps Lock (no Y sent): still driving after it is let go.
        let mut k = Kbm::with_binds(Config::default(), binds("vehicle:G=Y;foot:G=RB"));
        k.pad(&keys(&[VK_CAPITAL]), UNKNOWN, 0);
        assert_eq!(k.pad(&keys(b"G"), UNKNOWN, 16 * MS), PadState::default());
        assert!(k.driving);
        k.pad(&keys(&[]), UNKNOWN, 24 * MS);
        assert!(k.driving, "a swallowed tap leaves nobody");
        assert_eq!(k.leaving, None);
        // Held through the pause, its Y goes out and letting it go switches.
        k.pad(&keys(b"G"), UNKNOWN, 100 * MS);
        assert_eq!(k.pad(&keys(b"G"), UNKNOWN, 600 * MS), button(Y));
        k.pad(&keys(&[]), UNKNOWN, 700 * MS);
        assert!(!k.driving);
        // Caps Lock while G is held to leave: Caps Lock's word counts, the leaving is dropped.
        let mut k = Kbm::with_binds(Config::default(), binds("vehicle:G=Y;foot:G=RB"));
        by_hand_press(&mut k, b"G");
        k.pad(&keys(&[b'G', VK_CAPITAL]), UNKNOWN, 1100 * MS);
        assert!(!k.driving);
        assert_eq!(k.leaving, None);
    }
}
