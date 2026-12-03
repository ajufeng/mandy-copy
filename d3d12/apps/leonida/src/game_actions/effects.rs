//! Trainer items done by the title's script natives, called by their hashes ([`Game::native`]): the player's
//! visibility, ragdoll, stamina and run speed, the current vehicle (repair, wash, set upright, invincible, more
//! power), the weapon in hand (no reload, ammunition kept full) and the world (traffic, pedestrians, random police,
//! gravity).
//!
//! The hashes, argument cells and confidence levels are modpapi/scripthook-vi's native database for 1.0.2.1 (CC BY
//! 4.0; "GTA VI NativeDB from ScriptHook VI"); each entry below names its confidence. An entity is a reference of
//! two slots (as PLAYER_PED_ID gives it), a float one slot with its bits in the low half, a BOOL one slot.
//!
//! A toggle is set when the menu changes it and then kept up on the title's thread while it is on: the natives
//! named `..._THIS_FRAME`, and the move rate and power overrides, hold for one update only and are given at every
//! update; the rest are given again now and then, since a ped or a vehicle made anew (after a death, a switch of
//! character, another car) does not carry them. A toggle whose subject is missing (no vehicle) waits quietly.

use super::joaat;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::{Game, PLAYER_PED_ID, SET_ENTITY_INVINCIBLE, log};

/// SET_ENTITY_VISIBLE (Entity, BOOL): corroborated.
const SET_ENTITY_VISIBLE: u64 = 0x37B2_7ED0_E86B_4B03;
/// SET_PED_CAN_RAGDOLL (Ped, BOOL): corroborated.
const SET_PED_CAN_RAGDOLL: u64 = 0xA95A_B1D5_4ED7_C88F;
/// _RESTORE_PED_STAMINA (Ped, float): a `guide` name, not checked against the binary by the database.
const RESTORE_PED_STAMINA: u64 = 0x7640_5DE0_98A9_7F2F;
/// SET_PED_MOVE_RATE_OVERRIDE (Ped, float): corroborated.
const SET_PED_MOVE_RATE_OVERRIDE: u64 = 0x5AF5_C62E_F7A4_07F0;
/// GET_VEHICLE_PED_IS_USING (Ped, BOOL) -> Vehicle: corroborated.
const GET_VEHICLE_PED_IS_USING: u64 = 0xE5D1_5782_9F6B_52FE;
/// SET_VEHICLE_FIXED (Vehicle): corroborated.
const SET_VEHICLE_FIXED: u64 = 0x562E_51A9_867E_ED7D;
/// SET_VEHICLE_DIRT_LEVEL (Vehicle, float): corroborated.
const SET_VEHICLE_DIRT_LEVEL: u64 = 0x116E_A2F5_8A73_CB9F;
/// SET_VEHICLE_ON_GROUND_PROPERLY (Vehicle, BOOL, int, BOOL) -> BOOL: corroborated; what the last three do is not
/// known, they are given as 0.
const SET_VEHICLE_ON_GROUND_PROPERLY: u64 = 0xFE1F_80AD_8D9C_CCDA;
/// SET_VEHICLE_CHEAT_POWER_INCREASE (Vehicle, float): inferred-medium.
const SET_VEHICLE_CHEAT_POWER_INCREASE: u64 = 0xAD41_E5E7_3182_066B;
/// SET_PED_INFINITE_AMMO_CLIP (Ped, BOOL): corroborated.
const SET_PED_INFINITE_AMMO_CLIP: u64 = 0x4943_58BE_0455_E1F9;
/// _REFILL_AMMO_IN_CURRENT_PED_WEAPON (Ped) -> BOOL: a `guide` name.
const REFILL_AMMO_IN_CURRENT_PED_WEAPON: u64 = 0x543F_AA0B_F5D5_4848;
/// _SET_DISABLE_PLAYER_WANTED_LEVEL (Ped player, BOOL disable), SET_POLICE_IGNORE_PLAYER (Ped player, BOOL),
/// SET_MAX_WANTED_LEVEL (int) and GET_MAX_WANTED_LEVEL () -> int. Together they keep the police away on 1.0.2.1
/// (seen in game: crimes gave no stars).
const SET_DISABLE_PLAYER_WANTED_LEVEL: u64 = 0xC6E0_04E4_798B_2EC7;
const SET_POLICE_IGNORE_PLAYER: u64 = 0x3CDC_5451_252F_7504;
const SET_MAX_WANTED_LEVEL: u64 = 0x11DC_91E6_D75B_42D3;
const GET_MAX_WANTED_LEVEL: u64 = 0x1D48_67B5_2FB3_052E;
/// The most stars the title allowed before Never wanted set it to 0 (-1: not read yet).
static MAX_WANTED_BEFORE: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);

/// The faster run's move rate, the vehicle's power with Speed boost, and the stamina given back.
const FAST_RUN_RATE: f32 = 1.45;
/// SET_VEHICLE_TYRES_CAN_BURST (Vehicle, BOOL).
const SET_VEHICLE_TYRES_CAN_BURST: u64 = 0xCAEF_901A_142F_5B16;
/// SET_VEHICLE_TYRE_FIXED (Vehicle, int tyre).
const SET_VEHICLE_TYRE_FIXED: u64 = 0xE96D_F8FD_94B9_3678;
/// SET_VEHICLE_HAS_UNBREAKABLE_LIGHTS (Vehicle, BOOL).
const SET_VEHICLE_HAS_UNBREAKABLE_LIGHTS: u64 = 0xFD75_FA0D_36FC_7AA1;
/// WASH_DECALS_FROM_VEHICLE (Vehicle, float) and REMOVE_DECALS_FROM_VEHICLE (Vehicle): marks, blood, mud.
const WASH_DECALS_FROM_VEHICLE: u64 = 0x4DBA_312A_4981_EA48;
const REMOVE_DECALS_FROM_VEHICLE: u64 = 0x28D1_EA2E_EAD3_4512;
/// The tyres a vehicle can have, as the studio's earlier games number them (0 to 5, then the trailers' 45 and 47).
const TYRES: [u64; 8] = [0, 1, 2, 3, 4, 5, 45, 47];
const BOOST_POWER: f32 = 1.8;
const STAMINA: f32 = 100.0;

/// How a toggle is kept up while on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keep {
    /// Given at every update: the native holds for one only.
    EveryUpdate,
    /// Given again every so many updates.
    Every(u64),
}

/// A trainer toggle done by natives.
struct Toggle {
    id: &'static str,
    natives: &'static [u64],
    keep: Keep,
    /// Gives the title the toggle's state (`on`); `Err` with why it could not (no vehicle, ...).
    set: unsafe fn(&Game, bool) -> Result<(), String>,
}

/// A trainer action done by natives: once, when asked.
struct Action {
    id: &'static str,
    natives: &'static [u64],
    run: unsafe fn(&Game) -> Result<String, String>,
}

static TOGGLES: [Toggle; 11] = [
    Toggle { id: "player.invisible", natives: &[PLAYER_PED_ID, SET_ENTITY_VISIBLE], keep: Keep::Every(60), set: invisible },
    Toggle { id: "player.no_ragdoll", natives: &[PLAYER_PED_ID, SET_PED_CAN_RAGDOLL], keep: Keep::Every(60), set: no_ragdoll },
    Toggle { id: "player.stamina", natives: &[PLAYER_PED_ID, RESTORE_PED_STAMINA], keep: Keep::Every(15), set: stamina },
    Toggle { id: "player.fast_run", natives: &[PLAYER_PED_ID, SET_PED_MOVE_RATE_OVERRIDE], keep: Keep::EveryUpdate, set: fast_run },
    Toggle {
        id: "vehicle.god",
        natives: &[PLAYER_PED_ID, GET_VEHICLE_PED_IS_USING, SET_ENTITY_INVINCIBLE],
        keep: Keep::Every(30),
        set: vehicle_god,
    },
    Toggle {
        id: "vehicle.boost",
        natives: &[PLAYER_PED_ID, GET_VEHICLE_PED_IS_USING, SET_VEHICLE_CHEAT_POWER_INCREASE],
        keep: Keep::EveryUpdate,
        set: boost,
    },
    Toggle {
        id: "vehicle.tyres",
        natives: &[PLAYER_PED_ID, GET_VEHICLE_PED_IS_USING, SET_VEHICLE_TYRES_CAN_BURST],
        keep: Keep::Every(60),
        set: tyres,
    },
    Toggle {
        id: "vehicle.lights",
        natives: &[PLAYER_PED_ID, GET_VEHICLE_PED_IS_USING, SET_VEHICLE_HAS_UNBREAKABLE_LIGHTS],
        keep: Keep::Every(60),
        set: lights,
    },
    Toggle { id: "weapons.no_reload", natives: &[PLAYER_PED_ID, SET_PED_INFINITE_AMMO_CLIP], keep: Keep::Every(60), set: no_reload },
    Toggle {
        id: "weapons.infinite_ammo",
        natives: &[PLAYER_PED_ID, SET_PED_INFINITE_AMMO_CLIP],
        keep: Keep::Every(15),
        set: infinite_ammo,
    },
    Toggle {
        id: "player.never_wanted",
        natives: &[PLAYER_PED_ID, SET_DISABLE_PLAYER_WANTED_LEVEL, SET_POLICE_IGNORE_PLAYER, SET_MAX_WANTED_LEVEL, GET_MAX_WANTED_LEVEL],
        keep: Keep::Every(30),
        set: never_wanted,
    },
];

static ACTIONS: [Action; 7] = [
    Action {
        id: "vehicle.tracker",
        natives: &[PLAYER_PED_ID, GET_VEHICLE_PED_IS_USING, TRACKER_QUERY, TRACKER_SET_A, TRACKER_SET_B],
        run: tracker,
    },
    Action { id: "vehicle.repair", natives: &[PLAYER_PED_ID, GET_VEHICLE_PED_IS_USING, SET_VEHICLE_FIXED], run: repair },
    Action { id: "vehicle.fix_tyres", natives: &[PLAYER_PED_ID, GET_VEHICLE_PED_IS_USING, SET_VEHICLE_TYRE_FIXED], run: fix_tyres },
    Action { id: "player.cash", natives: &[], run: cash },
    Action { id: "vehicle.parts", natives: &[PLAYER_PED_ID, GET_VEHICLE_PED_IS_USING], run: parts },
    Action { id: "vehicle.clean", natives: &[PLAYER_PED_ID, GET_VEHICLE_PED_IS_USING, SET_VEHICLE_DIRT_LEVEL], run: clean },
    Action {
        id: "vehicle.flip",
        natives: &[PLAYER_PED_ID, GET_VEHICLE_PED_IS_USING, SET_VEHICLE_ON_GROUND_PROPERLY],
        run: flip,
    },
];

const COUNT: usize = TOGGLES.len();

/// Per toggle (the table's order): on, changed since given, the update it was last given at,
/// and whether keeping it up failed (logged once until it works again).
static ON: [AtomicBool; COUNT] = [const { AtomicBool::new(false) }; COUNT];
static CHANGED: [AtomicBool; COUNT] = [const { AtomicBool::new(false) }; COUNT];
static AT: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];
static FAILING: [AtomicBool; COUNT] = [const { AtomicBool::new(false) }; COUNT];

fn toggles() -> impl Iterator<Item = (usize, &'static Toggle)> {
    TOGGLES.iter().enumerate()
}

fn toggle(id: &str) -> Option<(usize, &'static Toggle)> {
    toggles().find(|(_, t)| t.id == id)
}

/// The index of the action `id`, for [`super::Request::Effect`].
pub(super) fn action_index(id: &str) -> Option<usize> {
    ACTIONS.iter().position(|a| a.id == id)
}

/// Whether the menu item `id` is done here, and if so whether it can be now.
pub(super) fn available(game: &Game, id: &str) -> Option<Result<(), String>> {
    let natives = toggle(id).map(|(_, t)| t.natives).or_else(|| ACTIONS.iter().find(|a| a.id == id).map(|a| a.natives))?;
    let needs_player = natives.contains(&PLAYER_PED_ID);
    // These read or write the title's memory at 1.0.2.1's places: not offered on another build.
    if matches!(id, "player.cash" | "vehicle.parts") && !known_build(game) {
        return Some(Err("Not in this executable: the places it uses are 1.0.2.1's.".to_owned()));
    }
    Some(game.ready(&[], needs_player).and_then(|()| {
        natives
            .iter()
            .all(|&hash| game.natives.find(hash).is_some())
            .then_some(())
            .ok_or_else(|| "Not in this executable: the title's natives for it were not found.".to_owned())
    }))
}

/// A toggle's state as the menu last set it.
pub(super) fn value(id: &str) -> Option<bool> {
    toggle(id).map(|(i, _)| ON[i].load(Ordering::Relaxed))
}

/// The menu sets a toggle: given to the title at its next update.
pub(super) fn set(id: &str, on: bool) -> Option<String> {
    let (i, t) = toggle(id)?;
    ON[i].store(on, Ordering::Relaxed);
    // Release: the title's thread that sees CHANGED (Acquire) sees this ON too.
    CHANGED[i].store(true, Ordering::Release);
    Some(format!("{}: {}.", t.id, if on { "on" } else { "off" }))
}

/// Whether there is something to give the title at this update.
pub(super) fn waits(frame: u64) -> bool {
    toggles().any(|(i, t)| CHANGED[i].load(Ordering::Relaxed) || due(i, t, frame))
}

fn due(i: usize, t: &Toggle, frame: u64) -> bool {
    ON[i].load(Ordering::Relaxed)
        && match t.keep {
            Keep::EveryUpdate => true,
            Keep::Every(n) => frame >= AT[i].load(Ordering::Relaxed) + n,
        }
}

/// Runs the action at `index` ([`action_index`]).
///
/// # Safety
/// On the title's thread, from the deferred call.
pub(super) unsafe fn run(game: &Game, index: usize) -> Result<String, String> {
    let action = ACTIONS.get(index).ok_or("no such action")?;
    // SAFETY: forwarded from this function's contract.
    unsafe { (action.run)(game) }.map(|line| format!("{}: {line}", action.id))
}

/// Gives the title what changed and keeps up what is on.
///
/// # Safety
/// On the title's thread, from the deferred call.
pub(super) unsafe fn keep_up(game: &Game, frame: u64) {
    for (i, t) in toggles() {
        let changed = CHANGED[i].swap(false, Ordering::Acquire);
        if !changed && !due(i, t, frame) {
            continue;
        }
        let on = ON[i].load(Ordering::Relaxed);
        AT[i].store(frame, Ordering::Relaxed);
        // SAFETY: forwarded from this function's contract.
        match unsafe { (t.set)(game, on) } {
            Ok(()) => {
                if changed || FAILING[i].swap(false, Ordering::Relaxed) {
                    log(&format!("update {frame}: {} {}", t.id, if on { "on" } else { "off" }));
                }
            }
            Err(why) => {
                if changed || !FAILING[i].swap(true, Ordering::Relaxed) {
                    log(&format!("update {frame}: {} {}: {why}", t.id, if on { "on" } else { "off" }));
                }
            }
        }
    }
}

fn float(v: f32) -> u64 {
    u64::from(v.to_bits())
}

impl Game {
    /// The player's ped as a script reference of two slots.
    ///
    /// # Safety
    /// On the title's thread, from the deferred call.
    unsafe fn player_ref(&self) -> Result<[u64; 2], String> {
        // SAFETY: forwarded from this function's contract; PLAYER_PED_ID takes no arguments.
        let me = unsafe { self.native(PLAYER_PED_ID, &[]) }?;
        if me[0] == 0 {
            return Err("no player reference".into());
        }
        Ok([me[0], me[1]])
    }

    /// The vehicle the player is in (or using) as a reference of two slots.
    ///
    /// # Safety
    /// On the title's thread, from the deferred call.
    unsafe fn vehicle_ref(&self) -> Result<[u64; 2], String> {
        // SAFETY: forwarded from this function's contract.
        let [p0, p1] = unsafe { self.player_ref() }?;
        // SAFETY: as above; GET_VEHICLE_PED_IS_USING with the ped's two slots and its flag.
        let car = unsafe { self.native(GET_VEHICLE_PED_IS_USING, &[p0, p1, 0]) }?;
        if car[0] == 0 {
            return Err("the player is not in a vehicle".into());
        }
        Ok([car[0], car[1]])
    }

    /// `hash` on the player's ped with `rest` after it.
    ///
    /// # Safety
    /// On the title's thread, from the deferred call, with the arguments that native takes after a ped.
    unsafe fn on_player(&self, hash: u64, rest: &[u64]) -> Result<(), String> {
        // SAFETY: forwarded from this function's contract.
        let [p0, p1] = unsafe { self.player_ref() }?;
        let args: Vec<u64> = [p0, p1].into_iter().chain(rest.iter().copied()).collect();
        // SAFETY: as above.
        unsafe { self.native(hash, &args) }.map(|_| ())
    }

    /// `hash` on the player's vehicle with `rest` after it.
    ///
    /// # Safety
    /// On the title's thread, from the deferred call, with the arguments that native takes after a vehicle.
    unsafe fn on_vehicle(&self, hash: u64, rest: &[u64]) -> Result<(), String> {
        // SAFETY: forwarded from this function's contract.
        let [v0, v1] = unsafe { self.vehicle_ref() }?;
        let args: Vec<u64> = [v0, v1].into_iter().chain(rest.iter().copied()).collect();
        // SAFETY: as above.
        unsafe { self.native(hash, &args) }.map(|_| ())
    }
}

// The toggles and actions. Each runs on the title's thread, from the deferred call (their callers' contract).

unsafe fn invisible(game: &Game, on: bool) -> Result<(), String> {
    // SAFETY: SET_ENTITY_VISIBLE takes the ped and a BOOL.
    unsafe { game.on_player(SET_ENTITY_VISIBLE, &[u64::from(!on)]) }
}

unsafe fn no_ragdoll(game: &Game, on: bool) -> Result<(), String> {
    // SAFETY: SET_PED_CAN_RAGDOLL takes the ped and a BOOL.
    unsafe { game.on_player(SET_PED_CAN_RAGDOLL, &[u64::from(!on)]) }
}

unsafe fn stamina(game: &Game, on: bool) -> Result<(), String> {
    if !on {
        return Ok(());
    }
    // SAFETY: _RESTORE_PED_STAMINA takes the ped and a float.
    unsafe { game.on_player(RESTORE_PED_STAMINA, &[float(STAMINA)]) }
}

unsafe fn fast_run(game: &Game, on: bool) -> Result<(), String> {
    // SAFETY: SET_PED_MOVE_RATE_OVERRIDE takes the ped and a float; 1 is the ped's own rate.
    unsafe { game.on_player(SET_PED_MOVE_RATE_OVERRIDE, &[float(if on { FAST_RUN_RATE } else { 1.0 })]) }
}

unsafe fn vehicle_god(game: &Game, on: bool) -> Result<(), String> {
    // SAFETY: SET_ENTITY_INVINCIBLE takes the vehicle and a BOOL.
    unsafe { game.on_vehicle(SET_ENTITY_INVINCIBLE, &[u64::from(on)]) }
}

unsafe fn boost(game: &Game, on: bool) -> Result<(), String> {
    // SAFETY: SET_VEHICLE_CHEAT_POWER_INCREASE takes the vehicle and a float; 1 is its own power.
    unsafe { game.on_vehicle(SET_VEHICLE_CHEAT_POWER_INCREASE, &[float(if on { BOOST_POWER } else { 1.0 })]) }
}

/// No reload and Infinite ammo both hold the clip: it stays infinite while either is on, so turning one off
/// does not take it from the other.
fn infinite_clip() -> u64 {
    u64::from(value("weapons.no_reload") == Some(true) || value("weapons.infinite_ammo") == Some(true))
}

unsafe fn no_reload(game: &Game, _on: bool) -> Result<(), String> {
    // SAFETY: SET_PED_INFINITE_AMMO_CLIP takes the ped and a BOOL.
    unsafe { game.on_player(SET_PED_INFINITE_AMMO_CLIP, &[infinite_clip()]) }
}

unsafe fn infinite_ammo(game: &Game, on: bool) -> Result<(), String> {
    // The refill alone did nothing in the title (2026-12-02): its ammunition is kept elsewhere. A clip that never
    // empties never draws on the reserve, so the ammunition does not go down; the refill is still asked, when there.
    // SAFETY: SET_PED_INFINITE_AMMO_CLIP takes the ped and a BOOL.
    unsafe { game.on_player(SET_PED_INFINITE_AMMO_CLIP, &[infinite_clip()]) }?;
    if on && game.natives.find(REFILL_AMMO_IN_CURRENT_PED_WEAPON).is_some() {
        // SAFETY: _REFILL_AMMO_IN_CURRENT_PED_WEAPON takes the ped.
        let _ = unsafe { game.on_player(REFILL_AMMO_IN_CURRENT_PED_WEAPON, &[]) };
    }
    Ok(())
}

/// The police never look for the player: the title's wanted level disabled for the player, the police told to ignore
/// them, the most stars allowed 0 (put back as it was when off), and stars already there cleared.
unsafe fn never_wanted(game: &Game, on: bool) -> Result<(), String> {
    if on && MAX_WANTED_BEFORE.load(Ordering::Relaxed) < 0 {
        // SAFETY: GET_MAX_WANTED_LEVEL takes no arguments.
        let max = unsafe { game.native(GET_MAX_WANTED_LEVEL, &[]) }?[0] as u32 as i32;
        MAX_WANTED_BEFORE.store(i64::from(max.clamp(1, 6)), Ordering::Relaxed);
    }
    // SAFETY: the player's two slots, then a BOOL.
    unsafe { game.on_player(SET_DISABLE_PLAYER_WANTED_LEVEL, &[u64::from(on)]) }?;
    // SAFETY: as above.
    unsafe { game.on_player(SET_POLICE_IGNORE_PLAYER, &[u64::from(on)]) }?;
    let max = if on { 0 } else { MAX_WANTED_BEFORE.swap(-1, Ordering::Relaxed).max(1) as u64 };
    // SAFETY: SET_MAX_WANTED_LEVEL takes an int.
    unsafe { game.native(SET_MAX_WANTED_LEVEL, &[max]) }?;
    if on && game.natives.find(super::CLEAR_PLAYER_WANTED_LEVEL).is_some() {
        // SAFETY: CLEAR_PLAYER_WANTED_LEVEL takes the player's two slots.
        unsafe { game.on_player(super::CLEAR_PLAYER_WANTED_LEVEL, &[]) }?;
    }
    Ok(())
}

/// Natives the title's scripts call with a vehicle and a tracker kind (`integrated_tracker`, `tracker`,
/// `advanced_tracker`, `military_tracker`, joaat): unnamed in nativedb. `_0x5F92584040AFFA8B` returns an int (has
/// it?), the two others are void (add / remove, which is which not known yet).
const TRACKER_QUERY: u64 = 0x5F92_5840_40AF_FA8B;
const TRACKER_SET_A: u64 = 0xBAF4_5734_DD93_7C4E;
const TRACKER_SET_B: u64 = 0xF8D9_720A_B963_3C40;

/// Remove tracker (experimental: unnamed natives, argument shapes guessed): the current vehicle's "tracker" slot (the
/// query gave `advanced_tracker` for a spawned car), then each unnamed setter given the slot's kind and 0 (empty),
/// then the kind and the tracker it holds, asking again after each and stopping only once the slot reads empty (a
/// change to another tracker is not a removal). Each step is logged, and the line says whether the slot ended empty.
unsafe fn tracker(game: &Game) -> Result<String, String> {
    // SAFETY: forwarded from this function's contract.
    let car = unsafe { game.vehicle_ref() }?;
    let slot = u64::from(joaat("tracker"));
    // SAFETY: as above; the vehicle's two slots, then an int.
    let ask = || unsafe { game.native(TRACKER_QUERY, &[car[0], car[1], slot]) }.map(|r| r[0] as u32);
    let before = ask()?;
    let mut line = format!("tracker slot holds {before:#010x}");
    if before == 0 {
        return Ok(line + " (none)");
    }
    let held = u64::from(before);
    let tries: [(u64, &[u64]); 6] = [
        (TRACKER_SET_B, &[slot, 0]),
        (TRACKER_SET_A, &[slot, 0]),
        (TRACKER_SET_B, &[held]),
        (TRACKER_SET_A, &[held]),
        (TRACKER_SET_B, &[0]),
        (TRACKER_SET_A, &[0]),
    ];
    for (setter, rest) in tries {
        let args: Vec<u64> = [car[0], car[1]].into_iter().chain(rest.iter().copied()).collect();
        // SAFETY: as above; each setter with the vehicle's two slots and ints after them.
        unsafe { game.native(setter, &args) }?;
        let after = ask()?;
        line += &format!("; {setter:#018x}{rest:x?} -> {after:#010x}");
        if after == 0 {
            return Ok(line + " (removed)");
        }
    }
    Ok(line + " (still held)")
}

/// After a spawn: the update until which the next vehicle the player gets into has its tracker taken out (0: none),
/// and the vehicle the player was in at the spawn (never that one).
static TRACKER_AFTER_SPAWN: std::sync::Mutex<Option<(u64, Option<[u64; 2]>)>> = std::sync::Mutex::new(None);
/// How many updates a spawned vehicle is waited for (some minutes at the title's rates here), and how often.
const TRACKER_WAIT: u64 = 3_600;
const TRACKER_EVERY: u64 = 15;

/// A vehicle was spawned at `frame`: the next one the player gets into has its tracker taken out.
///
/// # Safety
/// On the title's thread, from the deferred call.
pub(super) unsafe fn spawned(game: &Game, frame: u64) {
    // SAFETY: forwarded from this function's contract.
    let was_in = unsafe { game.vehicle_ref() }.ok();
    *TRACKER_AFTER_SPAWN.lock().unwrap_or_else(|e| e.into_inner()) = Some((frame + TRACKER_WAIT, was_in));
}

/// Takes the tracker out of the spawned vehicle once the player is in it (see [`spawned`]).
///
/// # Safety
/// On the title's thread, from the deferred call.
pub(super) unsafe fn tracker_after_spawn(game: &Game, frame: u64) {
    let mut pending = TRACKER_AFTER_SPAWN.lock().unwrap_or_else(|e| e.into_inner());
    let Some((until, was_in)) = *pending else { return };
    if frame > until {
        *pending = None;
        log(&format!("update {frame}: tracker after spawn: no new vehicle entered"));
        return;
    }
    if !frame.is_multiple_of(TRACKER_EVERY) {
        return;
    }
    // SAFETY: forwarded from this function's contract.
    let Ok(car) = (unsafe { game.vehicle_ref() }) else { return };
    if Some(car) == was_in {
        return;
    }
    *pending = None;
    drop(pending);
    // SAFETY: as above.
    match unsafe { tracker(game) } {
        Ok(line) => log(&format!("update {frame}: tracker after spawn: {line}")),
        Err(why) => log(&format!("update {frame}: tracker after spawn failed: {why}")),
    }
}

unsafe fn repair(game: &Game) -> Result<String, String> {
    // SAFETY: SET_VEHICLE_FIXED takes the vehicle.
    unsafe { game.on_vehicle(SET_VEHICLE_FIXED, &[]) }.map(|()| "the vehicle repaired".into())
}

unsafe fn clean(game: &Game) -> Result<String, String> {
    // SAFETY: SET_VEHICLE_DIRT_LEVEL takes the vehicle and a float.
    unsafe { game.on_vehicle(SET_VEHICLE_DIRT_LEVEL, &[float(0.0)]) }?;
    // The marks too, where this executable has the natives for them (not its paint's wear: no native for that).
    let mut marks = 0;
    if game.natives.find(WASH_DECALS_FROM_VEHICLE).is_some() {
        // SAFETY: WASH_DECALS_FROM_VEHICLE takes the vehicle and a float (1: all).
        marks += usize::from(unsafe { game.on_vehicle(WASH_DECALS_FROM_VEHICLE, &[float(1.0)]) }.is_ok());
    }
    if game.natives.find(REMOVE_DECALS_FROM_VEHICLE).is_some() {
        // SAFETY: REMOVE_DECALS_FROM_VEHICLE takes the vehicle.
        marks += usize::from(unsafe { game.on_vehicle(REMOVE_DECALS_FROM_VEHICLE, &[]) }.is_ok());
    }
    Ok(format!("the vehicle washed ({marks} of 2 mark removals given)"))
}

/// 1.0.2.1: the title's script reference (two slots) to entity resolver its vehicle commands call first.
const FN_ENTITY_FROM_REF: usize = 0x00D3_5050;
/// 1.0.2.1: where the title keeps its inventory manager (a pointer), which maps inventory ids to inventories.
/// The way to the cash carried below is fraustiz/fro-trainer's (`samples/trainer/trainer.hpp`, `trainer::cash`,
/// MIT licence), found from the title's balance native; rewritten here, not copied.
const CASH_MANAGER: usize = 0x0A92_2BD8;
/// The player's inventory (Jason), and the title's cap on cash carried.
const CASH_INVENTORY: u32 = 0xC000_0003;
const CASH_CAP: u32 = 20_000;


/// In a map of `count` groups of 16 control bytes then 16 slots of `slot` bytes (a control byte with its top bit
/// set is an empty slot), each slot's 64-bit value at `value_at`, with its first 32-bit word.
fn map_slots(groups: usize, count: u32, slot: usize, value_at: usize) -> Vec<(u32, usize)> {
    use crate::player::mem;
    let mut out = Vec::new();
    if groups < 0x1_0000 || count == 0 || count > 4096 {
        return out;
    }
    let size = 16 + 16 * slot;
    for i in 0..count as usize {
        let Some(g) = mem::read_vec(groups + i * size, size) else { break };
        for s in (0..16).filter(|&s| g[s] & 0x80 == 0) {
            let at = 16 + s * slot;
            let key = u32::from_le_bytes([g[at], g[at + 1], g[at + 2], g[at + 3]]);
            let value = u64::from_le_bytes(g[at + value_at..at + value_at + 8].try_into().unwrap_or_default());
            out.push((key, value as usize));
        }
    }
    out
}

/// Where the cash the player carries is counted (a u32), found the way the title's balance native finds it: the
/// inventory manager's map (count +0x77C8, groups +0x77D0, slots of {u32 id, u64 inventory}) gives the player's
/// inventory; its tag at +0x0C and its item map at +0x10 (count +0x60, groups +0x68, slots of {16-byte id, u64
/// item}); an item's amount at +0x18, its parent at +0x30, its definition at +0x38 (name +0x08, category +0x10),
/// its place in its parent at +0x40. The item map is shared with another inventory that has cash of its own: the
/// player's is the "currency_cash" item filed, up its parents, under the one whose place is the player's tag.
fn cash_amount_at(base: usize) -> Option<usize> {
    use crate::player::mem;
    let word = |at: usize| mem::read_vec(at, 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let ptr = |at: usize| mem::read_u64(at).map(|v| v as usize).filter(|&v| v >= 0x1_0000);
    let manager = ptr(base + CASH_MANAGER)?;
    let inventories = map_slots(ptr(manager + 0x77D0)?, word(manager + 0x77C8)?, 16, 8);
    let inventory = inventories.iter().find(|&&(id, _)| id == CASH_INVENTORY).map(|&(_, at)| at)?;
    let tag = word(inventory + 0x0C)?;
    let items = ptr(inventory + 0x10)?;
    let (name, category) = (joaat("currency_cash"), joaat("currency"));
    map_slots(ptr(items + 0x68)?, word(items + 0x60)?, 24, 16).into_iter().find_map(|(_, item)| {
        let def = ptr(item + 0x38)?;
        if word(def + 0x08)? != name || word(def + 0x10)? != category {
            return None;
        }
        let mut at = item;
        for _ in 0..8 {
            let parent = ptr(at + 0x30)?;
            if word(parent + 0x40) == Some(tag) {
                return Some(item + 0x18);
            }
            at = parent;
        }
        None
    })
}

/// Fills the cash the player carries up to the title's cap (20 000 $). Only that amount is written: writing
/// other copies too had broken purchases in fro-trainer's runs, the amount alone kept them working.
unsafe fn cash(game: &Game) -> Result<String, String> {
    use crate::player::mem;
    if !known_build(game) {
        return Err("Not this build: the inventory's places are known on 1.0.2.1 only.".into());
    }
    let at = cash_amount_at(game.base).ok_or("the player's cash was not found in the inventory")?;
    let before = mem::read_vec(at, 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or("unreadable")?;
    if before >= CASH_CAP {
        return Ok(format!("cash already {before} $ (the game's cap is {CASH_CAP})"));
    }
    if !mem::write(at, &CASH_CAP.to_le_bytes()) {
        return Err("the cash could not be written".into());
    }
    Ok(format!("cash {before} -> {CASH_CAP} $"))
}

/// 1.0.2.1: where the title keeps its local player's ped; the places below are this build's only, so a build whose
/// player place is elsewhere (or an image too small to hold it) is not this one.
const BUILD_PLAYER_PED: usize = 0x0AB5_6E38;

fn known_build(game: &Game) -> bool {
    game.sites.get(crate::game_actions::Site::PlayerPed) == Some(BUILD_PLAYER_PED) && game.size >= BUILD_PLAYER_PED + 8
}

/// The current vehicle's table entry, through the title's resolver (1.0.2.1 only: the caller checks the build).
unsafe fn vehicle_entry(game: &Game) -> Result<usize, String> {
    // SAFETY: forwarded from this function's contract.
    let car = unsafe { game.vehicle_ref() }?;
    // SAFETY: the title's own resolver, called as its vehicle commands call it: a pointer to the two slots.
    let resolve: unsafe extern "win64" fn(*const [u64; 2]) -> usize =
        unsafe { std::mem::transmute(game.base + FN_ENTITY_FROM_REF) };
    let vehicle = unsafe { resolve(&car) };
    if vehicle < 0x1_0000 {
        return Err("the vehicle's entity was not found".into());
    }
    Ok(vehicle)
}

/// Where the entry points at the block holding the vehicle's item list (seen at the garage on 1.0.2.1).
const PARTS_BLOCK_AT: usize = 0x38;
/// How much of that block is searched for the list (it sat at +0x3D0 on a Ganado).
const PARTS_BLOCK_LEN: usize = 0x800;

/// The vehicle's item list in its block: a head (capacity, count, first item's id, 0), then `count` items of
/// (hash, quantity, id). The garage added two items to it (hood, spoiler) and took them off when undone.
fn find_parts(block: &[u8]) -> Option<Vec<(u32, u32, u32)>> {
    let word = |o: usize| block.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    (0..=block.len().saturating_sub(0x1C)).step_by(4).find_map(|o| {
        let (cap, count, first, zero) = (word(o)?, word(o + 4)?, word(o + 8)?, word(o + 12)?);
        let fits = (1..=0x100).contains(&cap) && (1..=cap).contains(&count) && zero == 0 && first != 0;
        if !fits || word(o + 0x18)? != first || o + 0x10 + count as usize * 12 > block.len() {
            return None;
        }
        Some(
            (0..count as usize)
                .map(|i| {
                    let at = o + 0x10 + i * 12;
                    (word(at).unwrap_or(0), word(at + 4).unwrap_or(0), word(at + 8).unwrap_or(0))
                })
                .collect(),
        )
    })
}

/// The current vehicle's item list (only read): one entry per item, hash and quantity, also in the log.
unsafe fn parts(game: &Game) -> Result<String, String> {
    use crate::player::mem;
    if !known_build(game) {
        return Err("Not this build: the vehicle's memory places are known on 1.0.2.1 only.".into());
    }
    // SAFETY: forwarded from this function's contract.
    let vehicle = unsafe { vehicle_entry(game) }?;
    let block = mem::read_vec(vehicle + PARTS_BLOCK_AT, 8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap_or_default()) as usize)
        .filter(|&at| at >= 0x1_0000 && at % 8 == 0)
        .and_then(|at| mem::read_vec(at, PARTS_BLOCK_LEN))
        .ok_or("the vehicle's item block could not be read")?;
    let items = find_parts(&block).ok_or("no item list found in the vehicle's block")?;
    let list: Vec<String> = items.iter().map(|&(hash, qty, _)| format!("{hash:08x} x{qty}")).collect();
    Ok(format!("vehicle parts ({}): {}", items.len(), list.join(", ")))
}


unsafe fn fix_tyres(game: &Game) -> Result<String, String> {
    for tyre in TYRES {
        // SAFETY: SET_VEHICLE_TYRE_FIXED takes the vehicle and a tyre's number.
        unsafe { game.on_vehicle(SET_VEHICLE_TYRE_FIXED, &[tyre]) }?;
    }
    Ok("the vehicle's tyres fixed".into())
}

unsafe fn tyres(game: &Game, on: bool) -> Result<(), String> {
    // SAFETY: SET_VEHICLE_TYRES_CAN_BURST takes the vehicle and a BOOL: they cannot burst while this is on.
    unsafe { game.on_vehicle(SET_VEHICLE_TYRES_CAN_BURST, &[u64::from(!on)]) }
}

unsafe fn lights(game: &Game, on: bool) -> Result<(), String> {
    // SAFETY: SET_VEHICLE_HAS_UNBREAKABLE_LIGHTS takes the vehicle and a BOOL.
    unsafe { game.on_vehicle(SET_VEHICLE_HAS_UNBREAKABLE_LIGHTS, &[u64::from(on)]) }
}

unsafe fn flip(game: &Game) -> Result<String, String> {
    // SAFETY: SET_VEHICLE_ON_GROUND_PROPERLY takes the vehicle, a BOOL, an int and a BOOL.
    unsafe { game.on_vehicle(SET_VEHICLE_ON_GROUND_PROPERLY, &[0, 0, 0]) }.map(|()| "the vehicle set upright".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_item_is_once_and_counted() {
        let ids: Vec<&str> = toggles().map(|(_, t)| t.id).chain(ACTIONS.iter().map(|a| a.id)).collect();
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), ids.len(), "an item is in the tables twice");
        assert_eq!(toggles().count(), COUNT);
        let pages = leonida_menu::tree::pages();
        let kind = |id: &str| pages.iter().flat_map(|p| &p.items).find(|item| item.id == id).map(|item| item.kind.clone());
        for (_, t) in toggles() {
            assert!(matches!(kind(t.id), Some(leonida_menu::model::Kind::Toggle)), "{} is not a toggle of the menu", t.id);
        }
        for a in &ACTIONS {
            assert!(matches!(kind(a.id), Some(leonida_menu::model::Kind::Action)), "{} is not an action of the menu", a.id);
        }
    }

    #[test]
    fn floats_go_in_the_low_half() {
        assert_eq!(float(1.0), 0x3F80_0000);
        assert_eq!(float(0.0), 0);
    }

    #[test]
    fn turning_off_one_clip_toggle_keeps_the_other() {
        set("weapons.no_reload", true);
        set("weapons.infinite_ammo", true);
        set("weapons.no_reload", false);
        assert_eq!(infinite_clip(), 1);
        set("weapons.infinite_ammo", false);
        assert_eq!(infinite_clip(), 0);
    }

    #[test]
    fn set_marks_a_change_and_keeps_up_by_its_rule() {
        let (i, t) = toggle("player.fast_run").unwrap();
        assert!(set("player.fast_run", true).is_some());
        assert!(CHANGED[i].load(Ordering::Relaxed));
        assert_eq!(value("player.fast_run"), Some(true));
        assert!(due(i, t, 5), "given at every update");
        set("player.fast_run", false);
        assert!(!due(i, t, 5));
        assert!(set("player.god", true).is_none(), "god mode is the parent module's");
    }

    #[test]
    fn parts_list_found_as_seen_on_a_ganado() {
        // The block's words from +0x3C0 after the garage put a hood and a spoiler on (1.0.2.1).
        let words: [u32; 30] = [
            0x64, 0x52, 0xf60e_2820, 0xd, 0x30, 7, 0x13a, 0, 0x803a_b1b9, 2, 0x13a, 0x8d69_87ae, 1, 0x13c,
            0x2a43_7c81, 1, 0x13d, 0x2600_e347, 1, 0x13e, 0xee00_b52c, 1, 0x13f, 0x3cf7_b609, 1, 0x140,
            0xc656_0bef, 0, 0, 0,
        ];
        let block: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let items = find_parts(&block).expect("the list");
        assert_eq!(items.len(), 7);
        assert_eq!(items[0], (0x803a_b1b9, 2, 0x13a));
        assert_eq!(items[4], (0xee00_b52c, 1, 0x13f));
        assert_eq!(items[6], (0xc656_0bef, 0, 0));
        assert!(find_parts(&[0u8; 64]).is_none());
        // A one-item list that ends exactly at the end of the block is found too.
        let one: Vec<u8> = [4u32, 1, 0x13a, 0, 0x803a_b1b9, 2, 0x13a].iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(find_parts(&one), Some(vec![(0x803a_b1b9, 2, 0x13a)]));
    }

    #[test]
    fn item_names_hash_as_the_title_does() {
        assert_eq!(joaat("currency_cash"), 0x7C40_7083);
        assert_eq!(joaat("CURRENCY_CASH"), joaat("currency_cash"));
        assert_eq!(joaat("ganado"), 0xCB84_DF29, "the vehicle's name hash seen next to its item list");
    }
}
