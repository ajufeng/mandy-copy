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
/// SET_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME, SET_RANDOM_VEHICLE_..., SET_PARKED_VEHICLE_... (float): corroborated.
const VEHICLE_DENSITY: [u64; 3] = [0x03D8_4ECC_9F9C_8B14, 0x6F1E_15F3_E06E_2BBB, 0xC729_E2B5_0120_5689];
/// SET_PED_DENSITY_MULTIPLIER_THIS_FRAME (float): inferred-medium; SET_SCENARIO_PED_DENSITY_MULTIPLIER_THIS_FRAME
/// (float): corroborated.
const PED_DENSITY: [u64; 2] = [0x20E1_0293_D13A_DD21, 0x5E3F_C767_85AA_9EBC];
/// SET_CREATE_RANDOM_COPS (BOOL): corroborated.
const SET_CREATE_RANDOM_COPS: u64 = 0xFDB2_AC92_EFD1_974D;
/// SET_GRAVITY_LEVEL (int): inferred-medium. In the studio's earlier games 0 is the usual gravity and 1 a low one.
const SET_GRAVITY_LEVEL: u64 = 0x469B_4D71_49A5_CD26;

/// The faster run's move rate, the vehicle's power with Speed boost, and the stamina given back.
const FAST_RUN_RATE: f32 = 1.45;
const BOOST_POWER: f32 = 1.8;
const STAMINA: f32 = 100.0;

/// How a toggle is kept up while on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keep {
    /// Given at every update: the native holds for one only.
    EveryUpdate,
    /// Given again every so many updates.
    Every(u64),
    /// Given once when changed.
    OnChange,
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
    Toggle { id: "weapons.no_reload", natives: &[PLAYER_PED_ID, SET_PED_INFINITE_AMMO_CLIP], keep: Keep::Every(60), set: no_reload },
    Toggle {
        id: "weapons.infinite_ammo",
        natives: &[PLAYER_PED_ID, REFILL_AMMO_IN_CURRENT_PED_WEAPON],
        keep: Keep::Every(15),
        set: infinite_ammo,
    },
    Toggle { id: "world.no_traffic", natives: &VEHICLE_DENSITY, keep: Keep::EveryUpdate, set: no_traffic },
    Toggle { id: "world.no_peds", natives: &PED_DENSITY, keep: Keep::EveryUpdate, set: no_peds },
    Toggle { id: "world.no_police", natives: &[SET_CREATE_RANDOM_COPS], keep: Keep::OnChange, set: no_police },
];

static ACTIONS: [Action; 3] = [
    Action { id: "vehicle.repair", natives: &[PLAYER_PED_ID, GET_VEHICLE_PED_IS_USING, SET_VEHICLE_FIXED], run: repair },
    Action { id: "vehicle.clean", natives: &[PLAYER_PED_ID, GET_VEHICLE_PED_IS_USING, SET_VEHICLE_DIRT_LEVEL], run: clean },
    Action {
        id: "vehicle.flip",
        natives: &[PLAYER_PED_ID, GET_VEHICLE_PED_IS_USING, SET_VEHICLE_ON_GROUND_PROPERLY],
        run: flip,
    },
];

/// Moon gravity is a toggle too, but its native is given once on each change (`OnChange`) and its "off" is the
/// usual level: kept apart so that the table above stays the kept-up ones.
static GRAVITY: Toggle =
    Toggle { id: "world.moon_gravity", natives: &[SET_GRAVITY_LEVEL], keep: Keep::OnChange, set: moon_gravity };

const COUNT: usize = 12;

/// Per toggle (the table's order, then [`GRAVITY`]): on, changed since given, the update it was last given at,
/// and whether keeping it up failed (logged once until it works again).
static ON: [AtomicBool; COUNT] = [const { AtomicBool::new(false) }; COUNT];
static CHANGED: [AtomicBool; COUNT] = [const { AtomicBool::new(false) }; COUNT];
static AT: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];
static FAILING: [AtomicBool; COUNT] = [const { AtomicBool::new(false) }; COUNT];

fn toggles() -> impl Iterator<Item = (usize, &'static Toggle)> {
    TOGGLES.iter().chain(std::iter::once(&GRAVITY)).enumerate()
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
    CHANGED[i].store(true, Ordering::Relaxed);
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
            Keep::OnChange => false,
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
        let changed = CHANGED[i].swap(false, Ordering::Relaxed);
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

unsafe fn no_reload(game: &Game, on: bool) -> Result<(), String> {
    // SAFETY: SET_PED_INFINITE_AMMO_CLIP takes the ped and a BOOL.
    unsafe { game.on_player(SET_PED_INFINITE_AMMO_CLIP, &[u64::from(on)]) }
}

unsafe fn infinite_ammo(game: &Game, on: bool) -> Result<(), String> {
    if !on {
        return Ok(());
    }
    // SAFETY: _REFILL_AMMO_IN_CURRENT_PED_WEAPON takes the ped.
    unsafe { game.on_player(REFILL_AMMO_IN_CURRENT_PED_WEAPON, &[]) }
}

unsafe fn no_traffic(game: &Game, on: bool) -> Result<(), String> {
    if !on {
        return Ok(());
    }
    for hash in VEHICLE_DENSITY {
        // SAFETY: each takes one float, for this update.
        unsafe { game.native(hash, &[float(0.0)]) }?;
    }
    Ok(())
}

unsafe fn no_peds(game: &Game, on: bool) -> Result<(), String> {
    if !on {
        return Ok(());
    }
    for hash in PED_DENSITY {
        // SAFETY: each takes one float, for this update.
        unsafe { game.native(hash, &[float(0.0)]) }?;
    }
    Ok(())
}

unsafe fn no_police(game: &Game, on: bool) -> Result<(), String> {
    // SAFETY: SET_CREATE_RANDOM_COPS takes a BOOL.
    unsafe { game.native(SET_CREATE_RANDOM_COPS, &[u64::from(!on)]) }.map(|_| ())
}

unsafe fn moon_gravity(game: &Game, on: bool) -> Result<(), String> {
    // SAFETY: SET_GRAVITY_LEVEL takes an int.
    unsafe { game.native(SET_GRAVITY_LEVEL, &[u64::from(on)]) }.map(|_| ())
}

unsafe fn repair(game: &Game) -> Result<String, String> {
    // SAFETY: SET_VEHICLE_FIXED takes the vehicle.
    unsafe { game.on_vehicle(SET_VEHICLE_FIXED, &[]) }.map(|()| "the vehicle repaired".into())
}

unsafe fn clean(game: &Game) -> Result<String, String> {
    // SAFETY: SET_VEHICLE_DIRT_LEVEL takes the vehicle and a float.
    unsafe { game.on_vehicle(SET_VEHICLE_DIRT_LEVEL, &[float(0.0)]) }.map(|()| "the vehicle washed".into())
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
    fn set_marks_a_change_and_keeps_up_by_its_rule() {
        let (i, t) = toggle("world.no_traffic").unwrap();
        assert!(set("world.no_traffic", true).is_some());
        assert!(CHANGED[i].load(Ordering::Relaxed));
        assert_eq!(value("world.no_traffic"), Some(true));
        assert!(due(i, t, 5), "a this-frame native is given at every update");
        set("world.no_traffic", false);
        assert!(!due(i, t, 5));
        let (g, gt) = toggle("world.moon_gravity").unwrap();
        set("world.moon_gravity", true);
        assert!(!due(g, gt, 1000), "given on change only");
        assert!(set("player.god", true).is_none(), "god mode is the parent module's");
    }
}
