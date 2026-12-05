-- The gate's driver mod (docs/lua-modding.md, "The gate's driver mod"). Ships disabled: a run enables a copy of it.
-- It needs LEONIDA_GAME_ACTIONS=1 for the player's position. An optional gate.txt beside this file sets
-- `mode = idle` or `mode = roam` and any number of driver.lua's defaults (`give_up = 600`, ...), one a line.
-- `start = x,y,z` (and `start_hold = <seconds>`) teleports there once, when control is shown. Coordinates stay in
-- that local file: they are never logged, and never go in the repository.

local driver = require("driver")

local config = driver.parse_config(leonida.read_file("gate.txt"), leonida.log)

local d = driver.new({
  time = leonida.time,
  frame = leonida.frame,
  position = leonida.player_position,
  hold = leonida.hold_keys,
  release = leonida.release_keys,
  shot = leonida.screenshot,
  teleport = leonida.teleport,
  log = leonida.log,
}, config)
leonida.log("GATE", "loaded", "mode=" .. d.cfg.mode)
leonida.on("frame", function() d:step() end)
