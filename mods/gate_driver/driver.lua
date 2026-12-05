-- The gate's driver (docs/lua-modding.md): from the title's menus into the world with no person, then still or
-- walking a looped course. It only uses what it is given (`api`), so a test can run it with a stub.
--
-- States: boot (frames must be coming) -> menus (Enter now and then, only once frames have moved on since the last
-- press, until the player's position is known) -> probe (W held: the player must move) -> idle or roam.
-- It writes, through api.log, "GATE PRESS", "GATE PROBE", "GATE CONTROL", "GATE MARK" every mark_every seconds,
-- "GATE SHOT", "GATE FAIL <why>" and, with a `start`, "GATE TELEPORT ok" or "GATE TELEPORT failed <why>":
-- distances only, never a position.
--
-- With `start = { x, y, z }` in the config, the driver calls api.teleport(x, y, z, start_hold) once, as soon as the
-- probe has shown control, and goes on in idle or roam from there. A teleport that fails is not the end of the run:
-- it goes on where it stands. Without `start`, api.teleport is never called.

local M = {}

M.defaults = {
  mode = "idle",       -- "idle": stand still once in control (for measuring); "roam": walk the loop below
  boot_frames = 600,   -- frames presented before the first press
  boot_seconds = 20,
  press_every = 25,    -- seconds between presses of Enter in the menus
  press_seconds = 0.2,
  give_up = 900,       -- seconds with no control: GATE FAIL
  probe_seconds = 3,   -- W held to show control
  probe_metres = 1.0,  -- the least it must move
  -- The most: more is not a walk but the title placing the player (a load, a cutscene), which shows no control.
  probe_max_metres = 30,
  start_hold = 3,      -- seconds the teleport to `start` holds the player there (the API's own default)
  mark_every = 10,
  shots = { 10, 120 }, -- seconds after control (screenshots exist in diagnostics builds)
  -- The roam loop: seconds, keys held. J and L turn the camera (the stand-in pad's right stick), W walks.
  roam = { { 4, { "W" } }, { 0.4, { "W", "L" } }, { 4, { "W" } }, { 0.4, { "W", "J" } } },
}

-- The settings of a gate.txt (its text, or nil when there is none), one `key = value` a line: `mode`, `start = x,y,z`
-- and any of `defaults` that is a number. What it does not know is left out, as is a `start` that is not three
-- numbers (said through `log`, without its value).
function M.parse_config(text, log)
  local config = {}
  for line in (text or ""):gmatch("[^\r\n]+") do
    local key, value = line:match("^%s*([%w_]+)%s*=%s*(.-)%s*$")
    if key == "mode" and (value == "idle" or value == "roam") then
      config.mode = value
    elseif key == "start" then
      local x, y, z = value:match("^([^,%s]+)%s*,%s*([^,%s]+)%s*,%s*([^,%s]+)$")
      x, y, z = tonumber(x), tonumber(y), tonumber(z)
      if x and y and z then
        config.start = { x, y, z }
      elseif log then
        log("GATE", "start ignored: expected x,y,z")
      end
    elseif key and type(M.defaults[key]) == "number" and tonumber(value) then
      config[key] = tonumber(value)
    end
  end
  return config
end

function M.new(api, config)
  local cfg = {}
  for k, v in pairs(M.defaults) do cfg[k] = v end
  for k, v in pairs(config or {}) do cfg[k] = v end
  return setmetatable({ api = api, cfg = cfg, state = "boot", presses = 0, roam_step = 1, shots_done = 0 },
    { __index = M })
end

local function distance(a, b)
  return math.sqrt((a[1] - b[1]) ^ 2 + (a[2] - b[2]) ^ 2 + (a[3] - b[3]) ^ 2)
end

function M:position()
  local x, y, z = self.api.position()
  if type(x) == "number" then return { x, y, z } end
  return nil
end

function M:say(...)
  self.api.log("GATE", ...)
end

-- A reason from the title, for the log: no digit is kept, so no coordinate can come through it, and a runtime's
-- long message is cut.
local function plain(why)
  why = tostring(why):gsub("%-?%d[%d%.]*", "#"):gsub("%s+", " ")
  if #why > 120 then why = why:sub(1, 120) end
  return why
end

-- The one teleport to `cfg.start`, once control is shown. Returns the seconds the player is held there.
function M:teleport_to_start()
  local start = self.cfg.start
  if self.teleported or type(start) ~= "table" then return 0 end
  self.teleported = true
  -- As the API clamps it (0 to 30 s), so that the wait below is the hold the call really has.
  local hold = math.max(0, math.min(30, tonumber(self.cfg.start_hold) or M.defaults.start_hold))
  local called, moved, why
  if type(self.api.teleport) == "function" then
    called, moved, why = pcall(self.api.teleport, start[1], start[2], start[3], hold)
  else
    called, moved, why = false, nil, "no teleport in the api"
  end
  if called and moved then
    self:say("TELEPORT", "ok")
    -- The marks measure from where the run goes on. The teleport goes through the title's thread, so the place read
    -- at once may be the old one: it is read once the hold is over (and a little more).
    self.home = nil
    self.rehome_at = self.api.time() + hold + 0.5
    return hold
  end
  self:say("TELEPORT", "failed", plain(called and why or moved))
  return 0
end

function M:fail(why, now)
  self.api.release()
  self:say("FAIL", why, string.format("t=%.1f", now))
  self.state = "done"
end

function M:press(now, frame)
  self.api.hold({ "Enter" })
  self.release_at = now + self.cfg.press_seconds
  self.last_press, self.press_frame = now, frame
  self.presses = self.presses + 1
  self:say("PRESS", self.presses, string.format("t=%.1f", now), "frame=" .. frame)
end

function M:step()
  local now, frame = self.api.time(), self.api.frame()
  if self.state == "done" then return end
  if self.release_at and now >= self.release_at then
    self.api.release()
    self.release_at = nil
  end
  local in_control = self.state == "idle" or self.state == "roam"
  if not in_control and now >= self.cfg.give_up then
    return self:fail(self:position() and "no control" or "no position", now)
  end
  if self.state == "boot" then
    if frame >= self.cfg.boot_frames and now >= self.cfg.boot_seconds then self.state = "menus" end
  elseif self.state == "menus" then
    local may_press = not self.release_at and (self.press_frame == nil or frame >= self.press_frame + 3)
        and (self.last_press == nil or now - self.last_press >= self.cfg.press_every)
    if self:position() and not self.want_press then
      -- Once Enter is up: a probe holding W would cut its press short.
      if not self.release_at then self.state = "probe" end
    elseif may_press then
      self:press(now, frame)
      self.want_press = false
    end
  elseif self.state == "probe" then
    if not self.probe then
      local at = self:position()
      if not at then
        self.state = "menus"
        return
      end
      self.release_at = nil
      self.api.hold({ "W" })
      self.probe = { from = at, ends = now + self.cfg.probe_seconds }
      return
    end
    if now < self.probe.ends then return end
    self.api.release()
    local at = self:position()
    local moved = at and distance(at, self.probe.from) or 0
    self.probe = nil
    if moved >= self.cfg.probe_metres and moved <= self.cfg.probe_max_metres then
      self.control_at, self.last_mark, self.home = now, now, at
      self.state = self.cfg.mode == "roam" and "roam" or "idle"
      self:say("CONTROL", string.format("t=%.1f", now), "frame=" .. frame, string.format("moved=%.2f", moved),
        "mode=" .. self.state)
      local held = self:teleport_to_start()
      -- Keys held while the teleport holds the player would be fighting it: the first leg waits.
      if held > 0 then self.roam_until = now + held end
    elseif moved > self.cfg.probe_max_metres then
      -- The title placed the player itself (a load, a cutscene): no screen to press through, show control again.
      self:say("PROBE", string.format("t=%.1f", now), string.format("moved=%.1f", moved), "placed")
    else
      -- A screen may still want a press: one, at the menus' pace (press_every, frames moving on), then show
      -- control again.
      self:say("PROBE", string.format("t=%.1f", now), string.format("moved=%.1f", moved), "still")
      self.state, self.want_press = "menus", true
    end
  else
    if self.rehome_at and now >= self.rehome_at then
      self.home, self.rehome_at = self:position(), nil
    end
    if self.state == "roam" and (self.roam_until == nil or now >= self.roam_until) then
      local leg = self.cfg.roam[self.roam_step]
      self.api.hold(leg[2])
      self.roam_until = now + leg[1]
      self.roam_step = self.roam_step % #self.cfg.roam + 1
    end
    local since = now - self.control_at
    if self.shots_done < #self.cfg.shots and since >= self.cfg.shots[self.shots_done + 1] then
      self.shots_done = self.shots_done + 1
      local taken, why = self.api.shot()
      self:say("SHOT", self.shots_done, taken and "taken" or ("not taken: " .. tostring(why)))
    end
    if now - self.last_mark >= self.cfg.mark_every then
      self.last_mark = now
      local at = self:position()
      self:say("MARK", string.format("t=%.1f", now), "frame=" .. frame, self.state,
        string.format("from_control_m=%.1f", at and self.home and distance(at, self.home) or -1))
    end
  end
end

return M
