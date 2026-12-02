const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const page = readFileSync(join(__dirname, "..", "launcher", "index.html"), "utf8");
const options = page.slice(page.indexOf("function wideRatio("), page.indexOf("function localCommand("));

function launcherPicture(width, height, scale, monitor = null, precompileAll = true) {
    const result = vm.runInNewContext(
        options + "\n({ wide: ultrawideSelected(settings), args: switchArgs(settings) })",
        {
            S: { platform: "windows", picture: { monitor_ultrawide: monitor } },
            settings: { series_x: true, aspect_ratio: "auto", hud_position: "center",
                dlss: true, precompile: true, precompile_all: precompileAll, adapter: "" },
            window: { screen: { width, height }, devicePixelRatio: scale },
        },
    );
    return { wide: result.wide, args: Array.from(result.args) };
}

test("Match monitor retains the HUD switch on a 32:9 screen rounded at 175% DPI", () => {
    assert.deepEqual(launcherPicture(2926, 823, 1.75), {
        wide: true, args: ["-SeriesX", "-AspectRatio", "auto", "-HudPosition", "center"],
    });
});

test("Match monitor allows rounding at the minimum ultrawide panel size", () => {
    assert.equal(launcherPicture(788, 332, 3.25).wide, true);
});

test("Match monitor keeps the HUD choice on other 21:9 panel sizes", () => {
    for (const [width, height] of [[2560, 1080], [3840, 1600], [5120, 2160]]) {
        assert.deepEqual(launcherPicture(width, height, 1), {
            wide: true, args: ["-SeriesX", "-AspectRatio", "auto", "-HudPosition", "center"],
        }, `${width}×${height}`);
    }
});

test("Match monitor leaves the HUD switch off for standard or inexact screens", () => {
    assert.deepEqual(launcherPicture(2194, 1234, 1.75), {
        wide: false, args: ["-SeriesX", "-AspectRatio", "auto"],
    });
    assert.equal(launcherPicture(5121, 1440, 1).wide, false);
});

test("The server monitor hint takes precedence over CSS dimensions", () => {
    assert.equal(launcherPicture(2926, 823, 1.75, false).wide, false);
});

test("Used-only precompile and an ultrawide HUD choice are passed together", () => {
    assert.deepEqual(launcherPicture(5120, 1440, 1, null, false), {
        wide: true, args: ["-PrecompileUsed", "-SeriesX", "-AspectRatio", "auto", "-HudPosition", "center"],
    });
});
