#!/usr/bin/env python3
"""Builds the button prompt movies the D3D12 runtime serves, where it looks for them, on the player's PC.

The runtime (leonida-hle, `modules/glyphs.rs`; docs/prompt_glyphs.md) answers the title's read of its Xbox glyph
movie with ``pc_prompt_glyphs.gfx`` while the keyboard and mouse are in use and ``ps_prompt_glyphs.gfx`` for a
PlayStation pad, looked for beside leonida.exe and in the six folders above it (or named by ``LEONIDA_PC_GLYPHS``
and ``LEONIDA_PS_GLYPHS``). This writes both into ``d3d12/target`` of this repository, which is above
``target/diag/leonida.exe`` and ``target/release/leonida.exe`` and ignored by git:

* the keyboard movie from the built-in key caps of tools/pc_prompt_glyphs.py, or from your own pictures
  (``--pc-glyphs <folder>``);
* the PlayStation movie of tools/ps_prompt_glyphs.py;
* the live movie of tools/live_prompt_glyphs.py (``ps_live_prompt_glyphs.gfx``, ``LEONIDA_PS_LIVE_GLYPHS``): the
  PlayStation and the keyboard set in one, which follows a device switch during play;

each over the title's own movie read from ``<game>/data.rpf`` (read-only), and for the first two the standalone
movie padded to the same 28,148 bytes when that cannot be read (the live movie needs the title's, and is left out
without it). All hold tags of the game's movie: they stay on your PC.

A movie of yours is never touched: a set is skipped when its variable is set, or when a movie file that this step
did not write is anywhere the runtime looks (this step's own copy is then removed, so it cannot come first). What
this step wrote is told by a stamp beside it (``<movie>.stamp``, holding the movie's SHA-256); a movie it wrote is
written again only when what it was built from changes. Quiet unless it builds something or fails. Standard
library only.

    python -I tools/prompt_glyph_movies.py --game <package folder> [--pc-glyphs <folder>] [--dest <folder>] [--verbose]
"""

import argparse
import hashlib
import json
import os
import sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)
import live_prompt_glyphs as live  # noqa: E402
import pc_prompt_glyphs as pc  # noqa: E402
import ps_prompt_glyphs as ps  # noqa: E402

MOVIE_SIZE = 28148
MADE_BY = "tools/prompt_glyph_movies.py"
# (file, variable) of each set, as glyphs.rs names them.
SETS = {"keyboard": ("pc_prompt_glyphs.gfx", "LEONIDA_PC_GLYPHS"),
        "PlayStation": ("ps_prompt_glyphs.gfx", "LEONIDA_PS_GLYPHS"),
        "live": ("ps_live_prompt_glyphs.gfx", "LEONIDA_PS_LIVE_GLYPHS")}
# What the runtime shows when a set is not built.
FALLBACK = {"keyboard": "the title shows its Xbox glyphs for it",
            "PlayStation": "the title shows its Xbox glyphs for it",
            "live": "the prompts keep the device in use at start"}
TOOL_FILES = ("pc_prompt_glyphs.py", "ps_prompt_glyphs.py", "live_prompt_glyphs.py", "abc_file.py",
              "prompt_glyph_movies.py")


def default_dest(repo=REPO):
    return os.path.join(repo, "d3d12", "target")


def search_dirs(repo=REPO):
    """The folders the runtime looks in for a movie, for either build of leonida.exe (glyphs.rs `candidates`:
    beside the exe and six folders above it, then the working folder, which the launchers set to d3d12/)."""
    found = []
    for build in ("diag", "release"):
        at = os.path.join(repo, "d3d12", "target", build)
        for _ in range(7):
            if at not in found:
                found.append(at)
            parent = os.path.dirname(at)
            if parent == at:
                break
            at = parent
    work = os.path.join(repo, "d3d12")
    if work not in found:
        found.append(work)
    return found


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def stamp_of(path):
    """The stamp this step left beside a movie it wrote, or None (no stamp, or the movie changed since)."""
    try:
        with open(path + ".stamp", encoding="utf-8") as f:
            stamp = json.load(f)
        if stamp.get("made_by") == MADE_BY and stamp.get("sha256") == sha256_file(path):
            return stamp
    except (OSError, ValueError, AttributeError):
        pass
    return None


def file_digest(h, path):
    """Adds what identifies a file (its name, size and time) to `h`; a missing one counts as missing."""
    try:
        st = os.stat(path)
        h.update(("%s|%d|%d\n" % (os.path.abspath(path), st.st_size, st.st_mtime_ns)).encode("utf-8"))
    except OSError:
        h.update(("%s|missing\n" % os.path.abspath(path)).encode("utf-8"))


def inputs_digest(which, archive, pictures):
    """What a movie is built from: the tools' sources, the archive, and the player's pictures if any."""
    h = hashlib.sha256(which.encode("utf-8") + b"\n")
    for name in TOOL_FILES:
        with open(os.path.join(TOOLS, name), "rb") as f:
            h.update(hashlib.sha256(f.read()).digest())
    if archive:
        file_digest(h, archive)
    else:
        h.update(b"no archive\n")
    if which in ("keyboard", "live") and pictures:
        h.update(b"pictures\n")
        for name in sorted(os.listdir(pictures)):
            if pc.NAME.search(name):
                file_digest(h, os.path.join(pictures, name))
    return h.hexdigest()


_TRACED = {}


def traced(pictures):
    """The keyboard set traced (once for the keyboard and the live movie)."""
    if pictures not in _TRACED:
        _TRACED[pictures] = pc.trace(pc.read_folder(pictures) if pictures else pc.builtin())
    return _TRACED[pictures]


def build_keyboard(archive, pictures):
    """(movie, how it was built) of the keyboard-and-mouse set."""
    glyphs = traced(pictures)
    try:
        return pc.build_over(ps.read_archive_movie(archive), glyphs), "over the title's movie"
    except (OSError, ValueError, TypeError):
        return pc.build(glyphs, MOVIE_SIZE), "standalone"


def build_playstation(archive, pictures=None):
    try:
        return ps.build_over(ps.read_archive_movie(archive)), "over the title's movie"
    except (OSError, ValueError, TypeError):
        return ps.pad_movie(ps.build(), MOVIE_SIZE), "standalone"


def build_live(archive, pictures):
    """The PlayStation and keyboard sets in one, with the code that shows the one in use; only over the title's."""
    return live.build_over(ps.read_archive_movie(archive), traced(pictures)), "over the title's movie"


BUILDERS = {"keyboard": build_keyboard, "PlayStation": build_playstation, "live": build_live}


def write_movie(path, data, stamp):
    """The movie and its stamp, each written whole before it takes the place of the old one."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)
    with open(path + ".stamp.tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(stamp, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(path + ".stamp.tmp", path + ".stamp")


def remove_ours(path):
    for p in (path, path + ".stamp"):
        try:
            os.remove(p)
        except OSError:
            pass


def build_one(which, game, dest, pictures, dirs, env):
    """Builds one set if it is this step's to build: returns what happened, in a few words."""
    file, variable = SETS[which]
    if env.get(variable):
        return "left alone: %s is set" % variable
    target = os.path.join(dest, file)
    ours = stamp_of(target) if os.path.isfile(target) else None
    # A movie without this step's stamp, wherever the runtime looks (the target itself included), is the player's.
    looked = [os.path.join(d, file) for d in dirs]
    theirs = [p for p in dict.fromkeys(looked + [target]) if os.path.isfile(p) and stamp_of(p) is None]
    if theirs:
        if ours is not None:
            remove_ours(target)
        return "left alone: your own movie is %s" % theirs[0]
    archive = os.path.join(game, "data.rpf") if game else None
    if archive and not os.path.isfile(archive):
        archive = None
    if which == "live" and not archive:
        if ours is not None:
            remove_ours(target)
        return "left out: it needs the title's movie (data.rpf)"
    digest = inputs_digest(which, archive, pictures)
    if ours is not None and ours.get("inputs") == digest:
        return "up to date"
    data, how = BUILDERS[which](archive, pictures)
    if len(data) != MOVIE_SIZE:
        raise ValueError("the %s movie came out %d bytes, not %d" % (which, len(data), MOVIE_SIZE))
    write_movie(target, data, {"made_by": MADE_BY, "sha256": hashlib.sha256(data).hexdigest(), "inputs": digest,
                               "built": how, "pictures": "yours" if which in ("keyboard", "live") and pictures else "built-in"})
    return "built (%s)" % how


def build_movies(game, dest=None, pc_pictures=None, dirs=None, env=None, log=print):
    """Builds the keyboard, PlayStation and live movies the runtime does not yet have from elsewhere: {set: what
    happened}. Logs only what it built and what failed; a failure of one set does not stop the other."""
    dest = os.path.abspath(dest or default_dest())
    dirs = search_dirs() if dirs is None else dirs
    env = os.environ if env is None else env
    if pc_pictures and not os.path.isdir(pc_pictures):
        raise ValueError("%s is not a folder of pictures" % pc_pictures)
    done = {}
    for which in SETS:
        try:
            done[which] = build_one(which, game, dest, pc_pictures, dirs, env)
        except Exception as error:  # noqa: BLE001 (any failure is reported, the other set still built)
            done[which] = "failed: %s" % error
    built = [w for w, what in done.items() if what.startswith("built")]
    if built:
        log("prompt glyphs: %s in %s" % ("; ".join("%s movie %s" % (w, done[w]) for w in built), dest))
    for which, what in done.items():
        if what.startswith("failed"):
            log("prompt glyphs: the %s movie was not built (%s); %s"
                % (which, what[len("failed: "):], FALLBACK[which]))
    return done


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--game", help="your package folder (the one with data.rpf); without it, standalone movies")
    ap.add_argument("--pc-glyphs", help="a folder of your own pictures for the keyboard set (see "
                                        "tools/pc_prompt_glyphs.py) instead of the built-in key caps")
    ap.add_argument("--dest", help="where to write them (default: d3d12/target of this repository)")
    ap.add_argument("--verbose", action="store_true", help="also say what was left as it was, and why")
    args = ap.parse_args(argv)
    try:
        done = build_movies(args.game, args.dest, args.pc_glyphs)
    except ValueError as error:
        print("prompt glyphs: %s" % error, file=sys.stderr)
        return 2
    if args.verbose:
        for which, what in done.items():
            print("%s: %s" % (which, what))
    return 1 if any(what.startswith("failed") for what in done.values()) else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    sys.exit(main(sys.argv[1:]))
