"""tools/leonida_saves.py on fake save trees built here (no game data, nothing from a real save).

    python -I tests/test_leonida_saves.py -v
"""
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import leonida_saves as S  # noqa: E402


def make_container(root, name, blobs, version=1, display=None, user="0009000000000001", config="cfg"):
    """A container the way the runtime commits one: <Name>~<hash>/v<N>/{0,1,manifest}."""
    vdir = Path(root, user, config, S.container_dir_name(name), f"v{version}")
    vdir.mkdir(parents=True)
    for i, (_n, data) in enumerate(blobs):
        (vdir / str(i)).write_bytes(data)
    (vdir / "manifest").write_bytes(S.build_manifest(name, display or name, [n for n, _ in blobs]))
    return vdir.parent


def asav(kind, mode, body):
    head = bytearray(0x170)
    head[0:4] = b"ASAV"
    struct.pack_into("<7I", head, 4, 2, kind, mode, 0, 0x170, 0, 0x170 + len(body))
    struct.pack_into("<Q", head, 0x20, 1700000000)
    head[0x28:0x28 + 10] = "Hello".encode("utf-16-le")
    head[0x128:0x12C] = b"slot"
    return bytes(head) + body


class NamesTests(unittest.TestCase):
    def test_fnv_known_values(self):
        self.assertEqual(S.fnv1a64(""), 0xCBF29CE484222325)
        self.assertEqual(S.fnv1a64("a"), 0xAF63DC4C8601EC8C)
        self.assertEqual(S.fnv1a64("foobar"), 0x85944171F73967E8)

    def test_folder_names(self):
        self.assertEqual(S.container_dir_name("Slot_1"), f"Slot_1~{S.fnv1a64('Slot_1'):016x}")
        self.assertTrue(S.container_dir_name("a b/c").startswith("a%20b%2Fc~"))
        self.assertEqual(len(S.container_dir_name("x" * 300).split("~")[0]), 100)
        self.assertNotEqual(S.container_dir_name("Slot"), S.container_dir_name("slot"))

    def test_valid_names(self):
        for good in ("Player", "a/b/File.name-1", "SARC0015"):
            self.assertTrue(S.valid_container_name(good), good)
        for bad in ("", "a b", "a..b", "x.", "a-b/c", "x" * 257, "é"):
            self.assertFalse(S.valid_container_name(bad), bad)

    def test_manifest_round_trip(self):
        data = S.build_manifest("N", "Disp", ["Save Game Data", "Save Game Header"])
        self.assertEqual(S.parse_manifest(data), ["N", "Disp", "Save Game Data", "Save Game Header"])
        self.assertIsNone(S.parse_manifest(data[:-1]))
        self.assertIsNone(S.parse_manifest(b"\x01\x00\x00\x00x"))


class TreeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = self.tmp.name
        self.root = S.saves_root(self.data)
        self.backups = S.backups_dir(self.data)
        make_container(self.root, "Player", [("Save Game Data", b"one"), ("Save Game Header", b"hdr")])
        make_container(self.root, "Slot_2", [("Save Game Data", b"old")], version=1)
        make_container(self.root, "Slot_2", [("Save Game Data", b"newer!")], version=3)

    def by_name(self, name):
        return next(c for c in S.scan(self.root) if c.name == name)

    def test_scan_shows_newest_version(self):
        found = {c.name: c for c in S.scan(self.root)}
        self.assertEqual(set(found), {"Player", "Slot_2"})
        slot = found["Slot_2"]
        self.assertEqual((slot.version, slot.highest, slot.blobs[0].size), (3, 3, 6))
        self.assertEqual([b.name for b in found["Player"].blobs], ["Save Game Data", "Save Game Header"])
        self.assertEqual(S.scan(os.path.join(self.data, "nothing")), [])

    def test_unreadable_newest_falls_back(self):
        slot = self.by_name("Slot_2")
        bad = Path(slot.path, "v4")
        bad.mkdir()
        (bad / "manifest").write_bytes(b"\x09\x00\x00\x00x")
        again = self.by_name("Slot_2")
        self.assertEqual((again.version, again.highest), (3, 4))

    def test_backup_and_restore(self):
        path = S.backup(self.root, self.backups)
        with zipfile.ZipFile(path) as z:
            self.assertTrue(all(n.count("/") >= 4 for n in z.namelist()))
        player = self.by_name("Player")
        Path(player.blobs[0].path).write_bytes(b"changed")
        S.delete(self.by_name("Slot_2"), self.backups)
        before = S.restore(self.root, self.backups, path)
        self.assertTrue(before and os.path.isfile(before))  # the state before the restore was saved
        self.assertEqual(Path(self.by_name("Player").blobs[0].path).read_bytes(), b"one")
        self.assertEqual(self.by_name("Slot_2").version, 3)
        self.assertFalse(os.path.exists(os.path.join(os.path.dirname(self.root), "restore.new")))

    def test_restore_refuses_other_zips(self):
        evil = os.path.join(self.data, "evil.zip")
        with zipfile.ZipFile(evil, "w") as z:
            z.writestr("../../x/y/z/w", b"1")
        with self.assertRaises(S.SaveError):
            S.restore(self.root, self.backups, evil)
        empty = os.path.join(self.data, "empty.zip")
        zipfile.ZipFile(empty, "w").close()
        with self.assertRaises(S.SaveError):
            S.zip_containers(empty)
        junk = os.path.join(self.data, "junk.zip")
        Path(junk).write_bytes(b"not a zip")
        with self.assertRaises(S.SaveError):
            S.zip_containers(junk)

    def test_duplicate_gets_its_own_hash_and_manifest(self):
        player = self.by_name("Player")
        target = S.duplicate(self.root, player, "Copy_1")
        self.assertEqual(os.path.basename(target), S.container_dir_name("Copy_1"))
        copy = self.by_name("Copy_1")
        self.assertEqual((copy.display, copy.version), ("Copy_1", 1))
        self.assertEqual(Path(copy.blobs[0].path).read_bytes(), b"one")
        self.assertEqual(self.by_name("Player").name, "Player")
        with self.assertRaises(S.SaveError):
            S.duplicate(self.root, player, "Copy_1")
        with self.assertRaises(S.SaveError):
            S.duplicate(self.root, player, "bad name")
        self.assertEqual([p for p in os.listdir(os.path.dirname(target)) if p.endswith(".new")], [])

    def test_delete_moves_instead_of_erasing(self):
        slot = self.by_name("Slot_2")
        moved = S.delete(slot, self.backups)
        self.assertFalse(os.path.exists(slot.path))
        self.assertTrue(os.path.isfile(os.path.join(moved, "v3", "manifest")))
        self.assertEqual([c.name for c in S.scan(self.root)], ["Player"])

    def test_export_and_import_write_a_new_version_after_a_backup(self):
        slot = self.by_name("Slot_2")
        out = os.path.join(self.data, "blob.bin")
        S.export_blob(slot.blobs[0], out)
        self.assertEqual(Path(out).read_bytes(), b"newer!")
        Path(out).write_bytes(b"edited")
        number, saved = S.import_blob(self.root, self.backups, slot, slot.blobs[0], out)
        self.assertEqual(number, 4)
        self.assertTrue(os.path.isfile(saved))
        now = self.by_name("Slot_2")
        self.assertEqual((now.version, Path(now.blobs[0].path).read_bytes()), (4, b"edited"))
        self.assertEqual(Path(slot.path, "v3", "0").read_bytes(), b"newer!")  # the old copy stays
        self.assertEqual([p for p in os.listdir(slot.path) if p.endswith(".new")], [])
        empty = os.path.join(self.data, "empty.bin")
        Path(empty).write_bytes(b"")
        with self.assertRaises(S.SaveError):
            S.import_blob(self.root, self.backups, now, now.blobs[0], empty)

    def test_backup_names_do_not_collide(self):
        a, b = S.backup(self.root, self.backups), S.backup(self.root, self.backups)
        self.assertNotEqual(a, b)
        self.assertEqual(len(S.list_backups(self.backups)), 2)


XUID = S.XUID_DIR


def zip_folder(folder, zip_path, under=""):
    """A ZIP of `folder`'s files, paths relative to it, behind `under` (as a ZIP of the folder itself has)."""
    with zipfile.ZipFile(zip_path, "w") as z:
        for base, _dirs, files in os.walk(folder):
            for name in files:
                full = os.path.join(base, name)
                z.write(full, (under + os.path.relpath(full, folder)).replace(os.sep, "/"))
    return zip_path


class ImportTests(unittest.TestCase):
    """Import saves: sources of every shape, where the containers land, the configuration, replacing, refusing."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = os.path.join(self.tmp.name, "pc")
        self.root = S.saves_root(self.data)
        self.backups = S.backups_dir(self.data)
        # The old install: a whole data folder with two saves, a broken one and folders that are not saves.
        self.old = os.path.join(self.tmp.name, "old install")
        self.old_root = S.saves_root(self.old)
        make_container(self.old_root, "Player", [("Save Game Data", b"old player"), ("Save Game Header", b"h")],
                       user=XUID, config="cfg", display="Profile")
        make_container(self.old_root, "SARC0015", [("Save Game Data", b"story"), ("Save Game Header", b"h")],
                       user=XUID, config="cfg", version=2)
        Path(self.old_root, XUID, "cfg", "Broken~0123456789abcdef", "v1").mkdir(parents=True)
        Path(self.old_root, XUID, "cfg", "notes").mkdir()
        Path(self.old_root, XUID, "cfg", "notes", "readme.txt").write_text("not a save")
        Path(self.old, "data", S.TITLE_DIR, "cache").mkdir()
        Path(self.old, "settings.txt").write_text("x")

    def this_pc(self, config="cfg"):
        make_container(self.root, "Player", [("Save Game Data", b"pc player"), ("Save Game Header", b"h")],
                       user=XUID, config=config)

    def where(self):
        """{container name: path relative to this PC's saves root} after the import."""
        return {c.name: os.path.relpath(c.path, self.root).replace(os.sep, "/") for c in S.scan(self.root)}

    def run_import(self, source):
        plan = S.plan_import(self.root, source)
        return plan, S.apply_import(self.root, self.backups, plan)

    def assert_clean(self):
        self.assertFalse(os.path.exists(os.path.join(os.path.dirname(self.root), "import.new")))
        for base, dirs, _files in os.walk(self.root):
            self.assertEqual([d for d in dirs if d.endswith((".gone", ".new"))], [], base)

    def test_xuid_folder_is_the_runtime_constant(self):
        xuser = (ROOT / "d3d12/crates/leonida-hle/src/modules/xuser.rs").read_text(encoding="utf-8")
        value = re.search(r"pub const XUID: u64 = (0x[0-9A-Fa-f_]+);", xuser).group(1).replace("_", "")
        self.assertEqual(S.XUID_DIR, f"{int(value, 16):016X}")
        game_save = (ROOT / "d3d12/crates/leonida-hle/src/modules/xgamesave.rs").read_text(encoding="utf-8")
        self.assertIn('.join(format!("{:016X}", xuser::XUID))', game_save)

    def test_whole_old_data_folder(self):
        self.this_pc()
        plan = S.plan_import(self.root, self.old)
        self.assertEqual([(i.container.name, i.config, i.from_source, i.replaces) for i in plan.items],
                         [("Player", "cfg", True, True), ("SARC0015", "cfg", True, False)])
        self.assertEqual([s[1] for s in plan.skipped], ["no version has a readable manifest"])
        self.assertEqual((plan.items[0].container.display, plan.items[1].container.version), ("Profile", 2))
        before = S.apply_import(self.root, self.backups, plan)
        self.assertEqual(self.where(), {"Player": f"{XUID}/cfg/{S.container_dir_name('Player')}",
                                        "SARC0015": f"{XUID}/cfg/{S.container_dir_name('SARC0015')}"})
        player = next(c for c in S.scan(self.root) if c.name == "Player")
        self.assertEqual(Path(player.blobs[0].path).read_bytes(), b"old player")
        self.assert_clean()
        # The replaced save was backed up first, with what was on this PC.
        self.assertIn("before-import", os.path.basename(before))
        with zipfile.ZipFile(before) as z:
            self.assertEqual(z.read(f"{XUID}/cfg/{S.container_dir_name('Player')}/v1/0"), b"pc player")
        # Nothing but saves came over, and the source is left as it was.
        self.assertFalse(Path(self.root, XUID, "cfg", "notes").exists())
        self.assertFalse(Path(self.root, XUID, "cfg", "Broken~0123456789abcdef").exists())
        self.assertEqual(len(S.scan(self.old_root)), 3)

    def test_launcher_backup_zip(self):
        backup = S.backup(self.old_root, os.path.join(self.tmp.name, "b"))
        self.this_pc()
        plan, before = self.run_import(backup)
        self.assertEqual([(i.container.name, i.from_source) for i in plan.items],
                         [("Player", True), ("SARC0015", True)])
        self.assertTrue(os.path.isfile(before))
        self.assertEqual(set(self.where()), {"Player", "SARC0015"})
        self.assert_clean()

    def test_zip_of_a_saves_tree_at_every_level(self):
        cfg = os.path.join(self.old_root, XUID, "cfg")
        story = S.container_dir_name("SARC0015")
        cases = {  # ZIP of: (folder, the prefix a ZIP of that folder has, configuration from the path?)
            "data folder": (self.old, "", True),
            "7952987A": (os.path.join(self.old, "data", S.TITLE_DIR), "7952987A/", True),
            "saves": (self.old_root, "saves/", True),
            "user": (os.path.join(self.old_root, XUID), XUID + "/", True),
            "configuration": (cfg, "cfg/", False),  # nothing above it in the ZIP says it is a configuration
            "container": (os.path.join(cfg, story), story + "/", False),
        }
        for label, (folder, under, from_path) in cases.items():
            with self.subTest(label):
                shutil.rmtree(self.data, ignore_errors=True)
                self.this_pc(config="mine")
                plan, _ = self.run_import(zip_folder(folder, os.path.join(self.tmp.name, label + ".zip"), under))
                config = "cfg" if from_path else "mine"
                self.assertTrue(all(i.config == config and i.from_source == from_path for i in plan.items))
                self.assertEqual(self.where()["SARC0015"], f"{XUID}/{config}/{story}")
                found = next(c for c in S.scan(self.root) if c.name == "SARC0015")
                self.assertEqual((found.version, Path(found.blobs[0].path).read_bytes()), (2, b"story"))
                self.assert_clean()

    def test_folder_at_every_level(self):
        cfg = os.path.join(self.old_root, XUID, "cfg")
        story = S.container_dir_name("SARC0015")
        loose = os.path.join(self.tmp.name, "kept copy", story)
        shutil.copytree(os.path.join(cfg, story), loose)
        cases = {  # folder: configuration from its path?
            os.path.join(self.old, "data", S.TITLE_DIR): True,
            self.old_root: True,
            os.path.join(self.old_root, XUID): True,
            cfg: True,  # its own path says it: .../<XUID>/cfg
            os.path.join(cfg, story): True,
            os.path.dirname(loose): False,
            loose: False,
        }
        for folder, from_path in cases.items():
            with self.subTest(folder):
                shutil.rmtree(self.data, ignore_errors=True)
                self.this_pc(config="mine")
                plan, _ = self.run_import(folder)
                config = "cfg" if from_path else "mine"
                self.assertTrue(all(i.config == config for i in plan.items), [i.config for i in plan.items])
                self.assertEqual(self.where()["SARC0015"], f"{XUID}/{config}/{story}")
                self.assert_clean()

    def test_configuration_from_the_source_path_wins(self):
        other = os.path.join(self.tmp.name, "other")
        make_container(S.saves_root(other), "Slot_9", [("Save Game Data", b"9")], user=XUID, config="their_cfg")
        self.this_pc(config="mine")
        self.run_import(other)
        self.assertEqual(self.where()["Slot_9"], f"{XUID}/their_cfg/{S.container_dir_name('Slot_9')}")
        # Another user folder in the source (an older install's) still lands in this PC's user folder.
        make_container(S.saves_root(other), "Slot_8", [("Save Game Data", b"8")], user="0123456789ABCDEF",
                       config="their_cfg")
        self.run_import(other)
        self.assertEqual(self.where()["Slot_8"], f"{XUID}/their_cfg/{S.container_dir_name('Slot_8')}")

    def test_configuration_from_this_pc(self):
        loose = os.path.join(self.tmp.name, "loose")
        make_container(loose, "Slot_1", [("Save Game Data", b"1")], user="a", config="b")
        self.this_pc(config="only_one")
        plan, before = self.run_import(os.path.join(loose, "a", "b"))
        self.assertEqual([(i.config, i.from_source, i.replaces) for i in plan.items], [("only_one", False, False)])
        self.assertEqual(before, "")  # nothing replaced, no backup needed
        self.assertEqual(self.where()["Slot_1"], f"{XUID}/only_one/{S.container_dir_name('Slot_1')}")

    def test_configuration_missing_asks(self):
        loose = os.path.join(self.tmp.name, "loose")
        make_container(loose, "Slot_1", [("Save Game Data", b"1")], user="a", config="b")
        source = zip_folder(loose, os.path.join(self.tmp.name, "loose.zip"))
        for mine, several in (([], False), (["one", "two"], True)):
            with self.subTest(mine=mine):
                shutil.rmtree(self.data, ignore_errors=True)
                for config in mine:
                    Path(self.root, XUID, config).mkdir(parents=True)
                for src in (loose, source):
                    with self.assertRaises(S.NeedsConfiguration) as caught:
                        S.plan_import(self.root, src)
                    self.assertEqual(caught.exception.several, several)
                    self.assertFalse(os.path.exists(os.path.join(os.path.dirname(self.root), "import.new")))
                self.assertEqual(S.scan(self.root), [])
                self.assertEqual(S.this_pc_configs(self.root), mine)  # no folder was invented

    def test_replacing_backs_up_first_and_keeps_the_newer_copy(self):
        self.this_pc()
        twice = os.path.join(self.tmp.name, "twice")
        for n, (user, data) in enumerate(((XUID, b"older"), ("0123456789ABCDEF", b"newer"))):
            path = make_container(S.saves_root(twice), "Player", [("Save Game Data", data)], user=user, config="cfg")
            os.utime(Path(path, "v1", "0"), (1_600_000_000 + n * 1000,) * 2)
        plan = S.plan_import(self.root, twice)
        self.assertEqual([(i.container.name, i.replaces) for i in plan.items], [("Player", True)])
        self.assertEqual([s[1] for s in plan.skipped], ["an older copy of the same container"])
        before = S.apply_import(self.root, self.backups, plan)
        self.assertEqual(S.list_backups(self.backups), [before])
        with zipfile.ZipFile(before) as z:
            self.assertEqual(z.read(f"{XUID}/cfg/{S.container_dir_name('Player')}/v1/0"), b"pc player")
        player = next(c for c in S.scan(self.root) if c.name == "Player")
        self.assertEqual(Path(player.blobs[0].path).read_bytes(), b"newer")
        self.assert_clean()

    def test_path_traversal_is_refused(self):
        self.this_pc()
        container = S.container_dir_name("Evil")
        manifest = S.build_manifest("Evil", "Evil", ["Save Game Data"])
        for bad in (f"../{container}/v1/manifest", f"{XUID}/../../{container}/v1/manifest",
                    f"/{container}/v1/manifest", f"C:/{container}/v1/manifest", f"a\\..\\{container}/v1/manifest"):
            with self.subTest(bad):
                zip_path = os.path.join(self.tmp.name, "evil.zip")
                with zipfile.ZipFile(zip_path, "w") as z:
                    z.writestr(f"saves/{XUID}/cfg/{container}/v1/0", b"x")
                    z.writestr(f"saves/{XUID}/cfg/{container}/v1/manifest", manifest)
                    z.writestr(zipfile.ZipInfo(bad), manifest)
                with self.assertRaises(S.SaveError):
                    S.plan_import(self.root, zip_path)
                self.assertEqual(set(self.where()), {"Player"})
                self.assertFalse(os.path.exists(os.path.join(os.path.dirname(self.root), "import.new")))
                for base in (self.tmp.name, os.path.dirname(self.root), os.path.dirname(os.path.dirname(self.root))):
                    self.assertFalse(os.path.exists(os.path.join(base, container)))

    def test_not_saves(self):
        self.this_pc()
        junk = os.path.join(self.tmp.name, "junk")
        Path(junk, "folder~notahash", "v1").mkdir(parents=True)
        Path(junk, "folder~notahash", "v1", "manifest").write_bytes(S.build_manifest("a", "b", []))
        Path(junk, "Bad~0123456789abcdef", "v1").mkdir(parents=True)
        Path(junk, "Bad~0123456789abcdef", "v1", "manifest").write_bytes(b"\x09\x00\x00\x00x")
        Path(junk, "photos").mkdir()
        Path(junk, "photos", "a.png").write_bytes(b"\x89PNG")
        found, skipped = S.find_containers(junk)
        self.assertEqual((found, [s[0] for s in skipped]), ([], ["junk/Bad~0123456789abcdef"]))
        for source in (junk, os.path.join(self.tmp.name, "missing")):
            with self.assertRaises(S.SaveError):
                S.plan_import(self.root, source)
        not_zip = os.path.join(self.tmp.name, "not.zip")
        Path(not_zip).write_bytes(b"not a zip")
        with self.assertRaises(S.SaveError):
            S.plan_import(self.root, not_zip)
        self.assertEqual(set(self.where()), {"Player"})

    def test_this_pcs_own_saves_are_not_imported_over_themselves(self):
        self.this_pc()
        with self.assertRaises(S.SaveError):
            S.plan_import(self.root, self.data)
        self.assertEqual(set(self.where()), {"Player"})

    def test_discard_removes_the_extracted_zip(self):
        self.this_pc()
        plan = S.plan_import(self.root, S.backup(self.old_root, os.path.join(self.tmp.name, "b")))
        self.assertTrue(os.path.isdir(plan.staging))
        S.discard_import(plan)
        self.assertFalse(os.path.exists(plan.staging))
        self.assertEqual(set(self.where()), {"Player"})


class BytesTests(unittest.TestCase):
    def test_entropy(self):
        self.assertEqual(S.entropy(b""), 0.0)
        self.assertEqual(S.entropy(b"aaaa"), 0.0)
        self.assertAlmostEqual(S.entropy(bytes(range(256)) * 4), 8.0)

    def test_describe_plain_and_packed(self):
        plain = S.describe(asav(2, 1, b'{"a":1}\r\n' * 40))
        self.assertEqual((plain["kind"], plain["packed"], plain["editable"]), ("asav", False, False))
        self.assertEqual((plain["title"], plain["slot"], plain["asav_kind"]), ("Hello", "slot", 2))
        packed = S.describe(asav(1, 3, bytes((i * 167 + i // 7) % 256 for i in range(8192))))
        self.assertTrue(packed["packed"])
        self.assertIn("Editing is not supported", S.explain(packed))
        self.assertIn("checksum", S.explain(plain))
        self.assertEqual(S.describe(b"hello world\n")["kind"], "text")
        self.assertEqual(S.describe(b"")["kind"], "unknown")

    def test_viewer_helpers(self):
        dump = S.hexdump(b"ABC\x00" * 10)
        self.assertTrue(dump.startswith("00000000  41 42 43 00"))
        self.assertIn("ABC.ABC.", dump)
        self.assertIn("more bytes", S.hexdump(bytes(100), limit=32))
        found = S.strings(b"\x00\x01hello world\x01\x01" + "wide text".encode("utf-16-le"))
        self.assertIn("hello world", found)
        self.assertIn("wide text", found)


if __name__ == "__main__":
    unittest.main()
