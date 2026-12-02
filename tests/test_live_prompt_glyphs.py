"""tools/live_prompt_glyphs.py and tools/abc_file.py: the movie that follows a device switch during play.

No game file: the title's movie is stood in for by the standalone PlayStation movie with an ActionScript block made
here in the title's shape (a document class `Main` with private class constants, `mx.core.SpriteAsset` with the
plain constructor, and the 38 symbol classes under it). The code the tool adds is run by a small interpreter of the
instructions it writes, over fake display objects, so what each method does is checked, not only its layout."""
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import abc_file as A  # noqa: E402
import live_prompt_glyphs as live  # noqa: E402
import pc_prompt_glyphs as pc  # noqa: E402
import ps_prompt_glyphs as ps  # noqa: E402

N = sorted(ps.GLYPHS)


def title_like_abc():
    """An ABC laid out like the title's glyph movie's block (names only, no code of the title's)."""
    a = A.Abc()
    pub = a.namespace(A.NS_PACKAGE, "")
    pkg = a.namespace(A.NS_PACKAGE, "platform_xbsx.input_icons")
    disp = a.namespace(A.NS_PACKAGE, "flash.display")
    mx = a.namespace(A.NS_PACKAGE, "mx.core")
    private = a.namespace(A.NS_PRIVATE, "")
    a.double(1.5)
    sprite, klass, number = a.qname(disp, "Sprite"), a.qname(pub, "Class"), a.qname(pub, "Number")
    assert number

    def add_class(name_mn, super_mn, class_traits=()):
        iinit = a.method()
        a.bodies.append(A.Body(iinit, 1, 1, 9, 10, live.PLAIN_CONSTRUCTOR))
        cinit = a.method()
        a.bodies.append(A.Body(cinit, 1, 1, 9, 10, bytes([0xD0, 0x30, 0x47])))
        a.instances.append(A.Instance(name_mn, super_mn, 0x09, private, [], iinit, []))
        a.classes.append((cinit, list(class_traits)))
        init = a.method()
        a.bodies.append(A.Body(init, 1, 1, 1, 2, bytes([0xD0, 0x30, 0x47])))
        a.scripts.append((init, [A.Trait(name_mn, A.TRAIT_CLASS, [1, len(a.classes) - 1])]))

    consts = [A.Trait(a.qname(private, "Button_%d" % n), A.TRAIT_CONST, [i + 1, klass, 0]) for i, n in enumerate(N)]
    add_class(a.qname(pkg, "Main"), sprite, consts)
    add_class(a.qname(mx, "SpriteAsset"), sprite)
    asset = a.instances[-1].name
    for n in N:
        add_class(a.qname(pkg, "Main_Button_%d" % n), asset)
    return a


def standin(abc=None):
    """The standalone PlayStation movie with the title-like block in place of its own, at the title's length."""
    data = ps.build()
    tags, start = ps.read_tags(data)
    body = struct.pack("<I", 1) + b"frame1\0" + (abc or title_like_abc()).serialize()
    out = b"".join(ps.tag(code, body if code == 82 else b) for code, b in tags)
    return ps.pad_movie(data[:8] + data[8:start] + out, live.MOVIE_SIZE)


def sprite_tags(body):
    """The tags inside a DefineSprite body (after its id and frame count)."""
    o, out = 4, []
    while o < len(body):
        head = struct.unpack_from("<H", body, o)[0]
        code, length = head >> 6, head & 63
        o += 2
        if length == 63:
            length = struct.unpack_from("<I", body, o)[0]
            o += 4
        out.append((code, body[o:o + length]))
        o += length
    return out


GLYPHS = None


def glyphs():
    global GLYPHS
    if GLYPHS is None:
        GLYPHS = pc.trace(pc.builtin())
    return GLYPHS


# ---------------------------------------------------------------- a small interpreter of the added code


class Thrown(Exception):
    pass


class Child:
    def __init__(self, name=None):
        self.name, self.visible = name, True


class FakeSprite:
    """A display object container with the members the added code uses."""

    def __init__(self, names):
        self.children = [Child(n) for n in names]
        self.stage = object()
        self.listeners = {}

    def get(self, name):
        if name == "numChildren":
            return len(self.children)
        if name == "stage":
            return self.stage
        raise Thrown("no property %s" % name)

    def call(self, name, args):
        if name == "getChildByName":
            return next((c for c in self.children if c.name == args[0]), None)
        if name == "getChildAt":
            if not 0 <= args[0] < len(self.children):
                raise Thrown("RangeError")
            return self.children[args[0]]
        if name == "getChildIndex":
            return self.children.index(args[0])
        if name == "addEventListener":
            self.listeners.setdefault(args[0], []).append(args[1])
            return None
        if name == "removeEventListener":
            if args[1] in self.listeners.get(args[0], []):
                self.listeners[args[0]].remove(args[1])
            return None
        raise Thrown("no method %s" % name)

    def dispatch(self, kind):
        for listener in list(self.listeners.get(kind, [])):
            listener(Event(self))

    def shown(self):
        return [c.visible for c in self.children]


class Event:
    def __init__(self, target):
        self.currentTarget = target

    def get(self, name):
        return getattr(self, name)


class Closure:
    def __init__(self, vm, method, this):
        self.vm, self.method, self.this = vm, method, this

    def __call__(self, *args):
        return self.vm.run(self.method, self.this, list(args))


class ClassObject:
    """`Main`: its class traits as properties (slots with their defaults, methods as closures)."""

    def __init__(self, vm, traits):
        self.vm, self.slots, self.methods = vm, {}, {}
        for t in traits:
            name = vm.abc.text(vm.abc.multinames[t.name][2])
            if t.kind in (A.TRAIT_SLOT, A.TRAIT_CONST):
                self.slots[name] = struct.unpack("<d", vm.abc.doubles[t.data[2]])[0] if t.data[2] else None
            elif t.kind == A.TRAIT_METHOD:
                self.methods[name] = t.data[1]
        self.closures = {}

    def get(self, name):
        if name in self.slots:
            return self.slots[name]
        if name in self.methods:
            return Closure(self.vm, self.methods[name], self)  # a new closure each time, as a player may make
        raise Thrown("no property %s" % name)

    def set(self, name, value):
        if name not in self.slots:
            raise Thrown("no slot %s" % name)
        self.slots[name] = value

    def call(self, name, args):
        if name not in self.methods:
            raise Thrown("no method %s" % name)
        return self.vm.run(self.methods[name], self, args)


def prop(obj, name):
    return obj.get(name) if hasattr(obj, "get") else getattr(obj, name)


class VM:
    def __init__(self, abc, main):
        self.abc = abc
        self.main = ClassObject(self, abc.classes[main][1])
        self.globals = {"Main": self.main}
        self.run(abc.classes[main][0], self.main, [])  # the static initialiser

    def run(self, method, this, args):
        body = self.abc.body_of(method)
        steps = {at: (op, a, nxt) for at, op, a, nxt in live.walk(body.code)}
        local = [this] + list(args) + [None] * body.locals
        stack, pc_ = [], 0
        for _ in range(10000):
            op, a, nxt = steps[pc_]
            name = lambda i: self.abc.text(self.abc.multinames[i][2])  # noqa: E731
            try:
                if op in (live.GETLOCAL0, live.GETLOCAL1, live.GETLOCAL2, live.GETLOCAL3):
                    stack.append(local[op - live.GETLOCAL0])
                elif op in (live.SETLOCAL2, live.SETLOCAL3):
                    local[op - live.SETLOCAL2 + 2] = stack.pop()
                elif op == live.GETLOCAL:
                    stack.append(local[a[0]])
                elif op == live.SETLOCAL:
                    local[a[0]] = stack.pop()
                elif op == live.INCLOCAL_I:
                    local[a[0]] += 1
                elif op in (live.PUSHSCOPE, live.POP):
                    stack.pop()
                elif op == live.CONSTRUCTSUPER:
                    del stack[len(stack) - a[0] - 1:]
                elif op == live.RETURNVOID:
                    return None
                elif op == live.LABEL:
                    pass
                elif op == live.GETLEX:
                    stack.append(self.globals[name(a[0])])
                elif op == live.GETPROPERTY:
                    obj = stack.pop()
                    if obj is None:
                        raise Thrown("TypeError: null")
                    stack.append(prop(obj, name(a[0])))
                elif op == live.SETPROPERTY:
                    value, obj = stack.pop(), stack.pop()
                    if isinstance(obj, Child) and name(a[0]) == "visible":
                        obj.visible = bool(value)
                    else:
                        obj.set(name(a[0]), value)
                elif op in (live.CALLPROPERTY, live.CALLPROPVOID):
                    argv = stack[len(stack) - a[1]:]
                    del stack[len(stack) - a[1]:]
                    obj = stack.pop()
                    result = obj.call(name(a[0]), argv)
                    if op == live.CALLPROPERTY:
                        stack.append(result)
                elif op == live.PUSHBYTE:
                    stack.append(a[0] - 256 if a[0] > 127 else a[0])
                elif op == live.PUSHSTRING:
                    stack.append(self.abc.text(a[0]))
                elif op == live.PUSHDOUBLE:
                    stack.append(struct.unpack("<d", self.abc.doubles[a[0]])[0])
                elif op == live.MULTIPLY:
                    b_, a_ = stack.pop(), stack.pop()
                    stack.append(float(a_) * b_)
                elif op == live.INCREMENT:
                    stack.append(float(stack.pop()) + 1)
                elif op == live.NOT:
                    stack.append(not stack.pop())
                elif op == live.EQUALS:
                    b_, a_ = stack.pop(), stack.pop()
                    stack.append(a_ == b_)
                elif op == live.GREATEREQUALS:
                    b_, a_ = stack.pop(), stack.pop()
                    stack.append(a_ >= b_)
                elif op in (live.IFTRUE, live.IFFALSE):
                    v = stack.pop()
                    if bool(v) == (op == live.IFTRUE):
                        nxt += a[0]
                elif op in (live.IFEQ, live.IFNE, live.IFLT):
                    b_, a_ = stack.pop(), stack.pop()
                    if {live.IFEQ: a_ == b_, live.IFNE: a_ != b_, live.IFLT: a_ < b_}[op]:
                        nxt += a[0]
                elif op == live.JUMP:
                    nxt += a[0]
                else:
                    raise AssertionError(op)
            except Thrown as error:
                for start, end, target, _, _ in body.exceptions:
                    if start <= pc_ < end:
                        stack, nxt = [error], target
                        break
                else:
                    raise
            pc_ = nxt
        raise AssertionError("the method did not return")


def hooked():
    abc = title_like_abc()
    added = live.hook(abc)
    vm = VM(abc, abc.find_class(live.MAIN))
    ctor = abc.instances[abc.find_class("Main_Button_30")].iinit
    return abc, added, vm, ctor


# ---------------------------------------------------------------- tests


class AbcFile(unittest.TestCase):
    def test_a_block_is_read_and_written_back_byte_for_byte(self):
        for raw in (ps.build_abc(["Main_Button_%d" % n for n in N]), title_like_abc().serialize()):
            abc = A.parse(raw)
            self.assertEqual(abc.serialize(), raw)
        abc = A.parse(title_like_abc().serialize())
        self.assertEqual(len(abc.instances), 2 + len(N))
        self.assertEqual(abc.name(abc.instances[abc.find_class("Main_Button_30")].name),
                         "platform_xbsx.input_icons:Main_Button_30")

    def test_what_is_added_keeps_every_index(self):
        abc = title_like_abc()
        before = (len(abc.strings), len(abc.multinames), len(abc.doubles))
        self.assertEqual(abc.string("Number"), abc.string("Number"), "an existing string is used again")
        s = abc.string("somethingNew")
        self.assertEqual(s, before[0])
        self.assertEqual(abc.qname(abc.namespace(A.NS_PACKAGE, ""), "Number"), 3)
        again = A.parse(abc.serialize())
        self.assertEqual(again.text(s), "somethingNew")

    def test_u30_and_a_truncated_block(self):
        self.assertEqual(A.u30(0), b"\0")
        self.assertEqual(A.u30(127), b"\x7f")
        self.assertEqual(A.u30(128), b"\x80\x01")
        self.assertEqual(A.Reader(A.u30(0x3FFFFFFF)).u30(), 0x3FFFFFFF)
        self.assertEqual(A.u30(-1), b"\xff\xff\xff\xff\x0f")
        raw = title_like_abc().serialize()
        with self.assertRaises((ValueError, IndexError)):
            A.parse(raw[:-3])


class Code(unittest.TestCase):
    def test_the_added_code_passes_the_checks(self):
        abc, added, _, _ = hooked()
        self.assertEqual(len(added.bodies), 4 + len(N), "four methods and the 38 constructors")
        asset = abc.body_of(abc.instances[abc.find_class(live.ASSET)].iinit)
        self.assertEqual(asset.code, live.PLAIN_CONSTRUCTOR, "the shared base is left as it is")
        for body in added.bodies:
            stack, scope = live.check_body(abc, body)
            self.assertLessEqual(stack, body.max_stack)
        again = A.parse(abc.serialize())
        main = again.find_class(live.MAIN)
        names = [again.text(again.multinames[t.name][2]) for t in again.classes[main][1]]
        self.assertEqual(names[-11:], ["lnLo", "lnFamily", "lnHi", "lnMade", "lnShown", "lnTickFn", "lnAddedFn",
                                       "lnShow", "lnInit", "lnTick", "lnAdded"])
        self.assertEqual(names[:len(N)], ["Button_%d" % n for n in N], "the title's constants stay first")

    def test_the_slots_are_in_a_row_and_the_sentinels_exist_only_at_run_time(self):
        abc, added, vm, _ = hooked()
        order = ("lnLo", "lnFamily", "lnHi", "lnMade", "lnShown")
        self.assertEqual([added.slots[k] for k in order], [len(N) + 1 + i for i in range(5)])
        raw = abc.serialize()
        for bits in (live.SENTINEL_LOW, live.SENTINEL_HIGH):
            self.assertNotIn(struct.pack("<Q", bits), raw, "not in the block's bytes")
        self.assertIn(struct.pack("<Q", live.FAMILY_UNSET), raw)
        # The static initialiser made them, exactly.
        as_bits = lambda v: struct.unpack("<Q", struct.pack("<d", v))[0]  # noqa: E731
        self.assertEqual(as_bits(vm.main.slots["lnLo"]), live.SENTINEL_LOW)
        self.assertEqual(as_bits(vm.main.slots["lnHi"]), live.SENTINEL_HIGH)
        self.assertEqual((vm.main.slots["lnMade"], vm.main.slots["lnShown"]), (0.0, 0.0))
        main = abc.find_class(live.MAIN)
        cinit = abc.body_of(abc.classes[main][0])
        self.assertEqual(cinit.code[:2] + cinit.code[2 + len(added.cinit_added):], bytes([0xD0, 0x30, 0x47]),
                         "the title's own initialiser follows unchanged")

    def test_the_checker_refuses_bad_code(self):
        abc = title_like_abc()
        bad = [
            bytes([live.POP, live.RETURNVOID]),  # underflow
            bytes([live.GETLOCAL0]),  # runs off the end
            bytes([live.GETLOCAL0, live.JUMP, 0xFC, 0xFF, 0xFF, live.RETURNVOID]),  # backward, not onto a label
            bytes([live.GETLOCAL0, live.IFTRUE, 1, 0, 0, live.GETLOCAL0, live.RETURNVOID]),  # depths differ where paths meet
            bytes([live.GETLOCAL3, live.POP, live.RETURNVOID]),  # a local the body lacks
            bytes([live.GETLOCAL0, live.GETLOCAL0, live.POP, live.POP, live.RETURNVOID]),  # over max_stack
            bytes([0x01, live.RETURNVOID]),  # an instruction the tool does not write
        ]
        for code in bad:
            with self.assertRaises(ValueError, msg=code.hex()):
                live.check_body(abc, A.Body(0, 1, 1, 0, 1, code))
        ok = live.Asm().op(live.GETLOCAL0).op(live.POP).label("l", mark=True).op(live.RETURNVOID).code()
        self.assertEqual(live.check_body(abc, A.Body(0, 1, 1, 0, 1, ok)), (1, 0))

    def test_the_tool_refuses_a_block_it_does_not_know(self):
        abc = title_like_abc()
        live.hook(abc)
        with self.assertRaises(ValueError):
            live.hook(abc)  # twice
        abc = title_like_abc()
        abc.body_of(abc.instances[abc.find_class("Main_Button_59")].iinit).code = bytes([0xD0, 0x30, 0x47])
        with self.assertRaises(ValueError):
            live.hook(abc)
        abc = title_like_abc()
        abc.instances[abc.find_class("Main_Button_30")].super_name = abc.instances[0].super_name
        with self.assertRaises(ValueError):
            live.hook(abc)


class Behaviour(unittest.TestCase):
    NAMES = [None, None, None, "p", None, None]  # bounds, two keyboard pieces, three pad pieces on top
    PAD = [True, False, False, True, True, True]
    KEYS = [True, True, True, False, False, False]

    def test_a_new_prompt_shows_the_family_in_the_slot(self):
        _, _, vm, ctor = hooked()
        vm.main.slots["lnFamily"] = 1.0
        pad = FakeSprite(self.NAMES)
        vm.run(ctor, pad, [])
        self.assertEqual(pad.shown(), self.PAD)
        vm.main.slots["lnFamily"] = 2.0
        keys = FakeSprite(self.NAMES)
        vm.run(ctor, keys, [])
        self.assertEqual(keys.shown(), self.KEYS, "the bounds always stay")
        self.assertEqual((vm.main.slots["lnMade"], vm.main.slots["lnShown"]), (2.0, 2.0), "counted")
        # Unset (the movie as built, not served by the runtime): the pad.
        vm.main.slots["lnFamily"] = struct.unpack("<d", struct.pack("<Q", live.FAMILY_UNSET))[0]
        other = FakeSprite(self.NAMES)
        vm.run(ctor, other, [])
        self.assertEqual(other.shown(), self.PAD)

    def test_a_prompt_on_the_stage_follows_a_switch_and_one_off_it_stops_listening(self):
        _, _, vm, ctor = hooked()
        vm.main.slots["lnFamily"] = 0.0
        s = FakeSprite(self.NAMES)
        vm.run(ctor, s, [])
        self.assertEqual(len(s.listeners["enterFrame"]), 1)
        vm.main.slots["lnFamily"] = 2.0
        s.dispatch("enterFrame")
        self.assertEqual(s.shown(), self.KEYS)
        vm.main.slots["lnFamily"] = 1.0
        s.dispatch("enterFrame")
        self.assertEqual(s.shown(), self.PAD)
        self.assertEqual((vm.main.slots["lnMade"], vm.main.slots["lnShown"]), (1.0, 3.0))
        s.dispatch("enterFrame")
        self.assertEqual(vm.main.slots["lnShown"], 3.0, "no switch, not counted")
        # Taken off the stage: the frame listener goes, one for being put back comes.
        s.stage = None
        s.dispatch("enterFrame")
        self.assertEqual(s.listeners["enterFrame"], [])
        self.assertEqual(len(s.listeners["addedToStage"]), 1)
        vm.main.slots["lnFamily"] = 2.0
        s.stage = object()
        s.dispatch("addedToStage")
        self.assertEqual(s.listeners["addedToStage"], [])
        self.assertEqual(len(s.listeners["enterFrame"]), 1)
        self.assertEqual(s.shown(), self.KEYS, "shown again when put back")
        # The same function objects are added and removed: a second prompt shares them.
        t = FakeSprite(self.NAMES)
        vm.run(ctor, t, [])
        self.assertIs(t.listeners["enterFrame"][0], s.listeners["enterFrame"][0])

    def test_nothing_is_changed_when_it_is_already_right(self):
        _, _, vm, ctor = hooked()
        vm.main.slots["lnFamily"] = 2.0
        s = FakeSprite(self.NAMES)
        vm.run(ctor, s, [])
        calls = []
        real = s.call
        s.call = lambda name, args: (calls.append(name), real(name, args))[1]
        s.dispatch("enterFrame")
        self.assertNotIn("getChildIndex", calls, "the loop is skipped")

    def test_whatever_goes_wrong_the_prompt_is_still_made(self):
        _, _, vm, ctor = hooked()
        plain = FakeSprite([None, None, None])  # no named piece (children not made yet, or another sprite)
        vm.run(ctor, plain, [])
        self.assertEqual(plain.shown(), [True, True, True])
        broken = FakeSprite(self.NAMES)
        broken.call = lambda name, args: (_ for _ in ()).throw(Thrown("broken"))
        vm.run(ctor, broken, [])  # caught inside lnInit
        del vm.main.methods["lnInit"]
        vm.run(ctor, FakeSprite(self.NAMES), [])  # caught in the constructor


class Movie(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = standin()
        cls.data = live.build_over(cls.base, glyphs())

    def test_the_movie_is_the_title_s_length_and_keeps_its_tables(self):
        self.assertEqual(len(self.data), live.MOVIE_SIZE)
        self.assertEqual(struct.unpack_from("<I", self.data, 4)[0], live.MOVIE_SIZE)
        b, _ = ps.read_tags(self.base)
        m, _ = ps.read_tags(self.data)
        for code in (56, 76, 1000, 69, 43, 9):
            self.assertEqual([x for x in b if x[0] == code], [x for x in m if x[0] == code], code)
        self.assertEqual(live.family_offset(self.data), self.data.find(struct.pack("<Q", live.FAMILY_UNSET)))
        for bits in (live.SENTINEL_LOW, live.SENTINEL_HIGH):
            self.assertNotIn(struct.pack("<Q", bits), self.data)
        _, spare = live.room(self.data, self.base)
        self.assertGreater(spare, 0)

    def test_every_sprite_holds_both_pictures_and_names_its_first_key(self):
        movie = ps.Movie(compact=True)
        m, _ = ps.read_tags(self.data)
        ids = ps.exports_of(m)
        self.assertEqual(sorted(ids.values()), N)
        sprites = {struct.unpack_from("<H", body)[0]: body for code, body in m if code == 39}
        shapes = {struct.unpack_from("<H", body)[0] for code, body in m if code == 32}
        for cid, n in ids.items():
            placed = []
            for code, body in sprite_tags(sprites[cid]):
                if code == 26:
                    flags = body[0]
                    depth, shape = struct.unpack_from("<HH", body, 1)
                    # The name is the last field (no clip depth): its letter and a zero end the tag.
                    name = body[-2:-1].decode() if flags & 0x20 and body[-1] == 0 else None
                    placed.append((depth, shape, name))
            self.assertEqual([p[0] for p in placed], list(range(1, len(placed) + 1)), n)
            named = [i for i, p in enumerate(placed) if p[2]]
            self.assertEqual(len(named), 1, n)
            self.assertEqual(placed[named[0]][2], live.FIRST_PAD)
            self.assertTrue({p[1] for p in placed} <= shapes)
            # The bounds, the keyboard drawing, then the PlayStation drawing on top (shape counts).
            keys = [i for i in glyphs().sprite(movie, n).items if i != live.bounds_shape_pc(movie, n)]
            self.assertEqual(named[0], 1 + len(keys), n)
            self.assertEqual(len(placed) - named[0], len(ps.build_sprite(movie, n).items) - 1, n)

    def test_the_added_code_is_in_the_movie(self):
        m, _ = ps.read_tags(self.data)
        body = [b for code, b in m if code == 82][0]
        abc = A.parse(body[body.index(b"\0", 4) + 1:])
        main = abc.find_class(live.MAIN)
        self.assertIn("lnFamily", [abc.text(abc.multinames[t.name][2]) for t in abc.classes[main][1]])
        for n in N:
            ctor = abc.body_of(abc.instances[abc.find_class("Main_Button_%d" % n)].iinit)
            self.assertEqual(len(ctor.exceptions), 1, n)

    def test_it_does_not_fit_when_the_room_is_not_there(self):
        small = standin()
        # The same movie, cut short by its padding and more: the two sets cannot fit.
        tags, start = ps.read_tags(small)
        kept = b"".join(ps.tag(c, b) for c, b in tags if c != 77)
        short = small[:8] + small[8:start] + kept
        short = short[:4] + struct.pack("<I", len(short)) + short[8:]
        with self.assertRaises(ValueError):
            live.build_over(short, glyphs())

    def test_deterministic(self):
        self.assertEqual(live.build_over(self.base, glyphs()), self.data)


if __name__ == "__main__":
    unittest.main()
