"""tools/rdna2spirv.py parsed in pieces gives the tree and the code object a whole-file parse gives.

    python -I tests/test_piecewise_parse_translator.py

The translator tests load tools/rdna2spirv.py through tests/semantic/support.py's loader, which parses it in pieces
(tests/semantic/piecewise_parse.py); tests/test_piecewise_parse.py checks that loader on every other file. This one
file is the reason the pieces exist, and its two whole-file parses are the slow part: about 37 s each for its 24 544
lines on CPython 3.14.0 (Windows 11, 2 December 2026), against about 3 s in pieces. It is a file of its own so that
the standard-library runner, which runs one file at a time per worker, runs it beside test_piecewise_parse.py's
repository scan rather than after it. Standard library only; reads tracked files only.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The helpers, and the same imports of piecewise_parse and support, as test_piecewise_parse.py.
from test_piecewise_parse import (  # noqa: E402
    SPLITS, TRANSLATOR, code_facts, difference, dump, pp, read, support, whole)


class TranslatorTest(unittest.TestCase):
    def test_the_translator_tree_and_code_object_slow(self):
        data = read(TRANSLATOR)
        expected = dump(whole(data, TRANSLATOR))                            # seconds where the pieces are needed
        tree = pp.parse_pieces(data, TRANSLATOR)
        if SPLITS:
            self.assertIsNotNone(tree, "the pieces were given up")
        if tree is not None:
            got = dump(tree)
            self.assertTrue(got == expected, difference(got, expected))
            del got
        del expected, tree
        reference = compile(data, TRANSLATOR, "exec", dont_inherit=True)    # and seconds again
        code = support.PiecewiseLoader("rdna2spirv", TRANSLATOR).source_to_code(data, TRANSLATOR)
        self.assertEqual(code, reference)
        self.assertTrue(code_facts(code) == code_facts(reference), "positions or nested code differ")


if __name__ == "__main__":
    unittest.main()
