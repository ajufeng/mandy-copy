"""Verify that the 9/7 layout preserves both tile coordinates."""

from pathlib import Path
import unittest

from support import HERE, mrt0_words, translate_listing


class WideShadowTileCoordinates(unittest.TestCase):
    def test_tile_across_the_old_horizontal_boundary(self):
        fixture = Path(HERE) / "fixtures" / "wide_shadow_tile_coords.asm"
        translated = translate_listing("ps_wide_shadow_tile_coords", fixture.read_bytes())
        self.assertEqual(mrt0_words(translated), [319, 89, 319, 89])
