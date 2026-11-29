"""Synthetic frame-meter lines for the port control log reader."""

import runpy
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "port_ctl.py"
SUMMARIZE = runpy.run_path(str(SCRIPT))["summarize"]


class FrameSummaryTests(unittest.TestCase):
    stamp = "2000-01-01T00:00:00.000000Z"
    prefix = f"{stamp} INFO leonida_gpu::host: "

    def test_detailed_frame_meter_preserves_previous_summary(self):
        line = (
            self.prefix + "20.0 fps, 50.0 ms/frame (1.0 preparing: 12.0 on the GPU), "
            "34 draws/frame, dropped 5 without a host pipeline (2 being made) and 3 indirect"
        )
        self.assertEqual(
            SUMMARIZE(line),
            self.stamp + " 20.0 fps, 50.0 ms/frame | (1.0 preparing | 12.0 on the GPU | "
            "34 draws/frame | dropped 5 without a host pipeline (2 being made)",
        )

    def test_compact_frame_meter_retains_drop_and_pipeline_counts(self):
        line = (
            self.prefix + "20.0 fps, 50.0 ms/frame, 34 draws/frame, "
            "dropped 5 recorded draws or dispatches and 3 indirect (2 pipelines being made)"
        )
        self.assertEqual(
            SUMMARIZE(line),
            self.stamp + " 20.0 fps, 50.0 ms/frame | 34 draws/frame | "
            "dropped 5 recorded draws or dispatches and 3 indirect (2 pipelines being made)",
        )


if __name__ == "__main__":
    unittest.main()
