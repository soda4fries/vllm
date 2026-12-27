# SPDX-License-Identifier: Apache-2.0
"""Offline fixture tests, never query a device."""

import json
import subprocess
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from measurement_guard import compare, control, drain, normalize, snapshot, vram

CARD = {
    "Performance Level": "auto",
    "Max Graphics Package Power (W)": "350",
    "sclk clock speed:": "1800Mhz",
    "mclk clock speed:": "1600Mhz",
    "Compute Partition": "SPX",
    "Memory Partition": "NPS1",
    "RAS UMC Correctable Errors": "0",
}


class Gate(unittest.TestCase):
    def test_snapshot(self):
        for field in CARD:
            with self.subTest(field=field), TemporaryDirectory() as tmp:
                data = dict(CARD)
                data.pop(field)
                missing = normalize({"card6": data}, ["6"])
                data[field] = "Not supported"
                unsupported = normalize({"card6": data}, ["6"])
                actual = normalize({"card6": CARD}, ["6"])
                compare([actual, missing, unsupported, actual])
                data[field] = "changed"
                results = [
                    subprocess.CompletedProcess(
                        [], 0, json.dumps(dict(card6=CARD, card7=x)), ""
                    )
                    for x in (CARD, data)
                ]
                with patch(
                    "measurement_guard.subprocess.run", side_effect=results
                ) as smi:
                    snapshot("before", Path(tmp), "6,7")
                    clock = field.startswith(("sclk", "mclk"))
                    with (
                        nullcontext()
                        if clock
                        else self.assertRaisesRegex(ValueError, "VOID")
                    ):
                        snapshot("after", Path(tmp), "6,7")
                    self.assertEqual(smi.call_args.args[0][1:4], ["--device", "6", "7"])

    def test_partial_telemetry(self):
        def read(cap):
            data = {"Performance Level": "auto", "sclk": 500}
            if cap is not None:
                data["Power Cap"] = cap
            return normalize({"card0": data}, ["0"])

        self.assertIsNone(read(None)["card0"]["cap"])
        self.assertIsNone(read("Not supported")["card0"]["cap"]["Power Cap"])
        self.assertEqual(read(None)["card0"]["sclk"]["sclk"], 500)
        with self.assertRaisesRegex(ValueError, "VOID"):
            compare([read(350), read(None), read(351)])
        with self.assertRaises(ValueError):
            compare([read(350), {"card1": {}}])

    def test_drain(self):
        with TemporaryDirectory() as tmp:
            a, b, base, log = (Path(tmp) / name for name in ("a", "b", "base", "log"))
            a.write_text("11")
            b.write_text("12")
            base.write_text(json.dumps(vram([a, b])))
            b.write_text("13")

            def release(delay):
                if delay == 2:
                    b.write_text("12")

            with patch("measurement_guard.time.sleep", side_effect=release) as wait:
                drain(base, log)
                self.assertEqual([c.args[0] for c in wait.call_args_list], [10, 2])
            a.write_text("12")
            with (
                patch("measurement_guard.time.sleep"),
                self.assertRaisesRegex(ValueError, "VOID"),
            ):
                drain(base, log)
            b.unlink()
            with (
                patch("measurement_guard.time.sleep"),
                self.assertRaises(FileNotFoundError),
            ):
                drain(base, log)

    def test_control(self):
        with TemporaryDirectory() as tmp:
            files = []
            for arm in ("first", "treatment", "last"):
                d = Path(tmp) / arm
                d.mkdir()
                for when in ("before", "after"):
                    (d / f"device-{when}.json").write_text(
                        json.dumps(normalize({"card6": CARD}, ["6"]))
                    )
                files.append(d / "bench.json")
                files[-1].write_text('{"rate":100}')
            for value in (99, 101):
                files[-1].write_text(json.dumps(dict(rate=value)))
                control("rate", files)
            for value in (98.999, 101.001, 0, "NaN"):
                files[-1].write_text(json.dumps(dict(rate=value)))
                with self.assertRaises(ValueError):
                    control("rate", files)
            with self.assertRaises(ValueError):
                control("rate", files[:2] + files[:1])


if __name__ == "__main__":
    unittest.main()
