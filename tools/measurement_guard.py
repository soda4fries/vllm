# SPDX-License-Identifier: Apache-2.0
"""Read-only timing gates. Use before/after DIR GPU[,GPU] or control METRIC JSON..."""

import json
import re
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

FIELDS = {
    "perf": r"performance level|perf level",
    "cap": r"power cap|max.*power",
    "sclk": r"\bsclk\b|\bgfxclk\b",
    "mclk": r"\bmclk\b|\buclk\b",
    "compute": r"compute partition",
    "memory": r"memory partition",
    "ecc": r"\bras\b|\becc\b|correctable|uncorrectable|\b(?:ce|ue)\b",
}


def normalize(data, devices):
    state = {}
    for device in devices:
        card = f"card{device}"
        readings = data[card]
        if not isinstance(readings, dict) or not readings:
            raise ValueError(f"empty telemetry for {card}")
        selected = {}
        for group, pattern in FIELDS.items():
            matches = {
                name: value
                for name, value in readings.items()
                if re.search(pattern, name, re.I)
            }
            # Keep unsupported readings explicit, including a field absent
            # from this GPU's JSON. Preserve the original strings in .raw.
            for name, value in matches.items():
                text = str(value).strip().lower()
                if (
                    value is None
                    or not text
                    or text in ("n/a", "unsupported")
                    or "not supported" in text
                ):
                    matches[name] = None
                elif "error" in text and group not in ("sclk", "mclk"):
                    raise ValueError(f"invalid {card} {name}: {value}")
            selected[group] = matches or None
        state[card] = selected
    return state


def snapshot(phase, directory, ids):
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", ids):
        raise ValueError("expected assigned GPU indices")
    devices = ids.split(",")
    directory.mkdir(parents=True, exist_ok=True)
    cmd = [
        "rocm-smi",
        "--device",
        *devices,
        "--showperflevel",
        "--showmaxpower",
        "--showclocks",
        "--showcomputepartition",
        "--showmemorypartition",
        "--showrasinfo",
        "--json",
    ]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    with (directory / f"device-{phase}.raw").open("x") as fp:
        json.dump(
            dict(cmd=cmd, stdout=run.stdout, stderr=run.stderr, rc=run.returncode), fp
        )
    run.check_returncode()
    state = normalize(json.loads(run.stdout), devices)
    with (directory / f"device-{phase}.json").open("x") as fp:
        json.dump(state, fp, sort_keys=True, indent=2)
    if phase == "after":
        checked(directory)


def compare(states):
    """Compare every supported reading, even across gaps in telemetry."""
    seen = {}
    for state in states:
        if not state or state.keys() != states[0].keys():
            raise ValueError("VOID device set changed")
        for card, groups in state.items():
            for group, fields in groups.items():
                if group in ("sclk", "mclk") or fields is None:
                    continue
                if not isinstance(fields, dict):
                    fields = {group: fields}
                for name, value in fields.items():
                    if value is None:
                        continue
                    key = card, group, name
                    if seen.setdefault(key, value) != value:
                        raise ValueError(f"VOID device state changed: {key}")


def checked(directory):
    states = [
        json.loads((directory / f"device-{phase}.json").read_text())
        for phase in ("before", "after")
    ]
    compare(states)
    return states


def control(metric, paths):
    """Check the entire series, including every intervening treatment."""
    if len(paths) < 3 or len({p.parent.resolve() for p in paths}) != len(paths):
        raise ValueError("need two distinct fresh controls around treatment")
    compare([state for path in paths for state in checked(path.parent)])
    values = []
    for path in paths:
        result = json.loads(path.read_text(), parse_float=Decimal)
        if result.get("failed") or result.get("completed") == 0:
            raise ValueError(f"failed requests in {path}")
        v = Decimal(str(result["mean_tpot_ms" if metric == "decode" else metric]))
        if not v.is_finite() or v <= 0:
            raise ValueError(f"invalid {metric} in {path}")
        values.append(Decimal(1000) / v if metric == "decode" else v)
    drift = abs(values[-1] - values[0]) * 100 / values[0]
    receipt = dict(
        metric=metric,
        paths=paths,
        values=values,
        drift_pct=drift,
        verdict="PASS" if drift <= 1 else "VOID",
    )
    out = paths[-1].parent / "sentinel.json"
    out.write_text(json.dumps(receipt, default=str, indent=2) + "\n")
    print(out, receipt["verdict"], "control drift %", drift)
    if drift > 1:
        raise ValueError("VOID control drift over 1%")


def vram(paths):
    if not paths:
        raise ValueError("missing VRAM counters")
    readings = {}
    for path in paths:
        value = Path(path).read_text().strip()
        if not value.isdecimal():
            raise ValueError(f"invalid VRAM reading {path}")
        readings[str(path)] = int(value)
    return readings


def drain(baseline, log):
    """Wait after teardown, then require each device at or below its own baseline."""
    limits = json.loads(baseline.read_text())
    start = time.monotonic()
    time.sleep(10)
    with log.open("a") as fp:
        for attempt in range(61):
            current = vram(limits)
            elapsed = time.monotonic() - start
            ready = all(value <= limits[path] for path, value in current.items())
            print(
                json.dumps(dict(elapsed=elapsed, used=current, ready=ready)),
                file=fp,
                flush=True,
            )
            if ready:
                return
            if attempt < 60:
                time.sleep(2)
    raise ValueError(f"VOID VRAM did not return to {baseline}")


if __name__ == "__main__":
    action, arg, *rest = sys.argv[1:]
    if action == "baseline":
        with Path(arg).open("x") as fp:
            json.dump(vram(rest), fp)
    elif action == "drain":
        drain(Path(arg), Path(*rest))
    elif action == "control":
        control(arg, list(map(Path, rest)))
    elif action in ("before", "after"):
        snapshot(action, Path(arg), *rest)
    else:
        raise SystemExit(__doc__)
