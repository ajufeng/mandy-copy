"""Reads the `A/B phase` lines of a leonida.log (LEONIDA_AB) and tells, for the phases in the world
(draws a frame >= 1000), by switch bit: the median of each metric with the bit off and on, and the
paired difference of phase N against phase N^2^bit (same cycle, differing in that bit alone;
each phase in one pair at most) with a 95 %
interval. Metrics: frame time (mean), the card's busy time, and the CPU block of each phase
(list calls, tables asked, searching, submitting threads' user and kernel time), and the
spikes: p99 of the frames, and the phases with a frame over 100 ms. Each paired difference says
whether it lies outside its 95 % interval (a real gap) or inside it (not told from noise).

Usage: python -I scripts/ab_cpu.py <leonida.log>
"""

import math
import re
import statistics
import sys

MIN_DRAWS = 1000.0
METRICS = [
    ("frame_ms", r"frames, mean ([\d.]+) ms"),
    ("p99_ms", r"tail: p99=([\d.]+)ms"),
    ("max_ms", r"max=([\d.]+)ms"),
    ("over100", r"over100=(\d+)"),
    ("card_busy_ms", r"card idle [\d.]+ ms a frame, busy ([\d.]+)"),
    ("list_calls_ms", r"cpu: list_calls=([\d.]+)ms"),
    ("tables", r"tables=([\d.]+)"),
    ("search_ms", r"search=([\d.]+)ms"),
    ("submit_user_ms", r"submit_user=([\d.]+)ms"),
    ("submit_kernel_ms", r"submit_kernel=([\d.]+)ms"),
]
HEAD = re.compile(r"A/B phase (\d+) bits (\d+) on \[([^\]]*)\]")
DRAWS = re.compile(r"([\d.]+) draws a frame")
# Two-sided 95 % Student t by degrees of freedom 1..30.
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
       2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
       2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def parse(lines):
    """Phases in the world: {number: {"bits": int, "on": [names], metric: value}}."""
    phases = {}
    for line in lines:
        head = HEAD.search(line)
        if not head:
            continue
        draws = DRAWS.search(line)
        if not draws or float(draws.group(1)) < MIN_DRAWS:
            continue
        phase = {"bits": int(head.group(2)), "on": head.group(3).split()}
        for name, pattern in METRICS:
            found = re.search(pattern, line)
            if found:
                phase[name] = float(found.group(1))
        phases[int(head.group(1))] = phase
    return phases


def interval(diffs):
    """Mean of the differences and the half width of its 95 % interval (None under two)."""
    mean = statistics.fmean(diffs)
    if len(diffs) < 2:
        return mean, None
    t = T95[len(diffs) - 2] if len(diffs) - 1 <= len(T95) else 1.96
    return mean, t * statistics.stdev(diffs) / math.sqrt(len(diffs))


def report(phases):
    out = []
    width = max((p["bits"] for p in phases.values()), default=0).bit_length()
    for bit in range(width):
        names = [p["on"] for p in phases.values() if p["bits"] == 1 << bit]
        label = " ".join(names[0]) if names else "?"
        out.append(f"bit {bit} ({label})")
        for name, _ in METRICS:
            off = [p[name] for p in phases.values() if not p["bits"] >> bit & 1 and name in p]
            on = [p[name] for p in phases.values() if p["bits"] >> bit & 1 and name in p]
            diffs = []
            # Disjoint pairs: phase N with N ^ 2^bit, which is the same cycle of the switches (the
            # bits of a phase are its number modulo 2^k) and differs in that bit alone. Each
            # phase is in one pair at most, so the differences do not share a measure.
            for number, p in phases.items():
                q = phases.get(number ^ (1 << bit))
                if not p["bits"] >> bit & 1 or q is None or name not in p or name not in q:
                    continue
                if p["bits"] ^ q["bits"] != 1 << bit:
                    continue
                diffs.append(p[name] - q[name])
            if name == "over100" and off and on:
                out.append(
                    f"  phases with a frame over 100 ms: off {sum(v > 0 for v in off)}/{len(off)}"
                    f" on {sum(v > 0 for v in on)}/{len(on)}"
                )
                continue
            if name == "max_ms" and off and on:
                out.append(f"  worst frame: off {max(off):.1f} ms on {max(on):.1f} ms")
                continue
            if not off or not on:
                out.append(f"  {name}: no phase in both arms")
                continue
            text = f"  {name}: median off {statistics.median(off):.3f} on {statistics.median(on):.3f}"
            if diffs:
                mean, half = interval(diffs)
                span = "n/a (one pair)" if half is None else f"+-{half:.3f}"
                if half is None:
                    verdict = "no interval"
                elif abs(mean) > half:
                    verdict = "OUTSIDE the 95 % interval: a real gap"
                else:
                    verdict = "INSIDE the 95 % interval: not told from noise"
                text += f"; on-off paired {mean:+.3f} {span} (95 %, {len(diffs)} pairs) {verdict}"
            else:
                text += "; no pair N, N^2^bit"
            out.append(text)
    return "\n".join(out) if out else "no phase in the world (>= 1000 draws a frame)"


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8", errors="replace") as f:
        phases = parse(f)
    print(report(phases))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    sys.exit(main(sys.argv))
