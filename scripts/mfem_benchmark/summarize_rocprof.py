#!/usr/bin/env python3
"""
Compare the rocprofv3 profiles of a run_rocprof_amg.sh results directory across
its rank counts.

For each rank count, the header gives hypre's own PCG setup and solve times
(from the HyprePCG print) with and without the profiler, and the iteration
count. Then, for each statistics table rocprofv3 wrote (HIP API calls, kernels,
memory copies, ...), the calls and the time per rank, averaged over the ranks,
of its most expensive entries at the largest rank count. An entry whose time
per rank grows with the rank count, although each rank's share of the problem
shrinks, is a candidate for the AMG slowdown.

Usage: summarize_rocprof.py <results_dir> [--top N]
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

RANK_DIR_RE = re.compile(r"^rank(\d+)$")
# rocprofv3 prefixes its files with the -o value, rank<R>
STATS_NAME_RE = re.compile(r"^(?:rank\d+_)?(?P<table>.+)_stats\.csv$")
NAME_WIDTH = 60


def hypre_times(log: Path):
    """Return (setup s, solve s, iterations) from a HyprePCG run's log, None where missing."""
    if not log.exists():
        return None, None, None
    # The logs contain NUL bytes.
    text = log.read_bytes().replace(b"\0", b"").decode(errors="replace")
    setup = re.search(r"PCG Setup:\s*wall clock time = (\S+)", text)
    solve = re.search(r"PCG Solve:\s*wall clock time = (\S+)", text)
    its = re.findall(r"PCG Iterations = (\d+)", text)
    return (float(setup[1]) if setup else None, float(solve[1]) if solve else None,
            int(its[-1]) if its else None)


def read_stats(rank_dir: Path):
    """Return {table: {name: (calls, total ns)}} for one rank's profile."""
    tables = defaultdict(dict)
    for path in rank_dir.rglob("*_stats.csv"):
        m = STATS_NAME_RE.match(path.name)
        if not m:
            continue
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                calls, total = row.get("Calls"), row.get("TotalDurationNs")
                if row.get("Name") and calls and total:
                    tables[m["table"]][row["Name"]] = (int(calls), float(total))
    return tables


def short(name: str) -> str:
    return name if len(name) <= NAME_WIDTH else name[:NAME_WIDTH - 3] + "..."


def fmt(value, spec):
    return "-" if value is None else format(value, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--top", type=int, default=25,
                        help="entries shown per table (default: 25)")
    args = parser.parse_args()

    runs = {}
    for d in args.results_dir.glob("n*"):
        if d.is_dir() and d.name[1:].isdigit():
            runs[int(d.name[1:])] = d
    if not runs:
        raise SystemExit(f"No run_rocprof_amg.sh results (n<ranks>/) in {args.results_dir}")
    counts = sorted(runs)

    print("hypre's PCG times in s, without / with the profiler")
    print(f"  {'ranks':>5s} {'its':>5s} {'setup':>8s} {'(prof)':>8s} {'solve':>8s} {'(prof)':>8s}")
    for n in counts:
        setup, solve, its = hypre_times(runs[n] / "plain.log")
        psetup, psolve, pits = hypre_times(runs[n] / "rocprof.log")
        print(f"  {n:5d} {fmt(its if its is not None else pits, '5d')} {fmt(setup, '8.3f')} "
              f"{fmt(psetup, '8.3f')} {fmt(solve, '8.3f')} {fmt(psolve, '8.3f')}")
    print()

    # mean[n][table][name] = (calls per rank, ms per rank), averaged over the ranks
    mean = {}
    for n in counts:
        rank_dirs = [d for d in runs[n].iterdir() if d.is_dir() and RANK_DIR_RE.match(d.name)]
        sums = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
        for d in rank_dirs:
            for table, entries in read_stats(d).items():
                for name, (calls, total) in entries.items():
                    sums[table][name][0] += calls
                    sums[table][name][1] += total
        nranks = max(len(rank_dirs), 1)
        mean[n] = {table: {name: (c / nranks, t / nranks / 1e6) for name, (c, t) in entries.items()}
                   for table, entries in sums.items()}
        if not rank_dirs:
            print(f"warning: no rank profiles in {runs[n]}")

    last = counts[-1]
    tables = sorted({table for n in counts for table in mean[n]})
    for table in tables:
        entries = mean[last].get(table, {})
        ranked = sorted(entries, key=lambda name: -entries[name][1])[:args.top]
        if not ranked:
            continue
        print(f"{table}: calls and ms per rank, top {len(ranked)} by time at {last} ranks")
        header = f"  {'name':{NAME_WIDTH}s}"
        for n in counts:
            header += f" {f'calls@{n}':>11s} {f'ms@{n}':>10s}"
        if len(counts) > 1:
            header += f" {'ms ratio':>8s}"
        print(header)
        for name in ranked:
            line = f"  {short(name):{NAME_WIDTH}s}"
            for n in counts:
                calls, ms = mean[n].get(table, {}).get(name, (None, None))
                line += f" {fmt(calls, '11.0f')} {fmt(ms, '10.1f')}"
            if len(counts) > 1:
                first = mean[counts[0]].get(table, {}).get(name, (None, None))[1]
                ratio = entries[name][1] / first if first else None
                line += f" {fmt(ratio, '8.2f')}"
            print(line)
        totals = [sum(ms for _, ms in mean[n].get(table, {}).values()) for n in counts]
        print(f"  {'total (all entries)':{NAME_WIDTH}s}" +
              "".join(f" {'':>11s} {t:10.1f}" for t in totals))
        print()


if __name__ == "__main__":
    main()
