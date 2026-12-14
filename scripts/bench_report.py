#!/usr/bin/env python3
"""Turn criterion's raw output into the markdown tables in the README.

Run `cargo bench` first, then `python3 scripts/bench_report.py`. Every number
is read from target/criterion/**/new/estimates.json, so nothing in the README
tables is typed by hand. Times are the *mean*, with criterion's 95% confidence
interval for the mean; speedups are ratios of means, with a range obtained by
dividing the interval ends against each other (the widest honest bound).
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "target/criterion")
SYNTHETIC = {"constants"}


def load(group, name):
    # criterion flattens "a/b" group ids into "a_b" directories.
    p = ROOT / group.replace("/", "_") / name.replace("/", "_") / "new" / "estimates.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text())["mean"]
    ci = m["confidence_interval"]
    return m["point_estimate"], ci["lower_bound"], ci["upper_bound"]


def fmt_time(ns):
    if ns >= 1e9:
        return f"{ns / 1e9:.2f} s"
    if ns >= 1e6:
        return f"{ns / 1e6:.1f} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:.1f} us"
    return f"{ns:.0f} ns"


def ratio(num, den):
    """Ratio of means plus the widest range the two intervals allow."""
    point = num[0] / den[0]
    return point, num[1] / den[2], num[2] / den[1]


def fmt_ratio(r):
    return f"{r[0]:.2f}x ({r[1]:.2f}-{r[2]:.2f})"


PROGRAMS = ["fib", "loop", "closures", "alloc", "sieve", "float", "constants"]


def vm_vs_tree():
    print("| program | tree-walker | register VM | speedup (range) |")
    print("|---|---:|---:|---:|")
    rs = []
    for p in PROGRAMS:
        t = load(f"vm_vs_treewalk/{p}", "tree_walk")
        v = load(f"vm_vs_treewalk/{p}", "register_vm")
        if not (t and v):
            continue
        r = ratio(t, v)
        if p not in SYNTHETIC:
            rs.append(r[0])
        print(f"| {p} | {fmt_time(t[0])} | {fmt_time(v[0])} | {fmt_ratio(r)} |")
    if rs:
        geo = 1.0
        for x in rs:
            geo *= x
        geo **= 1 / len(rs)
        print(f"\nGeometric mean speedup over the {len(rs)} non-synthetic programs: **{geo:.2f}x**")


VARIANTS = ["none", "const_fold", "copy_prop", "dce", "simplify_cfg",
            "all_passes", "fusion", "everything"]


def opt_table():
    print("Speedup of each variant relative to `none` (>1 is faster; the range is")
    print("the confidence-interval bound, so a range straddling 1.00 means *no")
    print("measurable difference*).\n")
    print("| program | " + " | ".join(VARIANTS[1:]) + " |")
    print("|---|" + "---:|" * (len(VARIANTS) - 1))
    for p in PROGRAMS:
        base = load(f"opt/{p}", "none")
        if not base:
            continue
        cells = []
        for v in VARIANTS[1:]:
            x = load(f"opt/{p}", v)
            if not x:
                cells.append("-")
                continue
            r = ratio(base, x)
            mark = "" if (r[1] > 1.0 or r[2] < 1.0) else " ~"
            cells.append(f"{r[0]:.2f}x{mark}")
        label = f"{p} (synthetic)" if p in SYNTHETIC else p
        print(f"| {label} | " + " | ".join(cells) + " |")
    print("\n`~` marks a result whose confidence interval includes 1.00, i.e. not "
          "distinguishable from noise.")
    print("\nAbsolute times for `none` and `everything`:\n")
    print("| program | none | everything |")
    print("|---|---:|---:|")
    for p in PROGRAMS:
        a, b = load(f"opt/{p}", "none"), load(f"opt/{p}", "everything")
        if a and b:
            print(f"| {p} | {fmt_time(a[0])} | {fmt_time(b[0])} |")


def compile_table():
    print("| program | passes off | passes on | cost of the passes |")
    print("|---|---:|---:|---:|")
    rows = 0
    for p in PROGRAMS:
        a = load("compile_time", f"{p}/passes_off")
        b = load("compile_time", f"{p}/passes_on")
        if a and b:
            rows += 1
            print(f"| {p} | {fmt_time(a[0])} | {fmt_time(b[0])} | {b[0] / a[0]:.2f}x |")
    if rows == 0:
        # An empty table in the README would look like a result. Refuse.
        sys.exit("bench_report: compile_time table is empty - criterion output not found")


if __name__ == "__main__":
    print("### VM vs tree-walker\n")
    vm_vs_tree()
    print("\n### Optimisation passes (execution)\n")
    opt_table()
    print("\n### Compile time\n")
    compile_table()
