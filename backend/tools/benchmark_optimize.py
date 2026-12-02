"""
Time an optimization of the corpus's long aspheric lens (US 10,330,892
Example 1: eight aspheric elements, 19 surfaces) with the compiled ray
trace and with the NumPy trace. Run from backend/:

    python -m tools.benchmark_optimize

It varies every lens radius (16 variables), holds the focal length, and
runs damped least squares from the patent's design with a small
perturbation, so the optimizer has work to do. Each trace runs in its own
process (OPTICS_NO_NUMBA must be set before the engine is imported).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

LENS_ID = "us10330892-ex1"


def run_once() -> dict:
    import time
    import warnings

    warnings.simplefilter("ignore")
    from optics import _fasttrace as ft
    from optics import raytrace as rt
    from optics.lens_data import Constraint, to_system
    from optics.lens_optimize import optimize
    from tests.corpus import build_lens, corpus_entries

    entry = next(e for e in corpus_entries() if e["id"] == LENS_ID)
    lens = build_lens(entry)
    efl = rt.first_order(to_system(lens)).efl
    for s in lens.surfaces:
        if s.radius:
            s.radius *= 1.02  # start 2 % away from the design
            s.variables = ["radius"]
    lens.constraints = [Constraint(kind="efl", target=efl)]
    kernel = ft.supports(rt.build_sequence(to_system(lens)))
    if kernel:
        ft.warm_up()
        optimize(lens, max_iterations=1)  # compile every kernel path first
    start = time.perf_counter()
    report = optimize(lens, max_iterations=30)
    seconds = time.perf_counter() - start
    return {
        "kernel": kernel,
        "seconds": seconds,
        "evaluations": report["evaluations"],
        "iterations": report["iterations"],
        "variables": len(report["variables"]),
        "merit_before": report["merit_before"],
        "merit_after": report["merit_after"],
    }


def main() -> int:
    if "--child" in sys.argv:
        print(json.dumps(run_once()))
        return 0
    results = {}
    for label, env in (("compiled", {}), ("numpy", {"OPTICS_NO_NUMBA": "1"})):
        out = subprocess.run(
            [sys.executable, "-m", "tools.benchmark_optimize", "--child"],
            env={**os.environ, **env},
            capture_output=True,
            text=True,
            check=True,
        )
        results[label] = json.loads(out.stdout.strip().splitlines()[-1])
    for label, r in results.items():
        print(
            f"{label:9} kernel={r['kernel']!s:5} {r['variables']} variables, "
            f"{r['iterations']} iterations, {r['evaluations']} merit evaluations: "
            f"{r['seconds']:.2f} s (merit {r['merit_before']:.3g} -> {r['merit_after']:.3g})"
        )
    speedup = results["numpy"]["seconds"] / results["compiled"]["seconds"]
    print(f"compiled is {speedup:.1f}x faster")
    return 0


if __name__ == "__main__":
    sys.exit(main())
