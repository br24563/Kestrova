"""
The parallel kernel really is parallel, also when loaded from Numba's
on-disk cache.

Numba names a cached function by its module, name and line, not by its
compile options. The serial and parallel kernels were compiled from one
function, so whichever was compiled first was loaded for both, and large
traces ran on one thread.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from optics import _fasttrace

SCRIPT = """
import numba
import numpy as np
from optics import _fasttrace as ft

def layer():
    # set only once code compiled with parallel=True has run
    try:
        return numba.threading_layer() != ""
    except ValueError:
        return False

trace, seen = ft.trace, []

def recorded(*args):
    out = trace(*args)
    seen.append(layer())
    return out

ft.trace = recorded
ft.warm_up()  # a few rays, then enough for the parallel kernel
print(*seen)
"""


@pytest.mark.skipif(not _fasttrace.AVAILABLE, reason="needs Numba")
def test_each_kernel_is_cached_as_itself(tmp_path):
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path))
    for run in ("compiled", "from the cache"):
        out = subprocess.run(
            [sys.executable, "-c", SCRIPT], capture_output=True, text=True,
            cwd=Path(__file__).resolve().parents[1], env=env, check=True,
            timeout=100)
        *small, large = out.stdout.split()
        assert small and set(small) == {"False"} and large == "True", run
