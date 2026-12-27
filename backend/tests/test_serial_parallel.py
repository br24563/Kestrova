"""
Results do not depend on how the work is shared out, to the last bit.

Two things run in parallel, each of which could change the rounding:

- Numba's threads trace the rays of a large bundle (optics/_fasttrace.py).
  A bundle is traced by the serial kernel, by the parallel one on one thread
  and by the parallel one on all of them.
- Processes trace the builds of a tolerance run and the starts of a global
  search. They run linear algebra on one thread, this process on as many as
  the library likes: OPENBLAS_NUM_THREADS is therefore left alone here, since
  setting it would hide a difference between the two.

Tolerancing with other metrics, cross terms, zoom positions, irregularity and
compensators in several processes is tested where each of these is.
"""

import pytest

from optics import _fasttrace as ft
from optics import python_targets as pt
from optics import tolerancing as tl
from optics.lens_data import Constraint, LensData, Operand, PythonTarget
from optics.lens_optimize import optimize
from optics.tolerance_metric import ToleranceMetric
from tests.corpus import build_lens, corpus_entries

CODE = """
def target(lens):
    return lens.value("efl") + lens.value("wavefront_rms", field=0)
"""


def corpus(lens_id: str, varied=(), **update) -> LensData:
    (entry,) = [e for e in corpus_entries() if e["id"] == lens_id]
    lens = build_lens(entry).model_copy(deep=True, update=update)
    for i in varied:
        lens.surfaces[i].radius *= 1.005
        lens.surfaces[i].variables = ["radius"]
    return lens


def with_targets(lens: LensData) -> LensData:
    """A ray, an MTF, a Zernike term and a target in Python in the merit."""
    pt.approve(CODE)
    lens.python_targets = [PythonTarget(name="mine", code=CODE)]
    kinds: list[dict] = [
        {"kind": "ray_incidence", "surface": 3, "field": 1, "pupil_y": 0.7},
        {"kind": "mtf_tangential", "frequency": 50.0, "field": 1, "target": 1.0},
        {"kind": "zernike", "term": 11, "field": 0},
        {"kind": "python", "function": "mine"},
    ]
    lens.merit.operands = [Operand(weight=0.01, **kind) for kind in kinds]
    lens.constraints = [Constraint(kind="total_track", minimum=1e-3)]
    return LensData.model_validate(lens.model_dump())


OPTIMIZED = {
    "19 surfaces": lambda: corpus("us10330892-ex1", (0, 4)),
    "all targets": lambda: with_targets(corpus("us4190324-ex1", (0, 2))),
    "zoom": lambda: corpus("us6181484-ex1", (0, 5)),
    "tilted mirrors": lambda: corpus("us4265510-sys10", (0, 1)),
    "past 90 degrees": lambda: corpus("us7046458-ex1", (0, 5)),
}


@pytest.fixture(autouse=True)
def data_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("KESTROVA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("KESTROVA_DISABLE_SCRIPTING", raising=False)


@pytest.mark.skipif(not ft.AVAILABLE, reason="needs Numba")
@pytest.mark.parametrize("name", OPTIMIZED)
def test_optimization_with_any_number_of_threads(name, monkeypatch):
    many = ft.numba.get_num_threads()
    results = []
    for work, threads in ((10**12, many), (0, 1), (0, many)):
        monkeypatch.setattr(ft, "PARALLEL_MIN_WORK", work)
        ft.numba.set_num_threads(threads)
        try:
            r = optimize(OPTIMIZED[name](), max_iterations=1)
        finally:
            ft.numba.set_num_threads(many)
        assert r["iterations"] == 1 and r["merit_after"] < r["merit_before"]
        results.append([r["variables"], r["history"], r["lens"].model_dump()])
    assert results[0] == results[1] == results[2]


def test_tolerances_of_tilted_mirrors_in_any_number_of_processes():
    lens = corpus("us4265510-sys10")
    errors = [
        tl.Tolerance(kind="DLR", surface=1, limit=2e-5),
        tl.Tolerance(kind="TRX", surface=3, limit=1e-5),
        tl.Tolerance(kind="DFA", surface=0, limit=0.2),
    ]
    metric = ToleranceMetric(kind="mtf_average", frequency=20.0, field=0)
    one, three = (
        tl.analyze(lens, errors, metric=metric, trials=100, check=3, workers=n)
        for n in (1, 3)
    )
    assert one.to_dict() == three.to_dict()


def test_tolerances_of_a_wide_field_begun_here_and_ended_by_others(monkeypatch):
    """What a run does by itself: other processes take over when it is slow."""
    lens = corpus("us7046458-ex1")
    errors = [
        tl.Tolerance(kind="DLF", surface=4, limit=2.0),
        tl.Tolerance(kind="DLY", surface=2, last_surface=3, limit=2e-5),
    ]
    one = tl.monte_carlo(lens, errors, trials=5, workers=1)
    monkeypatch.setattr(tl, "_PATIENCE", 0.0)
    monkeypatch.setattr(tl.os, "cpu_count", lambda: 4)
    assert tl.monte_carlo(lens, errors, trials=5, workers=None) == one
