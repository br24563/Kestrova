"""
Ray aiming for an object at infinity.

An object at infinity is placed FAR_OBJECT (1e6 m) away, but its rays start
on a plane two semi-apertures ahead of the first surface, so no coordinate
of a traced ray is ever that large. Aiming must therefore reach the stop
target to its own accuracy, 1e-10 of the stop radius, not to round-off at
1e6 m (about 1.4e-5 mm), which let edge rays differ from ray-optics and
Optiland by up to 4e-6 mm at the image (ROADMAP.md, A8).

The lenses are the corpus lenses whose comparison with both programs
failed for that reason, at the fields and pupil points the comparison uses.
A few of their rays are not aimed at all: they would have to travel
backwards to reach a surface, which the trace rejects (see KNOWN in
test_reference_programs). This test checks the accuracy of the rays that
are aimed; it does not decide whether those should be.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from optics import lens_data as ld
from optics import raytrace as rt
from optics.fields import gaussian_pupil, resolve_fields
from tools.reference_inputs import reference_lenses

RESULTS = Path(__file__).resolve().parent / "references" / "programs"
LENSES = dict(reference_lenses())

CASES = [
    "double-gauss-us2784643",
    "us4213674-ex1",
    "us4217034-ex1",
    "us4787724-ex1",
    "us6181484-ex1-tele",
    "us6181484-ex1-wide",
    "us6212016-ex1a",
    "us6212016-ex1b",
    "us6519097-ex1",
    "us7239455-ex1",
    "us8154801-ex1-wide",
]


@pytest.mark.parametrize("lens_id", CASES)
def test_aimed_rays_of_an_infinite_object_meet_their_stop_targets(lens_id):
    tracing, fields = resolve_fields(ld.to_system(LENSES[lens_id]))
    seq = rt.build_sequence(tracing)
    fo = rt.first_order(tracing, seq=seq)
    assert seq.object_infinite
    points = json.loads((RESULTS / f"{lens_id}.json").read_text(encoding="utf-8"))[
        "pupil_points"
    ]
    px = np.array([p[0] for p in points])
    py = np.array([p[1] for p in points])
    rs = fo.stop_semi_diameter
    for f in fields:
        p0, d0, conv = rt.aim_rays(seq, fo, f.hx, f.hy, px, py)
        x, y, ok = rt._stop_coords(seq, p0[conv], d0[conv])
        assert ok.all()
        miss = np.max(np.hypot(x - px[conv] * rs, y - py[conv] * rs), initial=0.0)
        # aim_rays converges to 1e-10 of the stop radius; allow 10 times that
        assert (
            miss <= 1e-9 * rs
        ), f"field ({f.hx}, {f.hy}): misses by {miss * 1e3:.2e} mm"
        # most rays are aimed, so the check above is not empty
        assert conv.sum() >= len(px) // 2


@pytest.mark.parametrize("lens_id", [
    "geiser-triplet",
    "us4190324-ex1",
    "us4217034-ex1",
    "us5808804-ex1",
    "us10330892-ex1",
])
def test_aiming_uses_its_last_newton_step(lens_id):
    # the step that follows convergence costs nothing (its Jacobian is
    # already traced) and takes the error from 1e-10 to round-off
    tracing, fields = resolve_fields(ld.to_system(LENSES[lens_id]))
    seq = rt.build_sequence(tracing)
    fo = rt.first_order(tracing, seq=seq)
    px, py, _ = gaussian_pupil(4)
    rs = fo.stop_semi_diameter
    for f in fields:
        p0, d0, conv = rt.aim_rays(seq, fo, f.hx, f.hy, px, py)
        x, y, _ = rt._stop_coords(seq, p0[conv], d0[conv])
        miss = np.hypot(x - px[conv] * rs, y - py[conv] * rs)
        assert conv.any() and miss.max() <= 1e-13 * rs
