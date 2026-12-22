"""
Where rays start in a system whose clear apertures are not known yet.

The optimizer and the tolerancer trace a lens in which only the stop limits
the beam. The start plane of a collimated beam sits a few beam widths ahead
of the lens, so it must be sized from the beam there, not from the
unlimited apertures: from far away, round-off in the start points keeps the
surface intersections from converging and good rays fail. Nor may the
result depend on how far ahead the plane is.
"""

import numpy as np
import pytest

from optics import lens_data as ld
from optics import raytrace as rt
from optics.merit import image_residuals
from tests.corpus import build_lens, corpus_entries

ENTRIES = {e["id"]: e for e in corpus_entries()}

# Rays of the default merit function that do not reach the image. No
# aperture limits the beam here, so these are rays the lens cannot pass at
# full aperture (the patents vignette most of these fields).
FAILED = {
    "us10330892-ex1": 0,
    "us4190324-ex1": 0,
    "us4213674-ex1": 10,
    "us4217034-ex1": 10,
    "us4286844-tab1": 37,
    "us4707085-ex1": 0,
    "us4787724-ex1": 52,
    "us5000548-ex1": 6,
    "us5808804-ex1": 0,
    "us6181484-ex1": 48,
    "us6212016-ex1a": 12,
    "us6212016-ex1b": 12,
    "us6519097-ex1": 18,
    "us7046458-ex1": 24,
    "us7239455-ex1": 24,
    "us7280289-ex1": 0,
    "us7684127-ex1": 0,
    "us8154801-ex1": 6,
    "us8767318-ex1": 0,
}


def merit(lens, monkeypatch):
    """(failed rays, sum of squares or None when the merit has no value)."""
    failed = []
    trace = rt.trace_field_rays

    def spy(*args, **kwargs):
        out = trace(*args, **kwargs)
        failed.append(int((~out[0].valid).sum()))
        return out

    with monkeypatch.context() as m:
        m.setattr(rt, "trace_field_rays", spy)
        try:
            r = image_residuals(ld._merit_system(lens), lens.merit)
        except ValueError:
            return sum(failed), None
    return sum(failed), float(np.sum(r**2))


def test_every_corpus_lens_is_listed():
    assert set(FAILED) == set(ENTRIES)


@pytest.mark.parametrize("lens_id", sorted(FAILED))
def test_failed_rays_in_the_merit_system(lens_id, monkeypatch):
    failed, _ = merit(build_lens(ENTRIES[lens_id]), monkeypatch)
    assert failed <= FAILED[lens_id]


@pytest.mark.parametrize("lens_id", ["us10330892-ex1", "us7046458-ex1"])
def test_merit_does_not_depend_on_the_placeholder_aperture(lens_id, monkeypatch):
    # 0.5 m is beyond every beam here, but near enough to trace from
    lens = build_lens(ENTRIES[lens_id])
    failed, value = merit(lens, monkeypatch)
    monkeypatch.setattr(ld, "_PLACEHOLDER_SEMI", 0.5)
    failed2, value2 = merit(lens, monkeypatch)
    assert failed == failed2
    assert value == pytest.approx(value2, rel=1e-6)


@pytest.mark.parametrize("lens_id", ["us10330892-ex1", "us7046458-ex1"])
def test_merit_does_not_depend_on_the_start_distance(lens_id, monkeypatch):
    lens = build_lens(ENTRIES[lens_id])
    results = []
    for margin in (1.0, 1.5, 8.0):
        monkeypatch.setattr(rt, "_BEAM_MARGIN", margin)
        results.append(merit(lens, monkeypatch))
    assert results[0][1] is not None
    for failed, value in results[1:]:
        assert failed == results[0][0]
        assert value == pytest.approx(results[0][1], rel=1e-6)
