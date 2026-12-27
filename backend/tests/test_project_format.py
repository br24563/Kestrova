"""
Tests for the versioned project format (optics/io/project.py,
PROJECT_FORMAT.md).

tests/project_files holds frozen documents of every format version, written
when that version was current: v<N>.json, the same lens in each, and
v<N>-<what>.json for what the version added. Each must still open and mean
the same, so a project saved by any Kestrova keeps opening in later ones.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from optics.fields import field_summary
from optics.io import project as P
from optics.lens_data import LensData, aperture_of, configuration_system, to_system
from optics.lens_optimize import evaluate_constraints, merit_report
from optics.materials import D_LINE, get_material, material_label, refractive_index
from optics.mtf_analysis import diffraction_limited_mtf
from optics.python_targets import TargetNotRun, approve
from optics.raytrace import build_sequence, first_order, trace_field_rays
from optics.reference_lenses import get_reference

FILES = Path(__file__).parent / "project_files"

#: The files of every released format, as SHA-256 of their JSON (so line
#: endings and layout do not count). They never change: projects of these
#: formats are on users' disks. A new format's files are added when it is
#: released (CI_CD.md).
RELEASED = {
    "kestrova-project-v1.schema.json": (
        "f536fe19c663eb685089c7f2f0b8400ea528d7eb45abe4c0a7bd20dd60fc8c5c"
    ),
    "kestrova-project-v2.schema.json": (
        "65c46a82f3646cdd5fedee9b5f10a30ecfe5b8708e8bbb7f23fccecdb886b5ad"
    ),
    "v0.json": ("fa5dca0771caae05c14e402119495ad1458f09bd584e4b5d0b75a93eb15ba8bb"),
    "v1.json": ("916843f8e79a297a00caba93af3b58eb93f90bcdf1d544e9e380f85c01165ecb"),
    "v2-image-f-number.json": (
        "6f4387f4e68bd5df19eac6799a9ac04cd89ffc789d1a97183019567126c7a4d6"
    ),
    "v2-image-na.json": (
        "f604ac33805e8dedae9440ff50e74793e4679901082eefd8df67080f1549b653"
    ),
    "v2-object-na.json": (
        "65934f2235f54788a7ee64f44cfe6382e6a105a9e456aba5c25563fc9868fbc5"
    ),
    "v2-working-f-number.json": (
        "d17eaaf2302771714f25b23476bc92a1a4fcabf040398d6dd70d1cbfd835c9a0"
    ),
    "v2.json": ("1ffb5e394e06322b93f7fcff7638143a67ce531e7d369f1841f3330958f58e75"),
}


def geiser() -> LensData:
    return get_reference("geiser-triplet").build()


def test_round_trip():
    lens = geiser()
    text = P.dumps(lens)
    doc = json.loads(text)
    assert doc["format"] == "kestrova-project"
    assert doc["format_version"] == P.FORMAT_VERSION
    assert P.loads(text) == lens


@pytest.mark.parametrize("version", range(P.FORMAT_VERSION + 1))
def test_every_version_still_opens(version):
    """The frozen document of each version reads as the same lens."""
    path = FILES / f"v{version}.json"
    assert path.exists(), (
        f"No frozen example for project format {version}: add {path.name} "
        "(see optics/io/project.py)"
    )
    assert P.loads(path.read_text()) == geiser()


def digest(path: Path) -> str:
    doc = json.loads(path.read_text(encoding="utf-8"))
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("name", RELEASED)
def test_released_formats_do_not_change(name):
    folder = P.SCHEMA_DIR if name.endswith(".schema.json") else FILES
    assert digest(folder / name) == RELEASED[name], (
        f"{name} belongs to a released project format, so it must stay as it "
        "is. Give the change a new FORMAT_VERSION (see optics/io/project.py)"
    )


def schema_fields(version: int) -> dict:
    """(model, field) -> default, for every field of a version's schema."""
    s = json.loads(P.schema_path(version).read_text(encoding="utf-8"))
    models = {"lens": s, **s["$defs"]}
    return {
        (model, field): description.get("default")
        for model, d in models.items()
        for field, description in d.get("properties", {}).items()
    }


def values_of(field: str, node) -> list:
    """Every value stored under a key of this name, at any depth."""
    if isinstance(node, list):
        return [v for item in node for v in values_of(field, item)]
    if not isinstance(node, dict):
        return []
    return [v for k, v in node.items() if k == field] + values_of(
        field, list(node.values())
    )


@pytest.mark.parametrize("version", range(2, P.FORMAT_VERSION + 1))
def test_examples_use_what_the_version_added(version):
    """An example that leaves a new field at its default guards nothing."""
    paths = [FILES / f"v{version}.json", *FILES.glob(f"v{version}-*.json")]
    docs = [json.loads(p.read_text()) for p in paths]
    assert all(d["format_version"] == version for d in docs)
    before = schema_fields(version - 1)
    for (model, field), default in schema_fields(version).items():
        if (model, field) not in before:
            assert any(v != default for v in values_of(field, docs)), (
                f"No example of project format {version} sets {model}.{field}: "
                f"add tests/project_files/v{version}-<what>.json"
            )


# The lens of the v2-*.json examples: biconvex, its stop on the first surface,
# so the entrance pupil is the stop. Lengths in metres.
R1, R2, THICKNESS = 0.06, -0.05, 0.006
OBJECT = 0.2
#: N-BK7 as SCHOTT publishes it: B1, C1, B2, C2, B3, C3 (um^2)
SELLMEIER = (1.03961212, 0.00600069867, 0.231792344, 0.0200179144)
SELLMEIER += (1.01046945, 103.560653)
MELT_INDEX = 1.618


def sellmeier(wavelength: float) -> float:
    w = (wavelength * 1e6) ** 2
    pairs = zip(SELLMEIER[::2], SELLMEIER[1::2])
    return math.sqrt(1 + sum(b * w / (w - c) for b, c in pairs))


def cone(n: float, distance: float = math.inf) -> tuple[float, float]:
    """(focal length, tan U' at the image) of the example lens for a paraxial
    ray at height 1 on its first surface."""

    def trace(u):
        nu = u - (n - 1) / R1
        y = 1 + nu / n * THICKNESS
        return nu - y * (1 - n) / R2

    return -1 / trace(0.0), -trace(1 / distance)


@pytest.mark.parametrize(
    "name, kind, value, glass, index",
    [
        ("image-f-number", "image_f_number", 4.0, "OWN-CROWN", None),
        ("working-f-number", "working_f_number", 6.0, "MELT7", MELT_INDEX),
        ("image-na", "image_na", 0.1, "OWN-CROWN", None),
        ("object-na", "object_na", 0.05, "MELT7", MELT_INDEX),
    ],
)
def test_format_2_apertures_and_user_glasses(name, kind, value, glass, index):
    """What format 2 added keeps its meaning: the aperture gives the pupil,
    and the glass the index, that closed forms give."""
    lens = P.loads((FILES / f"v2-{name}.json").read_text())
    n = index or sellmeier(D_LINE)
    material = lens.surfaces[0].material
    assert material_label(material) == glass
    assert refractive_index(material, D_LINE) == pytest.approx(n, rel=1e-14)

    assert aperture_of(lens) == (kind, value)
    f, slope = cone(n, OBJECT if lens.object_distance else math.inf)
    if kind == "image_f_number":
        diameter = f / value
    elif kind == "working_f_number":
        diameter = 1 / (value * slope)
    elif kind == "image_na":
        diameter = 2 * math.tan(math.asin(value)) / slope
    else:
        diameter = 2 * OBJECT * math.tan(math.asin(value))
    fo = first_order(configuration_system(lens, 0))
    assert 2 * fo.entrance_pupil_semi_diameter == pytest.approx(diameter, rel=1e-12)


def test_format_2_zoomed_f_number_and_glass_data():
    lens = P.loads((FILES / "v2-image-f-number.json").read_text())
    got = [first_order(configuration_system(lens, k)).f_number for k in range(2)]
    assert got == pytest.approx([4, 8], rel=1e-12)
    glass = get_material(lens.surfaces[0].material)
    assert (glass.cte, glass.density) == (7.1, 2.51)
    assert glass.dispersion.range_um == (0.3, 2.5)
    assert glass.dn_dT_constants["T0"] == 22.0
    assert glass.dn_dT_constants["D0"] == 1.86e-6


def test_format_3_merit_targets():
    """What format 3 added keeps its meaning. An ideal lens f = 100 mm at the
    stop, 30 mm in front of a glass plate; the image at the paraxial focus,
    and 0.1 mm behind it in the second configuration."""
    f, h, gap, t, dz = 0.1, 0.004, 0.03, 0.005, 1e-4
    lens = P.loads((FILES / "v3-merit-targets.json").read_text())
    n_c, n_d = (refractive_index("N-BK7", wl) for wl in (656.2725e-9, D_LINE))
    # The rays are at 656 nm, where the ideal lens's focal length is that of
    # its glass (OPTICS.md, "Ideal lenses").
    f_c = f * (n_d - 1) / (n_c - 1)
    u = math.atan(h / f_c)  # the edge ray at (0.6, 0.8) of the stop
    inside = math.asin(math.sin(u) / n_c)
    u_d = math.atan(h / f)
    cutoff = 2 * math.sin(u_d) / D_LINE
    mtf = float(diffraction_limited_mtf(40e3 / cutoff))
    want = {
        "ray_x": 0.6 * h * (1 - gap / f_c),
        "ray_y": 0.8 * h * (1 - gap / f_c),
        "ray_z": 0.0,
        "ray_dir_x": -0.6 * math.sin(inside),
        "ray_dir_y": -0.8 * math.sin(inside),
        "ray_dir_z": math.cos(inside),
        "ray_incidence": u,
        "ray_refraction": inside,
    }
    focused, defocused = (c["operands"] for c in merit_report(lens)["configurations"])
    for operands in (focused, defocused):
        got = {o["kind"]: o["value"] for o in operands if o["kind"] in want}
        assert got == pytest.approx(want, rel=1e-9, abs=1e-15)
        assert [o["weight"] for o in operands[:8]] == [1, 2, 3, 4, 5, 6, 7, 8]
    # the plate's spherical aberration is some 1e-3 waves
    got = {o["kind"]: o["value"] for o in focused[8:]}
    assert got == pytest.approx(
        dict.fromkeys(("mtf_tangential", "mtf_sagittal", "mtf_average"), mtf), abs=1e-4
    )
    (z4,) = defocused[8:]
    w020 = dz * (1 - math.cos(u_d)) / D_LINE
    assert (z4["kind"], z4["term"]) == ("zernike", 4)
    assert z4["value"] == pytest.approx(w020 / (2 * math.sqrt(3)), rel=0.01)
    # constraints: the edge ray of the last field (no field given), the MTF of every wavelength, a term
    height, average, z11, *_ = evaluate_constraints(lens)
    assert height["value"] == pytest.approx(f * math.tan(math.radians(5)), rel=0.01)
    # At 656 nm the lens focuses behind the image: W020 waves of defocus,
    # whose OTF is the integral over the overlap of two pupils (Hopkins).
    # The image is at the reduced distance r from the pupil; the MTF's
    # frequencies scale with sin U' of the marginal ray.
    r = f - t / n_d + t / n_c
    w020_c = h**2 / 2 * (1 / r - 1 / f_c) / 656.2725e-9
    shift = 40e3 * 656.2725e-9 / (2 * math.sin(u))
    y, x = np.meshgrid(*2 * [(np.arange(2000) + 0.5) / 1000 - 1])
    overlap = (x**2 + (y + shift) ** 2 <= 1) & (x**2 + (y - shift) ** 2 <= 1)
    otf_c = (overlap * np.cos(2 * np.pi * w020_c * 4 * shift * y)).sum() * 1e-6 / np.pi
    assert average["value"] == pytest.approx((mtf + otf_c) / 2, abs=2e-4)
    assert average["satisfied"] is False
    assert abs(z11["value"]) < 1e-3


def test_format_3_tilted_surfaces():
    """What format 3 added keeps its meaning. A beam along z meets a fold
    mirror, tilted by 30 degrees about x, 40 mm behind the stop; the axis
    follows its reflection for 30 mm to a paraboloid of f = 50 mm, moved off
    the axis by 12 mm, to which the axis returns. The rays meet in the focus
    of the moved paraboloid: 12 mm off the axis in the image plane, f from it."""
    lens = P.loads((FILES / "v3-tilted-surfaces.json").read_text())
    a, f, e = math.radians(30), 0.05, 0.012
    normal = np.array([0.0, -math.sin(a), math.cos(a)])
    z = np.array([0.0, 0.0, 1.0])
    onward = z - 2 * (z @ normal) * normal  # where the light goes
    side = np.array([0.0, math.cos(2 * a), math.sin(2 * a)])  # y of the bent axis
    vertex = 0.04 * z + 0.03 * onward
    focus = vertex - f * onward + e * side
    system = configuration_system(lens, 0)
    seq = build_sequence(system)
    np.testing.assert_allclose(seq.surfaces[-1].origin, vertex + e * side, atol=1e-15)
    np.testing.assert_allclose(seq.image_origin, vertex - f * onward, atol=1e-15)
    x = np.array([0.0, 0.7, -0.4, 0.0, 0.5])
    y = np.array([0.0, 0.0, 0.8, -0.9, 0.5])
    rays, _, _ = trace_field_rays(system, 0.0, 0.0, x, y)
    np.testing.assert_allclose(rays.image, np.tile(focus, (5, 1)), atol=1e-15)


def test_format_3_wide_fields():
    """What format 3 added keeps its meaning. ``polar_angle``: hypot(x, y) off
    the axis, towards (x, y). A mirror ball of radius R is seen through a
    pinhole D before it: the chief ray meets it where the normal is at a to the
    axis and leaves at b, tan b = R sin a / (D + R (1 - cos a)), so the field
    is at 2 a + b and its image L tan b from the axis, L behind the pinhole."""
    lens = P.loads((FILES / "v3-wide-fields.json").read_text())
    assert lens.field_type == "polar_angle"
    R, D, L = 0.02, 0.06, 0.02
    rows = field_summary(to_system(lens))["fields"]
    for f, row in zip(lens.fields, rows, strict=True):
        low, high = 0.0, math.pi / 2
        for _ in range(80):
            a = (low + high) / 2
            b = math.atan2(R * math.sin(a), D + R * (1 - math.cos(a)))
            low, high = (a, high) if 2 * a + b < math.hypot(f.x, f.y) else (low, a)
        size = math.hypot(f.x, f.y) or 1.0
        image = [L * math.tan(b) * f.x / size, L * math.tan(b) * f.y / size]
        np.testing.assert_allclose(row["chief_ray"], image, atol=1e-11)


@pytest.mark.parametrize("version", [1, 2])
def test_tilts_that_did_nothing_before_format_3(version):
    """Only a coordinate break used its tilts and decenters: one left on
    another surface, as by a change of its type, still does nothing."""
    doc = json.loads((FILES / f"v{version}.json").read_text())
    plain = P.upgrade(doc)["lens"]
    moved = {"decenter_y": 1e-3, "tilt_x": 0.1, "break_order": "tilt_then_decenter"}
    doc["lens"]["surfaces"][0].update(moved)
    doc["lens"]["surfaces"].append(
        {"surface_type": "coordinate_break", "thickness": 0.0, **moved}
    )
    upgraded = LensData.model_validate(P.upgrade(doc)["lens"])
    assert upgraded.surfaces[0] == LensData.model_validate(plain).surfaces[0]
    assert upgraded.surfaces[-1].tilt_x == 0.1
    assert upgraded.surfaces[-1].decenter_y == 1e-3
    assert upgraded.surfaces[-1].break_order == "tilt_then_decenter"


def test_format_3_python_targets(tmp_path, monkeypatch):
    """The code comes back as text, runs only once approved, and keeps its
    meaning: a ray at height h that meets a spherical mirror of radius R
    crosses the axis at R (1 - 1 / (2 cos t)) from it, sin t = h / R."""
    monkeypatch.setenv("KESTROVA_DATA_DIR", str(tmp_path))
    lens = P.loads((FILES / "v3-python-targets.json").read_text())
    assert [t.name for t in lens.python_targets] == ["edge ray crossing", "length"]
    with pytest.raises(TargetNotRun):
        merit_report(lens)
    for target in lens.python_targets:
        approve(target.code)
    (crossing,) = merit_report(lens)["configurations"][0]["operands"]
    f = 0.2 * (1 - 1 / (2 * math.sqrt(1 - 0.25**2)))
    # in um, along +z; light goes to -z after the mirror, and stops 100 mm away
    assert crossing["value"] == pytest.approx((0.1 - f) * 1e6, rel=1e-9)
    (length,) = evaluate_constraints(lens)
    assert length["value"] == pytest.approx(100) and not length["satisfied"]


def test_upgrades_cover_every_step():
    assert sorted(P._UPGRADES) == list(range(P.FORMAT_VERSION))


def test_committed_schema_matches_the_lens_model():
    """A change to the lens model must bump the format version (see
    optics/io/project.py), so older Kestrova never reads a newer project
    with parts silently dropped."""
    path = P.schema_path()
    assert path.exists(), f"Missing {path.name}: run python -m optics.io.project"
    committed = json.loads(path.read_text())
    assert committed == P.schema(), (
        "The lens model's schema changed. Bump FORMAT_VERSION, add an upgrade "
        "to _UPGRADES, run python -m optics.io.project to commit the new "
        "schema, and add tests/project_files/v<N>.json"
    )


def test_newer_version_is_refused():
    doc = P.to_document(geiser())
    doc["format_version"] = P.FORMAT_VERSION + 1
    with pytest.raises(ValueError, match="newer Kestrova"):
        P.loads(json.dumps(doc))


@pytest.mark.parametrize(
    "doc, message",
    [
        ({"format": "something-else", "format_version": 1}, "Not a Kestrova project"),
        ({"format": "kestrova-project"}, "invalid format_version"),
        (
            {"format": "kestrova-project", "format_version": "1"},
            "invalid format_version",
        ),
        ([1, 2], "JSON object"),
    ],
)
def test_bad_documents(doc, message):
    with pytest.raises(ValueError, match=message):
        P.loads(json.dumps(doc))


def test_saved_projects_are_versioned(tmp_path, monkeypatch):
    """The API stores the versioned document, returns the lens as before,
    and opens projects stored before versioning."""
    import persistence
    from api import main
    from optics.systems import create_default_system

    db = tmp_path / "projects.db"
    for name in ("save_system", "get_system", "list_systems", "delete_system"):
        original = getattr(persistence, name)
        monkeypatch.setattr(
            main,
            f"db_{name}",
            lambda *a, _f=original, **k: _f(*a, db_path=db, **k),
        )
    client = TestClient(main.app)
    lens = geiser()
    system = create_default_system()

    saved = client.post(
        "/api/systems",
        json={
            "name": "p",
            "system": system.model_dump(mode="json"),
            "lens": lens.model_dump(mode="json"),
        },
    )
    assert saved.status_code == 200
    stored = json.loads(persistence.get_system(saved.json()["id"], db)["lens_json"])
    assert stored["format_version"] == P.FORMAT_VERSION

    loaded = client.get(f"/api/systems/{saved.json()['id']}").json()
    assert LensData.model_validate_json(loaded["lens_json"]) == lens

    # a project stored before versioning: bare lens JSON
    old_id = persistence.save_system(
        "old", system.model_dump_json(), db, lens_json=lens.model_dump_json()
    )
    old = client.get(f"/api/systems/{old_id}").json()
    assert LensData.model_validate_json(old["lens_json"]) == lens
