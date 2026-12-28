"""
The AI assistant on the lens: commands, engine, parser and endpoints.

Edits are checked on the lens rows themselves, and optical results
against the thick-lens (lensmaker) equation, not against the engine.
"""

import math

import pytest
from fastapi.testclient import TestClient

from ai import lens_commands as C
from ai.lens_engine import canonical_material, execute_lens_command, lens_context
from ai.lens_parser import LensCommandParser, LensLLMProvider
from api.main import app
from optics.lens_data import Constraint, LensData, LensSurface, Operand, Pickup
from optics.materials import refractive_index
from optics.reference_lenses import get_reference

WL = 587.56e-9


def singlet(r1=0.1, r2=-0.1, t=0.005, glass="N-BK7") -> LensData:
    return LensData(
        surfaces=[
            LensSurface(
                radius=r1, thickness=t, material=glass, semi_diameter=0.01, is_stop=True
            ),
            LensSurface(radius=r2, thickness=0.09, semi_diameter=0.01),
        ],
        object_distance=None,
        field_angle=math.radians(1.0),
        wavelengths=[WL],
        analysis_settings={"wavelength": WL},
    )


def lensmaker(r1, r2, t, glass="N-BK7") -> float:
    n = refractive_index(glass, WL)
    power = (n - 1) * (1 / r1 - 1 / r2 + (n - 1) * t / (n * r1 * r2))
    return 1 / power


def run(lens, command):
    return execute_lens_command(lens, command)


# -- footprint ----------------------------------------------------------------


def test_footprint_reports_beam_size_and_lost_rays():
    lens = singlet()
    out = run(lens, C.FootprintCommand(surface=0))
    assert not out["changed"] and out["warnings"] == []
    # the stop is the first surface: the beam fills it
    assert out["result"]["max_radius"] == pytest.approx(0.01, rel=1e-3)
    assert "10 mm" in out["message"] and "Every ray" in out["message"]
    lens.surfaces[1].semi_diameter = 0.005
    out = run(lens, C.FootprintCommand(surface=1))
    assert "Every ray" not in out["message"]
    assert out["warnings"] and "at surface 1 (blocked)" in out["warnings"][0]
    with pytest.raises(ValueError, match="no surface 5"):
        run(lens, C.FootprintCommand(surface=5))


# -- huygens ------------------------------------------------------------------


def test_huygens_reports_strehl_and_mtf():
    lens = singlet()
    lens.entrance_pupil_diameter = 0.002
    out = run(lens, C.HuygensCommand(field=0, frequency=20.0))
    assert not out["changed"] and out["warnings"] == []
    (row,) = out["result"]["fields"]
    assert row["frequency_cyc_per_mm"] == 20.0
    assert 0 < row["mtf_tangential"] < 1 and 0 < row["peak_strehl"] <= 1
    assert row["difference_from_pupil_method"] < 0.01
    assert "20 cycles/mm" in out["message"] and "Huygens" in out["message"]
    every = run(lens, C.HuygensCommand())
    assert len(every["result"]["fields"]) > 1
    with pytest.raises(ValueError, match="no field 10"):
        run(lens, C.HuygensCommand(field=9))
    # far too wide an image: said in words, not an empty answer
    lens.entrance_pupil_diameter = 0.03
    lens.surfaces[-1].thickness *= 0.5
    with pytest.raises(ValueError, match="too wide"):
        run(lens, C.HuygensCommand(field=0))


# -- edits -------------------------------------------------------------------


def test_set_parameter_changes_the_row_and_the_focal_length():
    out = run(singlet(), C.SetParameterCommand(surface=1, parameter="radius", value=-0.2))
    assert out["changed"]
    assert out["lens"].surfaces[1].radius == -0.2
    fo = run(out["lens"], C.AnalyzeCommand())["result"]
    assert fo["efl"] == pytest.approx(lensmaker(0.1, -0.2, 0.005), rel=1e-9)
    assert "radius to -200 mm" in out["message"]


def test_analyze_does_not_change_the_lens_and_matches_the_lensmaker_equation():
    lens = singlet()
    out = run(lens, C.AnalyzeCommand())
    assert not out["changed"]
    assert out["lens"] is lens
    assert out["result"]["efl"] == pytest.approx(lensmaker(0.1, -0.1, 0.005), rel=1e-9)
    assert out["result"]["spot_rms"] > 0
    assert out["message"].startswith("Analysis: EFL")


def test_set_material_uses_the_catalog_spelling():
    out = run(singlet(), C.SetMaterialCommand(surface=0, material="n-sf5"))
    assert out["lens"].surfaces[0].material == "N-SF5"
    assert canonical_material("Air") is None
    assert canonical_material("mirror") == "MIRROR"
    with pytest.raises(ValueError, match="Unknown material"):
        canonical_material("unobtainium")


def test_a_fold_mirror_in_three_commands():
    lens = singlet()
    for command in (
        C.SetMaterialCommand(surface=1, material="mirror"),
        C.SetParameterCommand(surface=1, parameter="tilt_x", value=math.radians(45)),
        C.SetAxisCommand(surface=1, axis="bend"),
    ):
        lens = run(lens, command)["lens"]
    assert (lens.surfaces[1].tilt_x, lens.surfaces[1].axis_after) == (math.radians(45), "bend")
    out = run(lens, C.SetMaterialCommand(surface=1, material=None))
    assert out["lens"].surfaces[1].axis_after == "return"
    assert "no longer bends" in out["message"]
    with pytest.raises(ValueError, match="not a mirror"):
        run(lens, C.SetAxisCommand(surface=0, axis="bend"))


def test_insert_and_delete_keep_pickups_constraints_and_zoom_rows_aligned():
    lens = get_reference("geiser-triplet").build()
    # surface 4 picks up surface 0's radius; a constraint and a zoom row
    # point at surface 3
    lens.surfaces[4].pickups = {"radius": Pickup(source=0, scale=-1.0)}
    lens = LensData.model_validate(
        {
            **lens.model_dump(),
            "constraints": [{"kind": "center_thickness", "surface": 3, "target": 0.006}],
            "merit": {"operands": [{"kind": "ray_y", "surface": 3}, {"kind": "ray_y"}]},
            "configuration_names": ["a", "b"],
            "zoom": [{"surface": 3, "parameter": "thickness", "values": [0.006, 0.007]}],
        }
    )
    ins = run(lens, C.InsertSurfaceCommand(index=1, thickness=0.001))["lens"]
    assert len(ins.surfaces) == len(lens.surfaces) + 1
    assert ins.surfaces[5].pickups["radius"].source == 0
    assert ins.constraints[0].surface == 4
    assert [o.surface for o in ins.merit.operands] == [4, None]
    assert ins.zoom[0].surface == 4

    back = run(ins, C.DeleteSurfaceCommand(surface=1))["lens"]
    assert back.surfaces[4].pickups["radius"].source == 0
    assert back.constraints[0].surface == 3
    assert [o.surface for o in back.merit.operands] == [3, None]
    assert back.zoom[0].surface == 3

    # deleting a pickup's source drops the pickup, keeping the value
    gone = run(lens, C.DeleteSurfaceCommand(surface=0))["lens"]
    assert gone.surfaces[3].pickups == {}


def test_the_stop_cannot_be_deleted():
    with pytest.raises(ValueError, match="aperture stop"):
        run(singlet(), C.DeleteSurfaceCommand(surface=0))


def test_vary_and_freeze():
    lens = run(singlet(), C.VaryCommand(surface=1, parameter="radius"))["lens"]
    assert lens.surfaces[1].variables == ["radius"]
    lens = run(lens, C.VaryCommand(surface=1, parameter="radius", on=False))["lens"]
    assert lens.surfaces[1].variables == []


def test_set_system():
    out = run(
        singlet(),
        C.SetSystemCommand(
            entrance_pupil_diameter=0.008, field_angle=math.radians(3), wavelengths=[5.5e-7]
        ),
    )
    lens = out["lens"]
    assert lens.entrance_pupil_diameter == 0.008
    assert lens.field_angle == pytest.approx(math.radians(3))
    assert lens.wavelengths == [5.5e-7]
    finite = run(singlet(), C.SetSystemCommand(object_distance=0.5))["lens"]
    assert finite.object_distance == 0.5
    inf = run(finite, C.SetSystemCommand(object_at_infinity=True))["lens"]
    assert inf.object_distance is None
    with pytest.raises(ValueError, match="at least one"):
        run(singlet(), C.SetSystemCommand())


@pytest.mark.parametrize(
    "command,match",
    [
        (C.SetParameterCommand(surface=9, parameter="radius", value=1), "no surface 9"),
        (C.SetParameterCommand(surface=0, parameter="focal_length", value=1), "no parameter"),
        (C.OptimizeCommand(), "No variables"),
    ],
)
def test_bad_commands_say_why(command, match):
    with pytest.raises(ValueError, match=match):
        run(singlet(), command)


def test_optimize_holds_the_focal_length_constraint():
    # vary the rear radius, hold f = 80 mm: the lensmaker equation gives R2
    target = 0.08
    out = run(
        singlet(),
        C.OptimizeCommand(
            variables=[C.VariableRef(surface=1, parameter="radius")],
            constraints=[Constraint(kind="efl", target=target)],
        ),
    )
    lens = out["lens"]
    assert out["changed"]
    r2 = lens.surfaces[1].radius
    assert lensmaker(0.1, r2, 0.005) == pytest.approx(target, rel=1e-7)
    assert "Optimized 1 variable(s)" in out["message"]


@pytest.mark.parametrize("m", [-3.0, -0.25, 0.5, 5.0])
def test_design_meets_the_magnification_by_the_thin_lens_equation(m):
    out = run(singlet(), C.DesignCommand(magnification=m, aperture_diameter=0.008))
    lens = out["lens"]
    assert out["changed"]
    # thin-lens equation on the layout, lens by lens (object distances
    # positive in front, images positive behind)
    u, total = lens.object_distance, 1.0
    for i, s in enumerate(lens.surfaces):
        v = 1 / (1 / s.focal_length - 1 / u)
        total *= -v / u
        if i + 1 < len(lens.surfaces):
            u = s.thickness - v
    assert total == pytest.approx(m, rel=1e-12)
    assert lens.surfaces[-1].thickness == pytest.approx(v, rel=1e-12)  # in focus
    assert out["result"]["magnification"] == pytest.approx(m, rel=1e-9)
    assert lens.entrance_pupil_diameter == 0.008


def test_design_rejects_zero_magnification():
    with pytest.raises(ValueError, match="non-zero"):
        run(singlet(), C.DesignCommand(magnification=0.0))


def test_explain_and_diagnose_are_read_only():
    lens = singlet()
    for command in (C.ExplainCommand(), C.DiagnoseCommand()):
        out = run(lens, command)
        assert not out["changed"] and out["lens"] is lens
        assert out["message"]


# -- parser ------------------------------------------------------------------


@pytest.fixture
def ctx():
    lens = get_reference("geiser-triplet").build()
    c = lens_context(lens)
    c["labels"][2] = "L2 front"
    return c


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("analyze the system", {"action": "analyze"}),
        ("show the footprint on surface 3", {"action": "footprint", "surface": 3}),
        ("footprints of all fields at the stop", {"action": "footprint", "surface": 2}),
        ("beam footprint at L2 front", {"action": "footprint", "surface": 2}),
        ("footprint on the image", {"action": "footprint", "surface": 6}),
        ("huygens MTF of field 1 at 50 lp/mm", {"action": "huygens", "field": 0, "frequency": 50.0}),
        ("show the Huygens PSF", {"action": "huygens"}),
        (
            "Set thickness of surface 2 to 5 mm",
            {"action": "set_parameter", "surface": 2, "parameter": "thickness", "value": 0.005},
        ),
        (
            "set the radius of surface 1 to -50",  # millimetres by default
            {"action": "set_parameter", "surface": 1, "parameter": "radius", "value": -0.05},
        ),
        (
            "change s4 thickness to 0.3 cm",
            {"action": "set_parameter", "surface": 4, "parameter": "thickness", "value": 0.003},
        ),
        (
            "set surface 3 conic to -1",
            {"action": "set_parameter", "surface": 3, "parameter": "conic", "value": -1.0},
        ),
        (
            "set the a4 of surface 2 to 1e-5",
            {"action": "set_parameter", "surface": 2, "parameter": "asphere_4", "value": 1e-5},
        ),
        (
            "set L2 front radius to 30 mm",
            {"action": "set_parameter", "surface": 2, "parameter": "radius", "value": 0.03},
        ),
        ("set the glass of surface 0 to N-SF5", {"action": "set_material", "surface": 0, "material": "N-SF5"}),
        ("make surface 3 a mirror", {"action": "set_material", "surface": 3, "material": "mirror"}),
        ("bend the axis at surface 3", {"action": "set_axis", "surface": 3, "axis": "bend"}),
        ("return the optical axis after the stop", {"action": "set_axis", "surface": 2, "axis": "return"}),
        (
            "set the tilt z of surface 3 to 90 deg",
            {"action": "set_parameter", "surface": 3, "parameter": "tilt_z", "value": math.pi / 2},
        ),
        ("vary radius of surface 1", {"action": "vary", "surface": 1, "parameter": "radius", "on": True}),
        (
            "make the thickness of the stop variable",
            {"action": "vary", "surface": 2, "parameter": "thickness", "on": True},
        ),
        ("freeze radius of surface 1", {"action": "vary", "surface": 1, "parameter": "radius", "on": False}),
        ("insert a surface after surface 2 with thickness 1 mm", {"action": "insert_surface", "index": 3, "thickness": 0.001}),
        ("remove the last surface", {"action": "delete_surface", "surface": 5}),
        ("set object at infinity", {"action": "set_system", "object_at_infinity": True}),
        ("set object distance to 200 mm", {"action": "set_system", "object_distance": 0.2}),
        ("set entrance pupil diameter to 12.5 mm", {"action": "set_system", "entrance_pupil_diameter": 0.0125}),
        ("set the f-number to 4", {"action": "set_system", "image_f_number": 4.0}),
        ("set aperture to f/2.8", {"action": "set_system", "image_f_number": 2.8}),
        ("set working f/# to 5.6", {"action": "set_system", "working_f_number": 5.6}),
        ("set object NA to 0.1", {"action": "set_system", "object_na": 0.1}),
        ("set image space NA = 0.25", {"action": "set_system", "image_na": 0.25}),
        ("set wavelengths to 486, 588 and 656 nm", {"action": "set_system", "wavelengths": [4.86e-7, 5.88e-7, 6.56e-7]}),
        ("explain", {"action": "explain"}),
        ("what's wrong with it", {"action": "diagnose"}),
    ],
)
def test_parser(prompt, expected, ctx):
    (command,) = LensCommandParser().parse(prompt, ctx)
    got = command.model_dump()
    for key, value in expected.items():
        if isinstance(value, float):
            assert got[key] == pytest.approx(value)
        elif isinstance(value, list):
            assert got[key] == pytest.approx(value)
        else:
            assert got[key] == value


def test_parser_reads_angles_in_degrees(ctx):
    (c,) = LensCommandParser().parse("set field angle to 10 deg", ctx)
    assert c.field_angle == pytest.approx(math.radians(10))
    (c,) = LensCommandParser().parse("set tilt x of surface 2 to 0.5", ctx)
    assert c.value == pytest.approx(math.radians(0.5))


def test_optimize_takes_weighted_targets_and_limits():
    lens = singlet()
    out = run(
        lens,
        C.OptimizeCommand(
            variables=[C.VariableRef(surface=1, parameter="radius")],
            constraints=[Constraint(kind="ray_y", pupil_y=1.0, field=0, maximum=1e-4)],
            targets=[Operand(kind="zernike", term=4, field=0, weight=1e-3)],
        ),
    )
    (operand,) = out["lens"].merit.operands
    assert (operand.kind, operand.term, operand.weight) == ("zernike", 4, 1e-3)
    assert out["result"]["constraints"][0]["satisfied"]
    assert lens.merit.operands == [] and lens.constraints == []


def test_parser_reads_an_mtf_limit(ctx):
    parse = LensCommandParser().parse
    (c,) = parse("optimize with efl 50 mm and tangential mtf above 0.4 at 40 lp/mm", ctx)
    assert [(k.kind, k.target, k.minimum, k.frequency) for k in c.constraints] == [
        ("efl", 0.05, None, None),
        ("mtf_tangential", None, 0.4, 40.0),
    ]
    (c,) = parse("optimize holding mtf 0.3 at 25 cycles per mm", ctx)
    assert [(k.kind, k.minimum) for k in c.constraints] == [("mtf_average", 0.3)]


def test_parser_reads_optimize_variables_and_constraints(ctx):
    (c,) = LensCommandParser().parse(
        "optimize radius of surface 0 and radius of surface 5 holding "
        "focal length 50 mm at f/4",
        ctx,
    )
    assert [(v.surface, v.parameter) for v in c.variables] == [(0, "radius"), (5, "radius")]
    assert [(k.kind, k.target) for k in c.constraints] == [
        ("efl", pytest.approx(0.05)),
        ("working_f_number", 4.0),
    ]


def test_parser_explains_what_it_understands(ctx):
    with pytest.raises(ValueError, match="Try for example"):
        LensCommandParser().parse("move lens_1 to 150mm", ctx)
    with pytest.raises(ValueError):
        LensLLMProvider(use_ollama=False).interpret("make it better", ctx)


# -- endpoints ---------------------------------------------------------------


def test_interpret_and_command_endpoints_round_trip():
    client = TestClient(app)
    lens = singlet().model_dump(mode="json")
    r = client.post(
        "/api/ai/interpret", json={"lens": lens, "prompt": "set radius of surface 1 to -200 mm"}
    )
    assert r.status_code == 200, r.text
    (command,) = r.json()["commands"]
    r = client.post("/api/ai/command", json={"lens": lens, "command": command})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["changed"] is True
    assert body["lens"]["surfaces"][1]["radius"] == pytest.approx(-0.2)
    assert body["system"]["components"]

    r = client.post("/api/ai/command", json={"lens": lens, "command": {"action": "analyze"}})
    assert r.status_code == 200
    assert r.json()["changed"] is False
    assert r.json()["result"]["efl"] == pytest.approx(lensmaker(0.1, -0.1, 0.005), rel=1e-9)


def test_endpoints_report_bad_requests():
    client = TestClient(app)
    lens = singlet().model_dump(mode="json")
    r = client.post("/api/ai/interpret", json={"lens": lens, "prompt": "do a barrel roll"})
    assert r.status_code == 400 and "Try for example" in r.json()["detail"]
    r = client.post(
        "/api/ai/command",
        json={"lens": lens, "command": {"action": "delete_surface", "surface": 0}},
    )
    assert r.status_code == 400 and "stop" in r.json()["detail"]
