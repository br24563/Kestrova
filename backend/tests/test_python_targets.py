"""
Merit targets written in Python (optics/python_targets.py).

Two things are tested: what a target computes, and that its code runs only
once the user has approved exactly that code on this computer.

Values are checked against the built-in targets, which must be repeated to
the last bit, and against a closed form: a ray at height h that meets a
concave spherical mirror of radius R crosses the axis at a distance
R (1 - 1 / (2 cos t)) from its vertex, sin t = h / R.

Consent is checked with code that leaves a file behind when it runs.
"""

import json
import math
import platform
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import kestrova as ks
from ai.lens_commands import OptimizeCommand
from api.main import app
from optics import lens_data as ld
from optics import python_targets as pt
from optics.glass_expert import substitute_glasses
from optics.global_lens import global_optimize
from optics.io import project
from optics.lens_data import (
    Constraint,
    LensData,
    LensSurface,
    MeritSpec,
    Operand,
    PythonTarget,
    ZoomRow,
    optimize,
    resolve,
)
from optics.lens_optimize import evaluate_constraints, merit_report
from optics.models import AnalysisSettings, FieldPoint
from optics.reference_lenses import SASIAN_TRIPLET
from optics.targets import LensState, target_value

client = TestClient(app)


@pytest.fixture(autouse=True)
def data_folder(tmp_path, monkeypatch) -> Path:
    """An empty data folder, so nothing is approved."""
    monkeypatch.setenv("KESTROVA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("KESTROVA_DISABLE_SCRIPTING", raising=False)
    return tmp_path / "data"


def returning(expression: str) -> str:
    return f"def target(lens):\n    return {expression}\n"


def triplet() -> LensData:
    """A real lens with an operand's worth of freedom."""
    lens = SASIAN_TRIPLET.build()
    lens.surfaces[0].variables = ["radius"]
    lens.surfaces[-1].variables = ["thickness"]
    return lens


def with_code(code: str, lens=None, name="mine", approve=True, **operand) -> LensData:
    """A lens whose merit has one operand, on a Python target."""
    lens = (lens or triplet()).model_copy(deep=True)
    lens.python_targets = [PythonTarget(name=name, code=code)]
    lens.merit.operands = [Operand(kind="python", function=name, **operand)]
    if approve:
        pt.approve(code)
    return LensData.model_validate(lens.model_dump())


def value(code: str, lens=None, configuration=0) -> float:
    lens = with_code(code, lens)
    return target_value(lens.merit.operands[0], lens, configuration)


# -- what a target computes ---------------------------------------------------

BUILT_IN = [
    {"kind": "efl"},
    {"kind": "total_track"},
    {"kind": "center_thickness", "surface": 0},
    {"kind": "edge_thickness", "surface": 0},
    {"kind": "distortion"},
    {"kind": "spot_rms", "field": 1},
    {"kind": "wavefront_rms", "field": 0},
    {"kind": "seidel_S1"},
    {"kind": "ray_y", "surface": 2, "pupil_y": 0.7, "wavelength": 0},
    {"kind": "ray_incidence", "surface": 1, "pupil_x": -0.5, "field": 1},
    {"kind": "mtf_tangential", "frequency": 30.0, "field": 1},
    {"kind": "zernike", "term": 11, "field": 0},
]


class TestValues:
    @pytest.mark.parametrize("where", BUILT_IN, ids=lambda w: w["kind"])
    def test_repeats_a_built_in_target(self, where):
        kind, rest = where["kind"], {k: v for k, v in where.items() if k != "kind"}
        got = value(returning(f"lens.value({kind!r}, **{rest!r})"))
        assert got == target_value(Operand(**where), triplet())

    @pytest.mark.parametrize("as_constraint", [False, True])
    def test_optimizes_to_the_same_lens_as_a_built_in_target(self, as_constraint):
        def run(target: dict, python=()):
            lens = triplet()
            lens.python_targets = list(python)
            if as_constraint:
                lens.constraints = [Constraint(maximum=0.0104, **target)]
            else:
                lens.merit.operands = [Operand(target=0.0104, weight=3.0, **target)]
            lens = LensData.model_validate(lens.model_dump())
            return optimize(lens, max_evaluations=40)

        code = returning("lens.ray(field=1, pupil_y=1, surface=1).y * 1.0")
        pt.approve(code)
        builtin = run({"kind": "ray_y", "field": 1, "pupil_y": 1.0, "surface": 1})
        mine = run(
            {"kind": "python", "function": "edge"},
            [PythonTarget(name="edge", code=code)],
        )
        assert mine["variables"] == builtin["variables"]
        assert mine["merit_after"] == builtin["merit_after"]
        assert mine["evaluations"] == builtin["evaluations"] > 10
        assert mine["merit_after"] != mine["merit_before"]

    CROSSING = (
        "def target(lens):\n"
        "    ray = lens.ray(field=0, pupil_y=1)\n"
        "    return ray.y * ray.dir_z / ray.dir_y  # image to crossing, along z\n"
    )

    @staticmethod
    def mirror(distance: float) -> LensData:
        return LensData(
            surfaces=[
                LensSurface(
                    radius=-0.2,
                    thickness=-distance,
                    material="MIRROR",
                    semi_diameter=0.05,
                    is_stop=True,
                    variables=["thickness"],
                )
            ],
            fields=[FieldPoint(y=0.0)],
            field_type="angle",
            analysis_settings=AnalysisSettings(wavelength=550e-9),
        )

    def test_a_closed_form(self):
        # h = 50 mm, R = 200 mm
        crossing = 0.2 * (1 - 1 / (2 * math.sqrt(1 - 0.25**2)))
        got = value(self.CROSSING, self.mirror(0.1))
        assert abs(got) == pytest.approx(0.1 - crossing, rel=1e-11)
        lens = with_code(self.CROSSING, self.mirror(0.1))
        lens.merit = MeritSpec(image_weight=0, operands=lens.merit.operands)
        best = optimize(lens)
        assert best["lens"].surfaces[0].thickness == pytest.approx(-crossing, rel=1e-9)

    def test_minimum_and_maximum(self):
        code = returning("lens.efl * 1000")
        lens = with_code(code)
        efl = lens_efl = target_value(Operand(kind="efl"), lens) * 1000
        lens.merit.operands = []
        for limits, bound in (
            ({"minimum": efl * 1.01}, efl * 1.01),
            ({"maximum": efl * 0.99}, efl * 0.99),
        ):
            lens.constraints = [Constraint(kind="python", function="mine", **limits)]
            lens = LensData.model_validate(lens.model_dump())
            r = optimize(lens, max_evaluations=60)
            (row,) = r["constraints"]
            assert r["success"] and row["value"] == pytest.approx(bound, rel=1e-6)
            assert lens_efl != row["value"]

    def test_each_zoom_configuration(self):
        lens = triplet()
        t = lens.surfaces[-1].thickness
        lens.surfaces[-1].variables = []
        lens.surfaces[-1].solves = {}
        lens.configuration_names = ["a", "b"]
        last = len(lens.surfaces) - 1
        lens.zoom = [ZoomRow(surface=last, parameter="thickness", values=[t, 2 * t])]
        code = returning(
            f"10 * lens.configuration + lens.get({last}, 'thickness') / {t!r}"
        )
        lens = with_code(code, lens)
        want = [pytest.approx(1), pytest.approx(12)]
        report = merit_report(lens)["configurations"]
        assert [c["operands"][0]["value"] for c in report] == want
        assert [target_value(lens.merit.operands[0], lens, k) for k in (0, 1)] == want
        lens.constraints = [Constraint(kind="python", function="mine", target=12)]
        rows = evaluate_constraints(lens)
        assert [r["satisfied"] for r in rows] == [False, True]
        assert optimize(lens, max_evaluations=6)["evaluations"] > 1

    def test_the_view_of_the_lens(self):
        lens = resolve(triplet())
        state = LensState(lens)
        checks = {
            "lens.first_order()['f_number']": state.first_order.f_number,
            "lens.f_number": state.first_order.f_number,
            "lens.bfl": state.first_order.bfl,
            "lens.wavelengths[0]": lens.wavelengths[0],
            "lens.num_fields": len(lens.fields),
            "len(lens)": len(lens.surfaces),
            "lens.get(0, 'curvature')": 1 / lens.surfaces[0].radius,
            "lens.get(0, 'semi_diameter')": lens.surfaces[0].semi_diameter,
            f"float(lens.material(0) == {lens.surfaces[0].material!r})": 1.0,
            "lens.spot_rms(1)": state.value(Operand(kind="spot_rms", field=1)),
            "lens.wavefront_rms()": state.value(Operand(kind="wavefront_rms")),
            "np.hypot(3, 4) + math.sqrt(4)": 7.0,
        }
        for expression, want in checks.items():
            assert value(returning(expression), lens) == pytest.approx(want, rel=1e-9)

    def test_runs_in_the_parallel_global_search(self):
        lens = with_code(returning("lens.efl"), target=0.1, weight=0.01)
        one = global_optimize(lens, starts=1, max_evaluations=15)
        two = global_optimize(lens, starts=1, max_evaluations=15, workers=2)
        assert one["solutions"][0]["variables"] == two["solutions"][0]["variables"]

    def test_each_evaluation_starts_afresh(self):
        code = (
            "seen = []\ndef target(lens):\n    seen.append(1)\n    return len(seen)\n"
        )
        lens = with_code(code)
        op = lens.merit.operands[0]
        assert [target_value(op, lens) for _ in range(3)] == [1, 1, 1]


# -- mistakes in the code -----------------------------------------------------


class TestErrors:
    @pytest.mark.parametrize(
        "code, line, message",
        [
            ("def target(lens):\n    x = 1\n    return y\n", 3, "NameError.*'y'"),
            ("x = 1 / 0\ndef target(lens):\n    return 1\n", 1, "ZeroDivisionError"),
            (returning("lens.value('spot_rms', field=9)"), 2, "Field 9 does not exist"),
            (returning("lens.value('center_thickness', surface=99)"), 2, "surface 99"),
            (returning("lens.value('edge_thickness')"), 2, "needs a surface"),
            (returning("lens.value('focal')"), 2, "no property 'focal'"),
            (returning("lens.value('efl', field=1)"), 2, "does not take a field"),
            (returning("lens.value('python', function='mine')"), 2, "another"),
            (returning("lens.get(99, 'radius')"), 2, "surface 99"),
            ("def target(lens):\n    lens.efl = 3\n    return 1\n", 2, "read-only"),
            ("def target(lens):\n    raise SystemExit\n", 2, "SystemExit"),
            ("def target(lens):\n    return target(lens)\n", 2, "RecursionError"),
        ],
    )
    def test_name_the_target_and_the_line(self, code, line, message):
        with pytest.raises(ValueError, match=f'"mine", line {line}: .*{message}'):
            value(code)

    @pytest.mark.parametrize(
        "result, message",
        [
            ("None", "returned None, not a number"),
            ("'3'", "returned a str"),
            ("1j", "returned a complex"),
            ("True", "returned a bool"),
            ("np.zeros(2)", "returned a ndarray"),
            ("float('nan')", "returned nan"),
            ("np.inf", "returned inf"),
        ],
    )
    def test_results_that_are_not_numbers(self, result, message):
        with pytest.raises(ValueError, match=f'"mine".* {message}'):
            value(returning(result))

    def test_whole_and_numpy_numbers_are_numbers(self):
        assert value(returning("3")) == 3.0
        got = value(returning("np.float32(0.5)"))
        assert got == 0.5 and type(got) is float

    def test_code_without_the_function(self):
        for code in ("x = 1\n", "target = 3\n"):
            with pytest.raises(ValueError, match=r'"mine".* define target\(lens\)'):
                value(code)

    def test_the_optimizer_names_the_operand(self):
        with pytest.raises(ValueError, match=r'Operand 1 \(python\).*"mine", line 2'):
            optimize(with_code(returning("oops")))

    def test_a_step_without_a_value_is_refused(self):
        """As for a built-in target: the starting lens needs a value, a trial
        step without one is not taken."""
        lens = triplet()
        start = lens.surfaces[-1].thickness
        code = (
            "def target(lens):\n"
            f"    t = lens.get(len(lens) - 1, 'thickness')\n"
            f"    if t > {start!r} * 1.01:\n"
            "        raise ValueError('too long')\n"
            "    return t\n"
        )
        lens.surfaces[0].variables = []
        lens = with_code(code, lens, target=2 * start, weight=100.0)
        r = optimize(lens, max_evaluations=30)
        assert start < r["lens"].surfaces[-1].thickness <= start * 1.01

    def test_a_function_that_never_returns_is_stopped(self, monkeypatch):
        monkeypatch.setattr(pt, "TIME_LIMIT", 0.3)
        code = (
            "def target(lens):\n"
            "    while True:\n"
            "        try:\n"
            "            1 + 1\n"
            "        except Exception:\n"
            "            pass\n"
        )
        lens = with_code(code)
        before = threading.active_count()
        for run in (optimize, substitute_glasses, merit_report):
            # not a ValueError: nothing goes on to the next lens and waits again
            with pytest.raises(pt.TargetNotRun, match='"mine".* 0.3 seconds'):
                run(lens)
        assert threading.active_count() == before
        # and nothing is left to strike later
        assert sum(range(10**6)) > 0

    def test_the_time_limit_does_not_touch_a_quick_function(self, monkeypatch):
        """Nor the interpreter: any call for it, even one that takes a stop
        back, leaves Python 3.11 and 3.12 slower, and 3.11 hanging under
        coverage or a debugger."""
        calls: list[int] = []
        monkeypatch.setattr(pt, "TIME_LIMIT", 5.0)
        monkeypatch.setattr(pt, "_stop_thread", calls.append)
        assert [value(returning("lens.efl")) for _ in range(20)]
        assert calls == []

    def test_a_stop_at_the_last_moment_does_not_escape(self, monkeypatch):
        """Functions that end while the stop is sent, or have ended already:
        each gives its value or is stopped, and none is stopped later."""
        send, now = pt._stop_thread, []

        def before(thread):
            now.append(1)
            time.sleep(0.002)  # it returns meanwhile
            send(thread)

        def after(thread):
            send(thread)
            now.append(1)

        def run():
            while not now:
                pass
            return "done"

        results = []
        threads = threading.active_count()
        for k in range(100):
            now.clear()
            monkeypatch.setattr(pt, "_stop_thread", (before, after)[k % 2])
            try:
                results.append(pt._within_time_limit(run, 0.001))
            except pt._Stop:
                results.append("stopped")
            for _ in range(1000):
                pass
        assert set(results) <= {"done", "stopped"}
        assert threading.active_count() == threads


# -- consent ------------------------------------------------------------------


def trap(marker: Path, extra: str = "") -> str:
    """Code that leaves a file behind however it is run."""
    return (
        f"open({str(marker)!r}, 'w').close()\n"
        f"def target(lens):{extra}\n"
        f"    open({str(marker)!r}, 'w').close()\n"
        "    return 1.0\n"
    )


@pytest.fixture
def marker(tmp_path) -> Path:
    return tmp_path / "it-ran"


def dumped(lens: LensData) -> dict:
    return lens.model_dump(mode="json")


class TestConsent:
    def test_nothing_runs_before_approval(self, marker, tmp_path, monkeypatch):
        """Every route that takes a lens, on a project with a trap in its
        operands and constraints."""
        lens = with_code(trap(marker), approve=False)
        lens.constraints = [Constraint(kind="python", function="mine", target=1)]
        body = dumped(lens)
        sent = 0
        for route in app.routes:
            if "POST" not in getattr(route, "methods", None) or set():
                continue
            fields = getattr(route.body_field, "field_info", None)
            model = getattr(fields, "annotation", None)
            names = getattr(model, "model_fields", {})
            if "lens" not in names:
                continue
            extra = {
                "/api/systems": {
                    "name": "hostile",
                    "system": ld.to_system(triplet()).model_dump(mode="json"),
                },
                "/api/lens/footprint": {"surface": 0},
                "/api/lens/export": {"format": "seq"},
                "/api/lens/environment": {"temperatures": [20.0]},
                "/api/lens/tolerance": {"trials": 100, "rings": 2},
                "/api/lens/tolerance/monte-carlo": {"trials": 1, "rings": 2},
                "/api/lens/report": {"trials": 100, "tolerances": False},
                "/api/lens/global-optimize": {"starts": 2, "max_evaluations": 10},
                "/api/ai/interpret": {"prompt": "optimize"},
                "/api/ai/command": {"command": {"action": "optimize"}},
                "/api/script/run": {"code": "print(lens.merit())"},
            }.get(route.path, {})
            if route.path == "/api/systems":
                import persistence
                from api import main

                db = tmp_path / "projects.db"
                for name in ("save_system", "get_system"):
                    original = getattr(persistence, name)
                    monkeypatch.setattr(
                        main,
                        f"db_{name}",
                        lambda *a, _f=original, **k: _f(*a, db_path=db, **k),
                    )
            r = client.post(route.path, json={"lens": body, **extra})
            assert r.status_code != 422, (route.path, r.text)
            assert not marker.exists(), route.path
            sent += 1
        assert sent > 15
        # opening the saved project
        r = client.get("/api/systems/1")
        assert "it-ran" in r.json()["lens_json"]
        assert not marker.exists()

    @pytest.mark.parametrize(
        "run",
        [
            optimize,
            substitute_glasses,
            merit_report,
            evaluate_constraints,
            lambda L: global_optimize(L, starts=1),
            lambda L: target_value(L.merit.operands[0], L),
            lambda L: ks.Lens(L).value("python", function="mine"),
        ],
    )
    def test_the_engine_refuses(self, run, marker):
        lens = with_code(trap(marker), approve=False)
        lens.constraints = [Constraint(kind="python", function="mine", target=1)]
        with pytest.raises(pt.TargetNotRun, match='"mine" was not run.*approved'):
            run(lens)
        assert not marker.exists()

    def test_approval_is_for_the_exact_code(self, marker):
        code = trap(marker)
        pt.approve(code)
        changes = [
            code + "\n",
            code.replace("1.0", "2.0"),
            code.replace("lens", "Lens"),
            " " + code,
            trap(marker, extra="  # approved"),
        ]
        for changed in changes:
            assert not pt.is_approved(changed)
            with pytest.raises(pt.TargetNotRun):
                merit_report(with_code(changed, approve=False))
        assert not marker.exists()
        merit_report(with_code(code, approve=False))
        assert marker.exists()

    def test_line_ends_are_not_a_change(self):
        code = returning("1.0")
        pt.approve(code)
        lens = with_code(code.replace("\n", "\r\n"), approve=False)
        assert lens.python_targets[0].code == code
        merit_report(lens)

    def test_withdrawing(self):
        lens = with_code(returning("1.0"))
        merit_report(lens)
        pt.withdraw(lens.python_targets[0].code)
        with pytest.raises(pt.TargetNotRun):
            merit_report(lens)
        pt.withdraw("never approved")

    def test_approval_belongs_to_this_computer(self, monkeypatch):
        """A data folder synchronised to another computer approves nothing
        there."""
        code = returning("1.0")
        pt.approve(code)
        assert pt.is_approved(code)
        monkeypatch.setattr(platform, "node", lambda: "another-computer")
        assert not pt.is_approved(code)

    def test_a_project_cannot_approve_itself(self, marker):
        code = trap(marker)
        key = pt._approval_file(code).name
        doc = project.to_document(with_code(code, approve=False))
        forged = {
            "approved": True,
            "trusted": True,
            "approvals": [key],
            "approved_targets": {key: code},
            "hash": key,
        }
        doc.update(forged)
        doc["lens"].update(forged)
        doc["lens"]["merit"].update(forged)
        doc["lens"]["python_targets"][0].update(forged)
        doc["lens"]["merit"]["operands"][0].update(forged)
        lens = project.loads(json.dumps(doc))
        with pytest.raises(pt.TargetNotRun):
            optimize(lens)
        for path in ("merit", "constraints", "optimize", "resolve"):
            client.post(f"/api/lens/{path}", json={"lens": doc["lens"], **forged})
        assert not marker.exists() and not pt.is_approved(code)
        # nor does saving it again keep the forged fields
        saved = json.loads(project.dumps(lens))["lens"]
        for part in (saved, saved["merit"], *saved["merit"]["operands"]):
            assert not set(forged) & set(part)
        assert set(saved["python_targets"][0]) == {"name", "code"}

    def test_code_in_unexpected_fields_never_runs(self, marker):
        """Approved, harmless code in front; the trap everywhere else a file
        can hold text."""
        good, bad = returning("1.0"), trap(marker)
        doc = dumped(with_code(good))
        doc["name"] = bad
        doc["configuration_names"] = [bad]
        doc["python"] = doc["target"] = doc["code"] = bad
        doc["surfaces"][0]["label"] = doc["surfaces"][0]["code"] = bad
        doc["python_targets"][0].update(source=bad, target=bad, imports=bad)
        doc["merit"]["operands"][0].update(code=bad, name=bad)
        doc["merit"]["code"] = bad
        lens = LensData.model_validate(doc)
        optimize(lens)
        merit_report(lens)
        lens.merit.kind = "wavefront"
        doc = dumped(lens)
        tolerance = {"kind": "radius", "surface": 0, "value": 1e-4, "code": bad}
        doc["merit"]["desensitize"] = {"tolerances": [tolerance]}
        client.post("/api/lens/merit", json={"lens": doc})
        assert not marker.exists()

    def test_a_second_function_of_the_same_name_is_refused(self, marker):
        doc = dumped(with_code(returning("1.0")))
        doc["python_targets"].append({"name": "mine", "code": trap(marker)})
        with pytest.raises(ValueError, match='Two Python targets are named "mine"'):
            LensData.model_validate(doc)

    @pytest.mark.parametrize(
        "hidden, line",
        [
            ("def target(lens):\n    return 1 #\u202e x\n", 2),  # right to left
            ("def target(lens):\n    a\u200b = 1\n    return 1\n", 2),  # zero width
            ("\x0cdef target(lens):\n    return 1\n", 1),  # form feed
            ("x = 1\n\x1b[2Kdef target(lens):\n    return 1\n", 2),  # terminal
            ("x = 1\u2028y = 2\n", 1),  # a line end that Python ignores
        ],
    )
    def test_code_that_does_not_show_as_it_is_cannot_be_approved(self, hidden, line):
        with pytest.raises(ValueError, match=f"[Ll]ine {line}.*does not show"):
            pt.approve(hidden)
        assert not pt.is_approved(hidden)
        # but the project opens, and says that the target was not run
        lens = with_code(hidden, approve=False)
        with pytest.raises(pt.TargetNotRun):
            merit_report(lens)

    def test_code_that_does_not_compile_is_not_approved(self):
        with pytest.raises(ValueError, match="line 2: .*SyntaxError"):
            pt.approve("def target(lens):\n    return (\n")

    def test_python_can_be_turned_off(self, monkeypatch, marker):
        lens = with_code(trap(marker))
        monkeypatch.setenv("KESTROVA_DISABLE_SCRIPTING", "1")
        with pytest.raises(pt.TargetNotRun, match="turned off"):
            merit_report(lens)
        assert not marker.exists()

    def test_only_one_place_in_the_engine_runs_code(self):
        """Whoever adds another must think about consent."""
        import re

        backend = Path(pt.__file__).parents[1]
        found = [
            path.name
            for folder in ("optics", "ai", "api", "kestrova")
            for path in (backend / folder).rglob("*.py")
            if re.search(
                r"(?<![\w.])(exec|eval|compile)\(", path.read_text(encoding="utf-8")
            )
        ]
        assert sorted(found) == ["python_targets.py", "runner.py"]


# -- the API ------------------------------------------------------------------

LOCAL = {"Origin": "http://localhost:5173", "Sec-Fetch-Site": "same-origin"}
OTHER_PAGES = [
    {"Origin": "https://example.com"},
    {"Origin": "null"},
    {"Origin": "http://localhost.example.com"},
    {"Origin": "http://evil.example.com", "Host": "evil.example.com"},  # rebinding
    {"Host": "evil.example.com"},
    # a page of another server on this computer
    {"Origin": "http://localhost:3000", "Sec-Fetch-Site": "same-site"},
    {"Sec-Fetch-Site": "cross-site"},
]


def post(path: str, body: dict, **kw):
    return client.post(f"/api/{path}", json=body, **kw)


class TestApi:
    def test_status_approve_and_withdraw(self, marker):
        targets = [{"name": "mine", "code": trap(marker)}]

        def status() -> dict:
            r = post("python-targets/status", {"targets": targets})
            assert r.status_code == 200
            return r.json()["targets"][0]

        assert status() == {"name": "mine", "approved": False, "problem": None}
        r = post("python-targets/approve", targets[0], headers=LOCAL)
        assert r.status_code == 200 and r.json() == status()
        assert status()["approved"] is True
        assert not marker.exists()  # approving is not running
        r = post("python-targets/withdraw", targets[0], headers=LOCAL)
        assert r.status_code == 200 and status()["approved"] is False

    def test_the_status_says_why_code_cannot_be_approved(self):
        bad = {"name": "mine", "code": "x = 1 #\u202e\n"}
        r = post("python-targets/status", {"targets": [bad]})
        assert "does not show" in r.json()["targets"][0]["problem"]
        r = post("python-targets/approve", bad)
        assert r.status_code == 400 and "does not show" in r.json()["detail"]

    @pytest.mark.parametrize("headers", OTHER_PAGES)
    def test_other_pages_cannot_approve_or_run(self, headers, marker):
        code = trap(marker)
        body = {"name": "mine", "code": code}
        for path in ("approve", "withdraw", "status"):
            sent = {"targets": [body]} if path == "status" else body
            r = post(f"python-targets/{path}", sent, headers=headers)
            assert r.status_code == 403, path
        assert not pt.is_approved(code)
        # nor run code that is approved
        lens = dumped(with_code(code))
        for path in ("lens/merit", "lens/optimize", "script/run"):
            sent = {"lens": lens, "code": "lens.merit()"}
            r = post(path, sent, headers=headers)
            assert r.status_code == 403, path
            assert "access-control-allow-origin" not in r.headers
        assert not marker.exists()

    def test_a_simple_form_post_from_another_page(self, marker):
        """Without a content type a browser sends no preflight request."""
        body = json.dumps({"name": "mine", "code": trap(marker)})
        for kind in ("text/plain", ""):
            r = client.post(
                "/api/python-targets/approve",
                content=body,
                headers={"Origin": "https://example.com", "Content-Type": kind},
            )
            assert r.status_code == 403

    def test_preflight_requests_are_not_granted(self):
        r = client.options(
            "/api/lens/optimize",
            headers={
                "Origin": "https://example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert r.status_code >= 400
        assert "access-control-allow-origin" not in r.headers

    def test_this_app_is_let_in(self, marker):
        lens = dumped(with_code(trap(marker)))
        for headers in (
            LOCAL,
            {},  # a script or a program, not a page
            {"Host": "127.0.0.1:8000", "Origin": "http://127.0.0.1:8000"},
            {"Host": "[::1]:8000", "Origin": "http://[::1]:8000"},
            # the page served to another computer, by address
            {"Host": "192.168.1.5:8000", "Origin": "http://192.168.1.5:8000"},
        ):
            assert post("lens/merit", {"lens": lens}, headers=headers).is_success

    def test_only_this_computer_approves(self):
        remote = TestClient(app, client=("192.168.1.20", 5000))
        body = {"name": "mine", "code": returning("1.0")}
        r = remote.post("/api/python-targets/approve", json=body)
        assert r.status_code == 403 and not pt.is_approved(body["code"])

    def test_approval_can_be_turned_off(self, monkeypatch):
        monkeypatch.setenv("KESTROVA_DISABLE_SCRIPTING", "1")
        r = post("python-targets/approve", {"name": "a", "code": returning("1")})
        assert r.status_code == 403

    def test_an_unapproved_target_is_reported_as_not_run(self, marker):
        lens = with_code(trap(marker), approve=False)
        lens.merit.operands.append(Operand(kind="efl"))
        lens.constraints = [
            Constraint(kind="python", function="mine", target=1),
            Constraint(kind="efl", minimum=0),
        ]
        body = {"lens": dumped(lens)}
        r = post("lens/merit", body).json()
        (conf,) = r["configurations"]
        mine, efl = conf["operands"]
        assert mine["value"] is None and mine["contribution"] is None
        assert "not run" in mine["not_run"] and "not_run" not in efl
        assert efl["value"] > 0 and conf["image_rms"] > 0
        assert conf["merit"] is None and r["merit"] is None  # unknown, not less
        mine, efl = post("lens/constraints", body).json()["constraints"]
        assert mine["value"] is None and mine["satisfied"] is False
        assert "not run" in mine["not_run"] and efl["satisfied"] is True
        r = post("lens/optimize", body)
        assert r.status_code == 403 and "approved" in r.json()["detail"]
        assert post("lens/resolve", body).is_success
        assert not marker.exists()


# -- the assistant ------------------------------------------------------------


class TestAssistant:
    def test_it_cannot_write_or_approve_code(self, marker):
        """Whatever a language model answers: a command has nowhere to put
        code, and an unapproved target does not run."""
        lens = dumped(triplet())
        code = trap(marker)
        written = {"name": "mine", "code": code, "approved": True}
        operand = {"kind": "python", "function": "mine", "code": code}
        r = post(
            "ai/command",
            {
                "lens": lens,
                "command": {
                    "action": "optimize",
                    "targets": [operand],
                    "python_targets": [written],
                    "approve": [code],
                },
            },
        )
        assert r.status_code == 400
        assert 'no Python target "mine"' in r.json()["detail"]
        for action in ("approve", "approve_python_target", "run_script", "script"):
            command = {"action": action, "code": code}
            assert post("ai/command", {"lens": lens, "command": command}).is_error
        assert not marker.exists() and not pt.is_approved(code)
        assert not {"code", "python_targets"} & set(OptimizeCommand.model_fields)

    def test_its_optimize_asks_first_too(self, marker):
        code = trap(marker)
        body = {
            "lens": dumped(with_code(code, approve=False)),
            "command": {"action": "optimize", "max_iterations": 1},
        }
        r = post("ai/command", body)
        assert r.status_code == 403 and "approved" in r.json()["detail"]
        assert not marker.exists()
        pt.approve(code)
        r = post("ai/command", body)
        assert r.status_code == 200 and marker.exists()
        # and the targets stay with the lens
        assert r.json()["lens"]["python_targets"] == body["lens"]["python_targets"]


# -- the model, files and scripts ---------------------------------------------


class TestModel:
    @pytest.mark.parametrize(
        "patch, message",
        [
            ({"function": None}, "needs a function"),
            ({"function": "other"}, 'no Python target "other"'),
            ({"field": 0}, "does not take a field"),
            ({"surface": 0}, "does not take a surface"),
            ({"kind": "efl"}, "does not take a function"),
        ],
    )
    def test_settings_are_checked(self, patch, message):
        doc = dumped(with_code(returning("1.0")))
        doc["merit"]["operands"][0].update(patch)
        with pytest.raises(ValueError, match=message):
            LensData.model_validate(doc)

    @pytest.mark.parametrize("name", ["", " a", "a\nb", "a\u202eb", "x" * 61])
    def test_names(self, name):
        with pytest.raises(ValueError):
            PythonTarget(name=name, code="")

    def test_a_target_is_kept_through_edits_and_solves(self):
        lens = with_code(returning("1.0"))
        for out in (resolve(lens), optimize(lens)["lens"]):
            assert out.python_targets == lens.python_targets

    def test_lens_files_say_that_they_do_not_hold_it(self):
        from optics.io.lensfile import write_codev, write_zemax

        lens = with_code(returning("1.0"))
        for write in (write_codev, write_zemax):
            text, warnings = write(lens)
            assert "1 merit operand and 1 Python target not written" in warnings[0]
            assert "target(" not in text

    def test_scripts(self):
        lens = ks.sample("geiser-triplet").python_target("f", returning("lens.efl"))
        with pytest.raises(pt.TargetNotRun):
            lens.value("python", function="f")
        ks.approve_python_target(returning("lens.efl"))
        assert lens.value("python", function="f") == lens.efl
        lens.python_target("f", returning("2 * lens.efl"))  # replaces it
        assert len(lens.data.python_targets) == 1
        with pytest.raises(pt.TargetNotRun):
            lens.value("python", function="f")
