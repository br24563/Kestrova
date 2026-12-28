"""
Write VALIDATION.md, the validation report (ROADMAP.md, Phase A, A10).

    python -m tools.validation_report      (from backend/)

It is generated from the same data the tests check, so it shows what the
test suite holds, with the numbers: every value a patent states against
what Kestrova computes (tests/test_corpus_published.py), and Kestrova
against ray-optics and Optiland (tests/test_reference_programs.py,
tests/test_reference_wavefront.py, tests/test_reference_plots.py). The
closed-form checks (tests/test_closed_forms.py and the older closed-form
files) are listed by what they cover. Regenerate it after any change to the
corpus or the reference results, and for each release.
"""

from __future__ import annotations

import math
import os
import tempfile
import warnings
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "VALIDATION.md"


def _fmt(v: float) -> str:
    if v == 0 or not math.isfinite(v):
        return f"{v:g}"
    digits = max(0, 6 - int(math.floor(math.log10(abs(v)))) - 1)
    return f"{v:.{min(digits, 8)}f}"


def published_section() -> list[str]:
    from tests.corpus import corpus_entries, printed_value, stated_quantity, tolerance

    lines = [
        "## Published designs",
        "",
        "Each lens is transcribed from a patent (expired, so public domain) and "
        "checked against every value the patent states. A check passes when "
        "Kestrova's value lies within half the stated value's last printed "
        "digit plus how far the rounding of the printed prescription can move "
        "it. Aperture and field are inputs, never checks; each lens file's notes "
        "say what was assumed (tests/corpus/lenses).",
        "",
        "| Lens | Form | Quantity | Patent | Kestrova | Difference | Tolerance | |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    n_pass = n_all = 0
    for e in corpus_entries():
        for i, name in enumerate(e["stated"]):
            computed = stated_quantity(e, name)
            printed = printed_value(e, name)
            tol = tolerance(e, name)
            ok = abs(computed - printed) <= tol
            n_all += 1
            n_pass += ok
            lines.append(
                f"| {e['id'] if i == 0 else ''} | {e['form'] if i == 0 else ''} | "
                f"{name} | {e['stated'][name]['printed']} | {_fmt(computed)} | "
                f"{computed - printed:+.2g} | {tol:.2g} | {'pass' if ok else 'FAIL'} |"
            )
    lines += ["", f"{n_pass} of {n_all} stated values agree.", ""]
    unmatched = [
        (e, k, v)
        for e in corpus_entries()
        for k, v in e.get("stated_unmatched", {}).items()
    ]
    if unmatched:
        lines += [
            "Values a patent prints that Kestrova does not reproduce, with the reason:",
            "",
        ]
        for e, k, v in unmatched:
            lines.append(
                f"- {e['id']}, {k}: printed {v['printed']}, computed {v['computed']}. {v['note']}"
            )
        lines.append("")
    return lines


#: Each raise of a reference program's pinned version and what it moved.
PIN_CHANGES = [
    "December 2026: Optiland 0.6.3 to 0.7.0, which counts the r^2 term of "
    "even and odd aspheres in paraxial power and reads more of the Zemax "
    "format (ray-optics stays at 0.9.12, its latest). No result moved by "
    "more than 4e-13 mm. "
    "Optiland now traces 5 rays of us10330892-ex1 it could not trace "
    "before; on them it alone differs, by up to 1.4e-6 mm, while ray-optics "
    "agrees with Kestrova to 3e-13 mm.",
]


def reference_section() -> list[str]:
    from tests.test_reference_programs import (
        FIRST_ORDER_REL,
        KNOWN,
        RAY_MM,
        RESULTS,
        kestrova,
    )

    lines = [
        "## Kestrova against ray-optics and Optiland",
        "",
        "Every corpus lens and reference sample, written by Kestrova as a Code V "
        "file for ray-optics (BSD-3-Clause) and a Zemax file for Optiland (MIT), "
        "at the d line with each glass a model glass of Kestrova's d-line index. "
        "Compared: effective focal length, image distance and paraxial image "
        "height (threshold "
        f"{FIRST_ORDER_REL:g} relative), and where rays crossing the real stop at "
        "(px, py) times its paraxial radius meet the image surface (threshold "
        f"{RAY_MM:g} mm). How the rays are aimed is in tools/reference_programs.py.",
        "",
        "| Lens | Program | Version | First order, worst | Rays compared | Rays, worst (mm) | |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    errors = []
    for lens_id in sorted(RESULTS):
        data = RESULTS[lens_id]
        mine = None
        for program, ref in data["programs"].items():
            if "error" in ref:
                errors.append(
                    f"- {lens_id}, {program} {ref['version']}: {ref['error']}"
                )
                lines.append(
                    f"| {lens_id} | {program} | {ref['version']} | | | | cannot read |"
                )
                continue
            if mine is None:
                mine = kestrova(lens_id, data["pupil_points"])
            compared = [
                abs(mine["first_order"][k] - v) / abs(v)
                for k, v in ref["first_order"].items()
                if v
            ]
            fo = max(compared, default=0.0)
            worst, n, theirs_missing, mine_missing = 0.0, 0, 0, 0
            for a_row, b_row in zip(mine["rays"], ref["rays"]):
                for a, b in zip(a_row, b_row):
                    if b is None:  # the program could not trace it: skipped
                        theirs_missing += 1
                        continue
                    if a is None:  # traced by the program, not by Kestrova
                        mine_missing += 1
                        continue
                    worst = max(worst, abs(a[0] - b[0]), abs(a[1] - b[1]))
                    n += 1
            ok = fo <= FIRST_ORDER_REL and worst <= RAY_MM and not mine_missing
            note = f"{n}"
            if mine_missing:
                note += f", {mine_missing} not traced by Kestrova"
            if theirs_missing:
                note += f", {theirs_missing} not traced by {program}"
            verdict = (
                "pass" if ok else ("known" if (lens_id, program) in KNOWN else "FAIL")
            )
            lines.append(
                f"| {lens_id} | {program} | {ref['version']} | "
                f"{f'{fo:.1e}' if compared else 'has none'} | {note} | "
                f"{worst:.1e} | {verdict} |"
            )
    lines.append("")
    reasons = sorted(set(KNOWN.values()))
    if reasons:
        lines += [
            "Known differences (marked 'known' above; the test expects them to fail until fixed):",
            "",
        ]
        for reason in reasons:
            cases = sorted(
                f"{lens} ({program})"
                for (lens, program), r in KNOWN.items()
                if r == reason
            )
            lines.append(f"- {reason} Affects: {', '.join(cases)}.")
        lines.append("")
    lines += [
        "Reference program versions (Decision 15: a pin is raised in its own commit, with the results regenerated and the change reviewed):",
        "",
    ]
    lines += [f"- {change}" for change in PIN_CHANGES] + [""]
    if errors:
        lines += [
            "What a program could not read (these lenses are checked by the other program, or not at all):",
            "",
        ]
        lines += errors + [""]
    return lines


def wavefront_section() -> list[str]:
    from tests.test_reference_wavefront import (
        MTF_ABS,
        OPD_WAVES,
        RAY_MM,
        RESULTS,
        compare,
    )

    version = next(iter(RESULTS.values()))["version"]
    lines = [
        "## Colour, wavefront and MTF against Optiland",
        "",
        f"Every corpus lens (but the off-axis us4265510-sys10, see the end) and "
        f"reference sample in Optiland {version}, at every "
        "wavelength its design uses, with Kestrova's index of each medium at that "
        "wavelength (so this checks how a lens is traced in each colour, not the "
        "glass catalog). Optiland aims and traces its own rays. Compared, at every "
        f"field: where rays meet the image surface (threshold {RAY_MM:g} mm), their "
        f"optical path difference ({OPD_WAVES:g} waves) and the modulus of the "
        f"diffraction MTF, both by FFT on the same pupil grid ({MTF_ABS:g}). The "
        "MTF is of the full pupil: no clear aperture but the stop's blocks a ray. "
        "Optiland is set to Kestrova's reference sphere, through the paraxial exit "
        "pupil of each wavelength on the chief ray; its own differs off axis and in "
        "other colours. Kestrova's default MTF method, Hopkins integration, is "
        "checked against its FFT and closed forms, not here.",
        "",
        "| Lens | Wavelengths | Rays compared | Rays, worst (mm) | OPD, worst (waves) | "
        "MTF, worst | Fields with MTF | |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    missing: dict[str, list[str]] = {}
    backwards = 0
    for lens_id in sorted(RESULTS):
        rows = compare(lens_id)
        backwards += sum(r["backwards"] for r in rows)
        ray, opd, mtf = (
            max(r[q] for r in rows if r[q] is not None) for q in ("ray", "opd", "mtf")
        )
        ok = (
            ray <= RAY_MM
            and opd <= OPD_WAVES
            and mtf <= MTF_ABS
            and not any(r["rejected"] for r in rows)
        )
        with_mtf = sum(r["mtf"] is not None for r in rows)
        lines.append(
            f"| {lens_id} | {len({r['wavelength_um'] for r in rows})} | "
            f"{sum(r['rays'] for r in rows)} | {ray:.1e} | {opd:.1e} | {mtf:.1e} | "
            f"{with_mtf} of {len(rows)} | {'pass' if ok else 'FAIL'} |"
        )
        for r in rows:
            for reason in r["missing"]:
                fields = missing.setdefault(reason, [])
                name = f"{lens_id} field {r['field']}"
                if name not in fields:
                    fields.append(name)
    lines += ["", "Not compared (fields numbered from 0, the axis):", ""]
    for reason, fields in sorted(missing.items()):
        lines.append(f"- {reason}. {', '.join(fields)}.")
    lines += [
        "",
        f"{backwards} of the compared rays travel backwards between two surfaces "
        "that cross inside the beam; both programs follow them back to the surface "
        "and count that path negatively.",
        "",
    ]
    return lines


def plots_section() -> list[str]:
    from tests.test_reference_plots import (
        IDEAL_SHARE,
        LSF_SHARE,
        LSF_SHARE_FFT,
        RAY_MM,
        RESULTS,
        compare_footprints,
        compare_grid,
        compare_lines,
    )

    version = next(iter(RESULTS.values()))["version"]
    lines = [
        "## Footprint, distortion grid and line spread against Optiland",
        "",
        f"The same lenses in Optiland {version} at their reference wavelength. "
        "Compared: where 15 rays of every field meet every surface and the image, in "
        f"the surface's coordinates (threshold {RAY_MM:g} mm); the real chief-ray "
        "points of a 5 x 5 distortion grid (the same) and the ideal ones, as a share "
        f"of the full field ({IDEAL_SHARE:g}); and the line spread, tangential and "
        "sagittal, as a share of its peak, against the one Optiland sums from its FFT "
        f"PSF ({LSF_SHARE:g}, or {LSF_SHARE_FFT:g} where some rays cannot be traced "
        "and Kestrova uses an FFT too, on another grid of rays). With one surface "
        "given a clear aperture, both programs block the same rays there.",
        "",
        "The ideal image of the grid is the paraxial one, or f-theta for an object at "
        "infinity. Optiland takes f from a real ray beside the axis and applies f-theta "
        "to x and y separately, Kestrova along the radius, so the f-theta ideal points "
        "are compared on the two axes only. So are the whole grids of US 7,046,458 and "
        "US 7,684,127, whose corners Optiland does not accept as x and y angles.",
        "",
        "| Lens | Points on surfaces | Worst (mm) | Largest grid displacement | "
        "Real points, worst (mm) | Ideal points, worst | Line spread, worst | "
        "Fields with line spread | |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    missing: dict[str, list[str]] = {}
    failed = 0
    for lens_id in sorted(RESULTS):
        beams, spreads = compare_footprints(lens_id), compare_lines(lens_id)
        both = [compare_grid(lens_id, kind) for kind in ("f-tan", "f-theta")]
        grids = [g for g in both if g is not None]
        real, ideal = (max(g[q] for g in grids) for q in ("real", "ideal"))
        asked = 9 if "axes_only" in RESULTS[lens_id]["grid"]["f-tan"] else 25
        failed += asked - grids[0]["points"]
        found = [r for r in spreads if "worst" in r]
        worst = max((r["worst"] for r in found), default=None)
        ok = (
            max(beams["worst"], real) < RAY_MM
            and ideal < IDEAL_SHARE
            and not (beams["theirs_only"] or beams["mine_only"])
            and all(
                r["worst"] < (LSF_SHARE if r["method"] == "hopkins" else LSF_SHARE_FFT)
                for r in found
            )
        )
        lines.append(
            f"| {lens_id} | {beams['points']} | {beams['worst']:.1e} | "
            f"{grids[0]['maximum']:.2%} | {real:.1e} | {ideal:.1e} | "
            f"{'-' if worst is None else f'{worst:.1e}'} | "
            f"{len(found)} of {len(spreads)} | {'pass' if ok else 'FAIL'} |"
        )
        for r in spreads:
            if "missing" in r:
                reason = r["missing"].removeprefix("ValueError: ")
                missing.setdefault(reason, []).append(f"{lens_id} field {r['field']}")
    lines += ["", "Line spreads not compared (fields numbered from 0, the axis):", ""]
    for reason, fields in sorted(missing.items()):
        lines.append(f"- {reason}. {', '.join(fields)}.")
    lines += [
        "",
        "Neither program traces a ray or chief ray that the other cannot; "
        f"{failed} of the paraxial grids' points fail in both.",
        "",
    ]
    return lines


#: What each case of tools/reference_huygens.py is, for the table.
HUYGENS_CASES = {
    "paraboloid-slow": "paraboloid, NA 0.05",
    "paraboloid-fast": "paraboloid, NA 0.93",
    "refractor-axis": "US 4,190,324, axis",
    "refractor-edge": "US 4,190,324, edge",
    "projection-edge": "US 6,212,016 1b, edge",
    "projection-tilted": "US 6,212,016 1b, axis, image tilted by 35 degrees",
    "projection-curved": "US 6,212,016 1b, edge, image radius -45 mm",
    "zoom-middle-edge": "US 8,154,801, middle zoom, edge",
    "microscope-edge": "US 4,213,674, edge",
    "fast-axis": "US 10,330,892, axis (19 surfaces, aspheres)",
    "fast-tilted": "US 10,330,892, axis, image tilted by 40 degrees",
    "fisheye-axis": "US 7,046,458, axis",
    "phone-axis": "US 7,280,289, axis (aspheres)",
    "anastigmat": "US 4,265,510, an edge field (three tilted mirrors)",
}


def huygens_section() -> list[str]:
    from tests.test_huygens import (
        LENSES,
        SAME_ASSUMPTIONS,
        SAME_ASSUMPTIONS_BLOCKED,
        pupil_comparison,
    )
    from tests.test_reference_huygens import (
        CASES,
        NEAR_PUPIL,
        RESULTS,
        SAME,
        compare,
        mtf_comparison,
    )
    from optics.fields import resolve_fields
    from optics.lens_data import to_system

    first = next(iter(RESULTS.values()))
    lines = [
        "## Huygens PSF and MTF against Optiland",
        "",
        f"The Huygens PSF of Optiland {first['version']} on {first['points']} x "
        f"{first['points']} image points, from {first['rays']} x {first['rays']} rays, "
        "at every wavelength of the design. All numbers are the largest difference "
        "over the grid as a share of a perfect image's peak, whose own height the "
        "column Peak gives (the lowest of the wavelengths). ray-optics has no Huygens "
        "calculation.",
        "",
        "- **Same strengths:** Kestrova's sum against Optiland's summation kernel "
        "over Optiland's own rays, with each ray as strong as OPTICS.md says, "
        "measured on Optiland's rays.",
        "- **Equal strengths:** Kestrova's sum with every ray equally strong, which is "
        "Optiland's definition, against its Huygens PSF.",
        "- **As they are:** what the two programs give a user.",
        "",
        f"The first two are the same calculation twice (threshold {SAME:g}); what is "
        "left is the ragged edge of Optiland's square grid of rays. In US 4,213,674, "
        "whose exit pupil is 0.93 mm from the image, it is also that Optiland starts "
        "the wavelets on a sphere about the image point and Kestrova at one distance "
        f"along the rays (threshold {NEAR_PUPIL['microscope-edge']:g}; 1.4e-4 with "
        "that sphere in Kestrova's sum).",
        "",
        "| Case | Peak | Same strengths | Equal strengths | As they are | |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name in CASES:
        c = compare(name)
        allowed = NEAR_PUPIL.get(name, SAME)
        ok = max(c["weighted"], c["own"] or 0.0) < allowed and c["chief_mm"] < 1e-9
        own, as_is = (
            "no value" if c[k] is None else f"{c[k]:.1e}" for k in ("own", "as_is")
        )
        lines.append(
            f"| {HUYGENS_CASES[name]} | {c['peak']:.2g} | {c['weighted']:.1e} | "
            f"{own} | {as_is} | {'pass' if ok else 'FAIL'} |"
        )
    lines += [
        "",
        "Why the programs differ as they are:",
        "",
        "- Optiland gives every ray the same strength whatever the cone it stands for. "
        "At the focus of a paraboloid of NA 0.93, a closed form, its PSF is 0.021 of "
        "the peak off and Kestrova's less than 1e-6 "
        "(test_who_is_right_at_a_large_aperture).",
        "- It takes the wavelets from the side the light comes from even where the "
        "exit pupil lies beyond the image (US 8,154,801), and its pupil is the paraxial "
        "one; Kestrova measures the distance from the field's own chief rays.",
        "- It has no Huygens PSF for the anastigmat: tilted curved surfaces have no "
        "paraxial data there, which its reference sphere needs. Its rays and its "
        "summation kernel, with the exit pupil measured from its own chief rays, give "
        "the value compared.",
        "",
        "Its Huygens MTF is the transform of the PSF on N x N points, 128 unless asked "
        "otherwise. The light outside them is missing from it, which it does not report: "
        "",
        "| Case | N | Difference | Optiland from the exact MTF | Kestrova from it | "
        "Kestrova's own estimate |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, case in CASES.items():
        for m in mtf_comparison(name) if case.get("mtf") else ():
            exact = [
                f"{m[k]:.1e}" if k in m else "not known" for k in ("optiland", "kestrova")
            ]
            lines.append(
                f"| {HUYGENS_CASES[name]} | {m['image_size']} | {m['difference']:.1e} | "
                f"{exact[0]} | {exact[1]} | {m['error']:.1e} |"
            )
    lines += [
        "",
        "At NA 0.93 more points do not help: there its equal strengths are what is "
        "wrong.",
        "",
        "### Against Kestrova's own MTF from the pupil",
        "",
        "Every field of every lens at its reference wavelength, up to the cutoff. The "
        "methods that work from the pupil assume that directions depend linearly on "
        "the place in the stop and that equal parts of the stop are equally bright in "
        "the image. With these two put into the Huygens sum it gives their MTF "
        f"(threshold {SAME_ASSUMPTIONS:g}, or {SAME_ASSUMPTIONS_BLOCKED:g} against the "
        "FFT where rays are blocked), so they are all that makes the two differ.",
        "",
        "| Lens | Fields compared | Difference of the MTFs | With the same "
        "assumptions | Not compared | |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for lens_id, lens in LENSES.items():
        count = len(resolve_fields(to_system(lens))[1])
        rows = [pupil_comparison(lens_id, k) for k in range(count)]
        found = [x for x in rows if "left_out" not in x]
        left = [
            f"field {k}: {x['left_out']}" for k, x in enumerate(rows) if "left_out" in x
        ]
        ok = all(
            x["assumed"]
            < (SAME_ASSUMPTIONS_BLOCKED if x["blocked"] else SAME_ASSUMPTIONS)
            for x in found
        )
        worst = [
            f"{max(x[key] for x in found):.1e}" if found else "-"
            for key in ("difference", "assumed")
        ]
        lines.append(
            f"| {lens_id} | {len(found)} of {count} | {worst[0]} | {worst[1]} | "
            f"{'; '.join(left) or '-'} | {'pass' if ok else 'FAIL'} |"
        )
    return [
        *lines,
        "",
        "Fields are numbered from 0, the axis. Too wide: the image covers some fifty "
        "periods of its finest detail or more, too many for a Huygens sum, which says "
        "so. No light: no ray of the field reaches the image. Unresolved: the wavefront "
        "is too steep for the method that works from the pupil, by its own account.",
        "",
    ]


def targets_section() -> list[str]:
    from tests.test_reference_targets import (
        MTF_ABS,
        OPD_WAVES,
        RAY_ANGLE,
        RAY_MM,
        RESULTS,
        compare,
    )

    version = next(iter(RESULTS.values()))["version"]
    lines = [
        "## Merit targets against Optiland",
        "",
        f"What a merit operand or constraint measures, against Optiland {version} on "
        "the same lenses, indices and reference sphere. Rays: four points of the "
        "pupil at every surface and the image, for the last field at the primary "
        "wavelength and the axis at another; positions "
        f"(threshold {RAY_MM:g} mm), direction cosines and angles to the normal "
        f"Optiland gives ({RAY_ANGLE:g}). Zernike: Z1 to Z37 (Noll), with Optiland's "
        f"polynomials fitted to its wavefront ({OPD_WAVES:g} waves). MTF: tangential "
        "and sagittal on axis and at the last field, at 0.02 and 0.1 of the cutoff, "
        "for each wavelength and for all of them by their weights, against a direct "
        f"integral over rays Optiland traces ({MTF_ABS:g}).",
        "",
        "| Lens | Rays x surfaces | Position (mm) | Direction, angle | Zernike terms | "
        "worst (waves) | MTFs | one wavelength | all wavelengths | |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    missing: list[str] = []
    for lens_id in sorted(RESULTS):
        r = compare(lens_id)
        angle = max(r["direction"], r["angle"])
        ok = (
            r["position"] <= RAY_MM
            and angle <= RAY_ANGLE
            and r["zernike"] <= OPD_WAVES
            and max(r["mono"], r["poly"]) <= MTF_ABS
        )

        def worst(name: str, count: int) -> str:
            return f"{r[name]:.1e}" if count else "-"

        lines.append(
            f"| {lens_id} | {r['rays']} | {r['position']:.1e} | {angle:.1e} | "
            f"{r['terms']} | {worst('zernike', r['terms'])} | {r['mtfs']} | "
            f"{worst('mono', r['mtfs'])} | {worst('poly', r['mtfs'])} | "
            f"{'pass' if ok else 'FAIL'} |"
        )
        if r["missing"]:
            reasons = "; ".join(dict.fromkeys(r["missing"]))
            missing.append(f"- {lens_id}: {reasons}.")
    lines += [
        "",
        "Not compared (fields numbered from 0, the axis). Where Optiland cannot "
        "trace part of a pupil, Kestrova also loses rays (fewer on US 10,330,892), "
        "and Zernike coefficients of a partial pupil depend on how it is sampled. "
        '"Not converged" is the '
        "integral over Optiland's rays, for wavefronts of hundreds of waves; "
        "Kestrova's MTF analysis reports those as not resolved:",
        "",
        *missing,
        "",
    ]
    return lines


def python_targets_section() -> list[str]:
    """Merit targets written in Python: against the built-in ones on a real
    lens, and a closed form. Approvals go to a temporary data folder."""
    from optics import python_targets as pt
    from optics.lens_data import Operand, optimize
    from optics.targets import target_value
    from tests import test_python_targets as t

    before = os.environ.get("KESTROVA_DATA_DIR")
    with tempfile.TemporaryDirectory() as folder:
        os.environ["KESTROVA_DATA_DIR"] = folder
        try:
            equal = 0
            for where in t.BUILT_IN:
                rest = {k: v for k, v in where.items() if k != "kind"}
                code = t.returning(f"lens.value({where['kind']!r}, **{rest!r})")
                builtin = target_value(Operand(**where), t.triplet())
                equal += t.value(code) == builtin

            radius, height = 0.2, 0.05
            cos = math.sqrt(1 - (height / radius) ** 2)
            crossing = radius * (1 - 1 / (2 * cos))
            code = t.TestValues.CROSSING
            image = t.TestValues.mirror(0.1)
            traced = 0.1 - abs(t.value(code, image))
            lens = t.with_code(code, image)
            lens.merit.image_weight = 0
            found = -optimize(lens)["lens"].surfaces[0].thickness
            assert pt.is_approved(code)
        finally:
            if before is None:
                del os.environ["KESTROVA_DATA_DIR"]
            else:
                os.environ["KESTROVA_DATA_DIR"] = before
    return [
        "## Merit targets written in Python",
        "",
        "Functions of the lens's own, against the built-in targets on the Geiser "
        "triplet, and against a closed form: a ray at height h that meets a concave "
        "spherical mirror of radius R crosses the axis R (1 - 1/(2 cos t)) from the "
        "vertex, sin t = h/R (here R = 200 mm, h = 50 mm). The function computes the "
        "crossing from one ray (tests/test_python_targets.py).",
        "",
        "| Check | Expected | Kestrova |",
        "| --- | --- | --- |",
        f"| Kinds repeated to the last bit | {len(t.BUILT_IN)} | {equal} |",
        f"| Crossing from the ray (mm) | {crossing * 1e3:.9f} | {traced * 1e3:.9f} |",
        f"| Image distance after optimizing to it (mm) | {crossing * 1e3:.9f} | "
        f"{found * 1e3:.9f} |",
        "",
    ]


def tilts_section() -> list[str]:
    """Surfaces tilted by themselves: against coordinate breaks, ray-optics
    and Optiland."""
    import numpy as np

    from optics.io.breaks import with_coordinate_breaks
    from tests import test_reference_tilts as t
    from tests.test_tilted_surfaces import moved, traced, two_mirrors_and_a_lens

    worst, combinations = 0.0, 0
    for order in ("decenter_then_tilt", "tilt_then_decenter"):
        for first in ("return", "bend"):
            for second in ("return", "bend"):
                lens = two_mirrors_and_a_lens(
                    moved(first, order), moved(second, order), moved("return", order)
                )
                pairs = zip(traced(lens)[:3], traced(with_coordinate_breaks(lens)[0]))
                for i, (a, b) in enumerate(pairs):
                    if i != 1:  # the directions have no length
                        worst = max(worst, float(np.abs(a - b).max()) * 1e3)
                combinations += 1
    lines = [
        "## Tilted and decentered surfaces",
        "",
        "Surfaces tilted and decentered by themselves (the axis returns) and mirrors "
        "that bend the axis, as OPTICS.md defines them. The same rays go through "
        "Kestrova, ray-optics (whose own features 'dec and return' and 'bend' are "
        "used) and Optiland (every surface at a place and angles of its own in one "
        "frame). Compared at the image surface, in its own axes: where each ray "
        f"lands and its optical path (threshold {t.NEAR_MM:g} mm) and its direction "
        f"cosines (threshold {t.NEAR_DIRECTION:g}). The programs are given the systems "
        "by their Python API, not by a file (tools/reference_tilts.py).",
        "",
        "| System | Program | Rays | Points, worst (mm) | Directions, worst | "
        "Paths, worst (mm) | |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    left_out = []
    for name, system in t.SYSTEMS.items():
        for program, r in t.compare(name).items():
            if "error" in r:
                left_out.append(f"- {name}, {program}: {r['error']}")
                lines.append(f"| {system['about']} | {program} | | | | | left out |")
                continue
            ok = max(r["points"], r["paths"]) <= t.NEAR_MM
            ok = ok and r["directions"] <= t.NEAR_DIRECTION
            lines.append(
                f"| {system['about']} | {program} | {r['rays']} | {r['points']:.1e} | "
                f"{r['directions']:.1e} | {r['paths']:.1e} | {'pass' if ok else 'FAIL'} |"
            )
    lines += [
        "",
        "Left out, with the reason:",
        "",
        *left_out,
        "",
        "The same system written with explicit coordinate breaks: a lens and two "
        f"mirrors, all tilted and decentered about every axis, in {combinations} "
        "combinations of order, return and bend. Points and path differences of all "
        f"rays agree within {worst:.1e} mm (threshold 1e-10 mm; "
        "tests/test_tilted_surfaces.py, which also compares the tolerancing, the "
        "analyses, the drawings and both file formats this way).",
        "",
    ]
    return lines


def wide_section() -> list[str]:
    """Fields of 90 degrees and more: rays against ray-optics and Optiland,
    a mirror ball in closed form, the old fields, the patent's values."""
    from tests import test_reference_wide as t
    from tests.corpus import corpus_entries, stated_quantity

    lines = [
        "## Fields of 90 degrees and more",
        "",
        "Neither ray-optics nor Optiland takes such a field, but both trace its rays. "
        "They are given the surfaces and the rays, each by a point and a direction, by "
        "their Python API (tools/reference_wide.py): 17 rays a field. Compared: where "
        "each ray meets every surface and the image plane, and its optical path "
        f"(threshold {t.NEAR_MM:g} mm), and its direction cosines at the image "
        f"(threshold {t.NEAR_DIRECTION:g}).",
        "",
        "| System | Field (deg) | Program | Rays | Points, worst (mm) | "
        "Directions, worst | Paths, worst (mm) | |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, system in sorted(t.SYSTEMS.items(), reverse=True):
        for program, rows in t.compare(name).items():
            for r in rows:
                field = f"{r['angle']:g}"
                if r["azimuth"]:
                    field += f", {r['azimuth']:g} from y"
                start = f"| {system['about']} | {field} | {program} | {r['rays']} | "
                if not r["rays"]:
                    lines.append(start + "| | | no value |")
                    continue
                ok = max(r["points"], r["paths"]) <= t.NEAR_MM
                ok = ok and r["directions"] <= t.NEAR_DIRECTION
                lines.append(
                    start + f"{r['points']:.1e} | {r['directions']:.1e} | "
                    f"{r['paths']:.1e} | {'pass' if ok else 'FAIL'} |"
                )
    fisheye = next(e for e in corpus_entries() if e["id"] == "us7046458-ex1")
    ratio, slope = (
        stated_quantity(fisheye, f"max_field_height_{k}") for k in ("ratio", "slope")
    )
    return [
        *lines,
        "",
        "ray-optics gives no value on the aspheres from 89 degrees: it starts its "
        "search at the ray's nearest point to the vertex, where such a ray runs along "
        "the surface, and reports a missed surface. Started next to where the ray "
        "meets it, the same search ends at the same point.",
        "",
        "The fisheye's patent states two numbers at 92.5 degrees: the image height "
        f"over f theta, 1 - 0.005 (Kestrova: {ratio:.4f}), and the derivative of the "
        f"height by the angle over f, 0.926 (Kestrova: {slope:.4f}). Closed forms are "
        "listed below.",
        "",
    ]


CLOSED_FORMS = [
    "## Closed forms",
    "",
    "Expected values written out in the tests from textbook formulas or exact geometry:",
    "",
    "- Thin-lens Seidel sums S_I to S_V against Welford's closed forms, over five "
    "bendings and three conjugates; a plane-parallel plate's exact real-ray focus "
    "shift and Seidel sums; an ellipsoidal mirror imaging focus to focus without "
    "aberration (tests/test_closed_forms.py).",
    "- Thick-lens focal length and back focus (lensmaker), conjugates of a relay, an "
    "ideal lens and an on-axis paraboloid without aberration, exact defocus "
    "wavefront, Airy radius, encircled energy and the diffraction MTF of a perfect "
    "lens (tests/test_scientific_validation.py).",
    "- Paraxial imaging, two-lens focal lengths, Snell's law and total internal "
    "reflection, Airy and MTF cutoff, catalog indices and Abbe numbers, ABCD "
    "matrices (tests/test_validation_suite.py); Seidel spherical aberration of a "
    "mirror (h^2/4R), the Petzval sum, and third-order scaling laws "
    "(tests/test_seidel.py).",
    "- The line spread of a perfect circular pupil (a Struve function) and of a disc "
    "of rays, and its Fourier transform against the MTF (tests/test_line_spread.py); "
    "beam footprints of a perfect lens by similar triangles and the common area of two "
    "circles (tests/test_footprint.py); a perfect lens's undistorted grid, and "
    "tan(theta)/theta - 1 against f-theta (tests/test_distortion_grid.py).",
    "- Huygens PSF and MTF (tests/test_huygens.py): the Airy pattern, its energy and "
    "MTF; the focus of a paraboloid up to NA 0.985 by direct integration of the scalar "
    "field, and its MTF to NA 0.84 by the overlap of its spectrum; an ellipsoid between "
    "two near points, NA 0.55; annular, rectangular and elliptical pupils; defocus, "
    "slow (sinc^2, and exp(-(2 pi sigma)^2) while small) and at NA 0.84; the same "
    "field cut by a tilted plane and by a sphere, with its MTF on the plane; a perfect "
    "wave at a Fresnel number of 10, where the distance of the exit pupil matters.",
    "- Tilted and decentered surfaces (tests/test_tilted_surfaces.py): the place and "
    "direction of the image behind a 45 degree fold mirror; a mirror that deflects by "
    "twice its tilt; a decentered ideal lens; a sphere tilted about its center; the "
    "sideways shift of a tilted plate; an off-axis part of a paraboloid, also with a "
    "fold mirror before its focus, that focuses a collimated beam to a point.",
    "- Fields of 90 degrees and more (tests/test_wide_fields.py): a refracting sphere "
    "met by light from 60 to 165 degrees off axis, by plane geometry and because it "
    "looks the same from every side (2e-14); a mirror ball seen through a pinhole, "
    "whose chief ray's point, image and field angle the law of reflection gives, from "
    "60 to 150 degrees (1e-11 m); a lens turned by a coordinate break together with "
    "its light, also until the light runs along z, which gives the same rays "
    "(1e-12 m).",
    "",
]

#: Checks made once, by hand, with programs CI does not install.
BY_HAND = """\
## Apertures given as an F-number or NA

Checked once by hand, on 24 December 2026, with Optiland and ray-optics (the
versions above). Kestrova wrote every corpus lens at the d line with each
kind of aperture, at its own object distance and, where that is infinity,
also at four focal lengths. The entrance pupil diameter each program
derives from the file was compared with Kestrova's.

| Aperture         | Optiland (`.zmx`)            | ray-optics (`.seq`)         |
| ---------------- | ---------------------------- | --------------------------- |
| Image F-number   | 52 of 52 files, to 3e-14     | 44 files, to 4e-15          |
| Working F-number | Not supported there          | 44 files, to 6e-15          |
| Image NA         | Not supported there          | 44 files, to 5e-15          |
| Object NA        | 27 of 27 files, to 4e-15     | 23 files, to 3e-15          |

Differences are relative. ray-optics could not read or use the other 28
files (odd aspheres among them), for reasons unrelated to the aperture.
Closed forms for an ideal lens, a refracting surface and a telecentric
object are in `test_aperture_kinds`, which CI runs.

## User glasses

Checked once by hand, on 24 December 2026, with the same programs.

| Check                                                                       | Result                                                                             |
| --------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| The 2,409 glasses of the 23 AGF catalogs that come with the ZemaxGlass package, against Optiland's own evaluation of the formulas, 16,863 indices over each glass's range | Equal to 2e-15 |
| The two AGF formulas those catalogs do not use (4 and 10), made-up coefficients | Equal to 1e-15 |
| A private catalog written by Kestrova, read by ray-optics                   | The same indices and focal length |
| A private catalog written by Optiland, read by Kestrova                     | The same indices; the focal length to the ten digits written |

Nikon's catalog wraps its coefficient lines, which Optiland's reader does
not join (it then refuses the glass), so Optiland was given that file with
the lines joined. `test_user_glasses`, which CI runs, holds Optiland's values
for all 13 formulas and both private catalogs.
""".splitlines() + [""]

NOT_YET = [
    "## Not validated yet",
    "",
    "- The glass catalog's dispersion against another program: both are given "
    "Kestrova's indices.",
    "- The two-dimensional FFT PSF on real designs (its line spread and the Huygens "
    "PSF are compared above), the MTF of a pupil that clear apertures cut, line spreads calculated from rays, and "
    "the statistics and yield of tolerancing are checked against closed forms and "
    "Kestrova's own consistency checks (TESTING.md), not yet against another program.",
    "- The wavefront, tolerancing and, but for the Huygens PSF above, the diffraction "
    "analyses of tilted and decentered systems against another program: Optiland has no paraxial data for tilted powered surfaces, which "
    "its pupils and reference spheres need. Their rays and optical paths are compared "
    "above, and every analysis with the same system written with coordinate breaks. "
    "ray-optics' `.seq` reader fails on every file with a mirror; it is given these "
    "systems by its Python API.",
    "- The wavefront, MTF and spots of a field of 90 degrees or more against another "
    "program, the Huygens PSF and MTF included: neither takes such a field. Its rays and optical paths, which they are "
    "computed from, are compared above.",
    "",
]


def tolerances_section() -> list[str]:
    from optics import tolerancing as tl
    from optics.tolerance_metric import ToleranceMetric
    from tests.corpus import all_lenses
    from tests.test_reference_tolerances import (
        ALL_ABS,
        CENTRED,
        FIGURES,
        FIGURES_ABS,
        FOCUS_MM,
        MOVED_MM,
        MTF_ABS,
        OTHERS,
        RESULTS,
        RMS_ABS,
        TILTED_RAD,
        compare,
        compare_centring,
        compare_figures,
    )

    version = next(iter(RESULTS.values()))["version"]
    lines = [
        "## Tolerancing: the MTF of perturbed lenses against Optiland",
        "",
        f"The same manufacturing errors applied to Optiland {version}'s own surfaces "
        "(radius, thickness, index, surface and element decenters and tilts), and the "
        "polychromatic MTF by a direct integral over rays it traces, tangential and "
        "sagittal, on axis and at the last field. Kestrova's values are those its "
        f"sensitivity table and its exact Monte Carlo give (threshold {MTF_ABS:g}). "
        "The last columns are one build with all the errors, refocused in each program "
        "by its own search for the least RMS wavefront over the field "
        f"({FOCUS_MM:g} mm). A zoom lens has the same errors at all its positions, "
        "in one run; its second row is that build with one focus for all positions.",
        "",
        "| Lens | Errors | Largest change of the MTF | Worst difference | "
        "All errors at once | Refocus (mm) | |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    notes = []
    for lens_id in OTHERS:
        r = compare(lens_id)
        positions = RESULTS[lens_id].get("positions", [])
        cases = positions[0]["cases"] if positions else RESULTS[lens_id]["cases"]
        errors = sum(len(c["errors"]) == 1 for c in cases)
        single = max(r["mtf"], r["change"])
        ok = max(single, r["all"]) <= MTF_ABS and r["focus"] <= FOCUS_MM
        name = f"{lens_id}, {len(positions)} positions" if positions else lens_id
        lines.append(
            f"| {name} | {errors} | {r['effect']:.2f} | {single:.1e} | "
            f"{r['all']:.1e} | {r['focus']:.1e} | {'pass' if ok else 'FAIL'} |"
        )
        if positions:
            ok = r["all once"] <= MTF_ABS and r["focus once"] <= FOCUS_MM
            lines.append(
                f"| {lens_id}, one focus for all | {errors} |  |  | "
                f"{r['all once']:.1e} | {r['focus once']:.1e} | "
                f"{'pass' if ok else 'FAIL'} |"
            )
        if "large" in r:
            ok = max(r["large"], r["large estimate"]) <= MTF_ABS
            notes += [
                "",
                f"An error large enough to take most of the MTF of {lens_id} at one "
                f"position: the traced build differs by {r['large']:.1e}, and the "
                f"sensitivity table, an estimate there, by {r['large estimate']:.1e} "
                f"(threshold {MTF_ABS:g}): {'pass' if ok else 'FAIL'}.",
            ]
    lines += notes
    lines += [
        "",
        "What the quick estimate gives for one build, against Optiland's lens with the "
        "same errors: two at once, not refocused, and all at once, refocused. Without "
        "cross terms each error acts as if it were alone.",
        "",
        "| Lens | Two errors: worst difference | Without cross terms | "
        "All errors: worst difference | Without cross terms | |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for lens_id in OTHERS:
        r = compare(lens_id)
        two, every = r["pair estimate"], r["all estimate"]
        ok = two <= MTF_ABS and every <= ALL_ABS[lens_id]
        lines.append(
            f"| {lens_id} | {two:.1e} (threshold {MTF_ABS:g}) | "
            f"{r['pair estimate without']:.1e} | "
            f"{every:.1e} (threshold {ALL_ABS[lens_id]:g}) | "
            f"{r['all estimate without']:.1e} | {'pass' if ok else 'FAIL'} |"
        )
    lines += [
        "",
        "Irregular surfaces: Optiland traces a polynomial surface with the terms of "
        "the error, astigmatic along a given direction (DFA) and rotationally "
        "symmetric (DFS), on spheres, the hyperbolic mirrors of a telescope, and "
        "spheres and aspheres of a zoom lens at three positions. Each error alone is "
        "from the sensitivity table; all at once are one build, refocused (for the "
        "zoom lens by one focus for all positions), traced and estimated.",
        "",
        "| Lens | Errors | Largest change of the MTF | Worst difference | "
        "All at once, traced | Refocus (mm) | All at once, estimated | |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for lens_id in FIGURES:
        r = compare_figures(lens_id)
        single = max(r["mtf"], r["change"])
        ok = max(single, r["all"]) <= MTF_ABS and r["focus"] <= FOCUS_MM
        ok = ok and r["estimate"] <= FIGURES_ABS
        lines.append(
            f"| {lens_id} | {len(RESULTS[lens_id]['figures'][0]) - 2} | "
            f"{r['effect']:.2f} | {single:.1e} | {r['all']:.1e} | {r['focus']:.1e} | "
            f"{r['estimate']:.1e} (threshold {FIGURES_ABS:g}) | "
            f"{'pass' if ok else 'FAIL'} |"
        )
    lines += [
        "",
        "Centring: the build with all the errors of the first table, focused, one "
        "element moved sideways, another tilted, and the image plane tilted, each both "
        "ways. Optiland finds the seven settings by its own least-squares search of the "
        "wavefront, over the fields on all sides of the axis. The MTF is at the last "
        "field and on the opposite side.",
        "",
        "| Lens | RMS wavefront before, after (waves) | Off by | Focus (mm) | "
        "Moved (mm) | Tilted (rad) | MTF, traced | MTF, estimated | |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for lens_id in CENTRED:
        r, theirs = compare_centring(lens_id), RESULTS[lens_id]["centring"]
        ok = r["focus"] <= FOCUS_MM and r["moved"] <= MOVED_MM
        ok = ok and r["tilted"] <= TILTED_RAD and r["rms"] <= RMS_ABS
        ok = ok and r["mtf"] <= MTF_ABS and r["estimate"] <= ALL_ABS[lens_id]
        lines.append(
            f"| {lens_id} | {theirs['rms_before']:.4f}, {theirs['rms']:.4f} | "
            f"{r['rms']:.1e} (threshold {RMS_ABS:g}) | "
            f"{r['focus']:.1e} ({FOCUS_MM:g}) | {r['moved']:.1e} ({MOVED_MM:g}) | "
            f"{r['tilted']:.1e} ({TILTED_RAD:g}) | {r['mtf']:.1e} ({MTF_ABS:g}) | "
            f"{r['estimate']:.1e} ({ALL_ABS[lens_id]:g}) | {'pass' if ok else 'FAIL'} |"
        )
    lens = dict(all_lenses())["geiser-triplet"]
    builds = 40
    lines += [
        "",
        "How close the estimate of the statistics comes, a consistency check: "
        f"{builds} random builds of the Geiser triplet with its starting tolerances, "
        "each estimated from the fitted model and traced and refocused exactly. The last "
        "column is the same without cross terms.",
        "",
        "| Metric | Nominal | Mean of the builds | Spread (1 sigma) | "
        "Estimate off by (RMS) | of the spread | each error alone |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    metrics = {
        "RMS wavefront, whole field (waves)": tl.RMS_WAVEFRONT,
        "MTF at 20 cycles/mm, worst field": ToleranceMetric(
            kind="mtf_average", frequency=20.0, over_fields="worst"
        ),
        "MTF at 50 cycles/mm, tangential, axis": ToleranceMetric(
            kind="mtf_tangential", frequency=50.0, field=0
        ),
        "RMS spot, last field (mm)": ToleranceMetric(kind="spot_rms"),
        "Focal length (mm)": ToleranceMetric(kind="efl"),
    }
    for name, metric in metrics.items():
        a, alone = (
            tl.analyze(
                lens,
                tl.default_tolerances(lens),
                metric=metric,
                check=builds,
                cross_terms=cross_terms,
            )
            for cross_terms in (True, False)
        )
        scale = 1e3 if "(mm)" in name else 1.0
        assert a.check is not None and not a.check["failed"]
        assert alone.check is not None
        lines.append(
            f"| {name} | {a.nominal * scale:.4g} | {a.predicted['mean'] * scale:.4g} | "
            f"{a.predicted['std'] * scale:.2g} | "
            f"{a.check['rms_difference'] * scale:.1e} | "
            f"{100 * a.check['relative_difference']:.2f} % | "
            f"{100 * alone.check['relative_difference']:.1f} % |"
        )
    return [*lines, ""]


def main() -> None:
    warnings.simplefilter("ignore")
    lines = [
        "# Validation report",
        "",
        f"Generated by `python -m tools.validation_report` on {date.today().isoformat()} "
        "(ROADMAP.md, Phase A). The tests named here hold every number below; "
        "this file is their summary.",
        "",
    ]
    lines += published_section() + reference_section() + wavefront_section()
    lines += tilts_section() + wide_section()
    lines += targets_section() + python_targets_section()
    lines += tolerances_section()
    lines += plots_section()
    lines += huygens_section()
    lines += CLOSED_FORMS + BY_HAND + NOT_YET
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
