"""
Design report of a prescription: one self-contained HTML page (inline
CSS and SVG, no external files) laid out for printing to PDF.

Sections: system data, first-order properties, the prescription, field
performance (chief ray, distortion, RMS spot, vignetting), polychromatic
MTF, line spreads, the distortion grid, beam footprints, third-order
aberrations, the tolerance budget (sensitivities and the predicted RMS
wavefront) and ISO 10110 element drawings.

No optical math lives here; every number comes from the optics modules.
"""

from __future__ import annotations

import datetime as _dt
import math
from html import escape
from typing import Optional

from .lens_data import (
    APERTURE_NAMES,
    LensData,
    aperture_of,
    resolve,
    to_system,
)
from .field_angles import ANGLE_TYPES
from .materials import material_label

_COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]

_CSS = """
body{font-family:Helvetica,Arial,sans-serif;color:#111;margin:24px;font-size:11px}
h1{font-size:20px;margin:0 0 2px}h2{font-size:14px;border-bottom:1px solid #999;
margin:22px 0 8px;padding-bottom:2px;break-after:avoid}h3{font-size:12px;margin:12px 0 4px}
.meta{color:#555;margin-bottom:12px}
table{border-collapse:collapse;margin:4px 0}th,td{border:1px solid #ccc;padding:2px 6px}
th{background:#f3f4f6;text-align:left;font-weight:600}td.n{text-align:right;
font-family:Consolas,Menlo,monospace}
.kv th{width:200px}.drawing{break-inside:avoid;margin-bottom:14px}
.iso-columns{display:flex;gap:8px;align-items:flex-start}.iso caption{font-weight:600;
text-align:left}.iso th{width:110px}.note{color:#555;font-size:10px}
section{break-inside:auto}svg{max-width:100%}
@media print{body{margin:0}h2{break-after:avoid}.drawing,.plot{break-inside:avoid}}
"""


def _mm(v: Optional[float], digits: int = 4) -> str:
    if v is None or not math.isfinite(v):
        return "∞" if v is not None else "—"
    return f"{v * 1e3:.{digits}f}"


def _num(v: Optional[float], fmt: str = ".5g") -> str:
    if v is None:
        return "—"
    if isinstance(v, float) and not math.isfinite(v):
        return "∞"
    return format(v, fmt)


def _table(header: list[str], rows: list[list], numeric_from: int = 1) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in header)
    body = []
    for r in rows:
        cells = "".join(
            f'<td class="{"n" if k >= numeric_from else ""}">{escape(str(c))}</td>'
            for k, c in enumerate(r)
        )
        body.append(f"<tr>{cells}</tr>")
    return f"<table><tr>{head}</tr>{''.join(body)}</table>"


def _kv(rows: list[tuple[str, str]]) -> str:
    body = "".join(
        f'<tr><th>{escape(k)}</th><td class="n">{escape(v)}</td></tr>' for k, v in rows
    )
    return f'<table class="kv">{body}</table>'


def line_plot_svg(
    series: list[dict],
    x_label: str,
    y_label: str,
    width: int = 560,
    height: int = 300,
    y_range: Optional[tuple[float, float]] = None,
) -> str:
    """A simple SVG line plot. Each series: label, x, y, color, dashed."""
    pad_l, pad_r, pad_t, pad_b = 48, 140, 12, 36
    xs = [x for s in series for x in s["x"]]
    ys = [y for s in series for y in s["y"]]
    if not xs:
        return ""
    x0, x1 = min(xs), max(xs)
    y0, y1 = y_range if y_range else (min(ys), max(ys))
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + 1
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    def px(x):
        return pad_l + (x - x0) / (x1 - x0) * pw

    def py(y):
        return pad_t + (1 - (y - y0) / (y1 - y0)) * ph

    parts = [
        f'<svg class="plot" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="sans-serif" font-size="10">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>',
    ]
    for k in range(6):
        gx = x0 + (x1 - x0) * k / 5
        gy = y0 + (y1 - y0) * k / 5
        parts.append(
            f'<line x1="{px(gx):.1f}" y1="{pad_t}" x2="{px(gx):.1f}" y2="{pad_t + ph}" '
            'stroke="#eee"/>'
            f'<text x="{px(gx):.1f}" y="{pad_t + ph + 12}" text-anchor="middle">{gx:.3g}</text>'
            f'<line x1="{pad_l}" y1="{py(gy):.1f}" x2="{pad_l + pw}" y2="{py(gy):.1f}" '
            'stroke="#eee"/>'
            f'<text x="{pad_l - 4}" y="{py(gy) + 3:.1f}" text-anchor="end">{gy:.3g}</text>'
        )
    for k, s in enumerate(series):
        pts = " ".join(
            f"{px(x):.1f},{py(min(max(y, y0), y1)):.1f}" for x, y in zip(s["x"], s["y"])
        )
        dash = ' stroke-dasharray="5 3"' if s.get("dashed") else ""
        color = s.get("color", _COLORS[k % len(_COLORS)])
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.4"{dash}/>'
        )
        ly = pad_t + 10 + 13 * k
        parts.append(
            f'<line x1="{width - pad_r + 8}" y1="{ly - 3}" x2="{width - pad_r + 26}" '
            f'y2="{ly - 3}" stroke="{color}" stroke-width="1.4"{dash}/>'
            f'<text x="{width - pad_r + 30}" y="{ly}">{escape(s["label"])}</text>'
        )
    parts.append(
        f'<text x="{pad_l + pw / 2}" y="{height - 6}" text-anchor="middle">'
        f"{escape(x_label)}</text>"
        f'<text transform="translate(12,{pad_t + ph / 2}) rotate(-90)" '
        f'text-anchor="middle">{escape(y_label)}</text></svg>'
    )
    return "".join(parts)


def _aperture_row(lens: LensData) -> tuple[str, str]:
    aperture = aperture_of(lens)
    if aperture is None:
        return "Aperture", "from the stop"
    kind, value = aperture
    name = APERTURE_NAMES[kind][0].upper() + APERTURE_NAMES[kind][1:]
    if kind == "entrance_pupil_diameter":
        return f"{name} (mm)", _mm(value)
    return name, f"{value:g}"


def _system_section(lens: LensData) -> str:
    wl = ", ".join(f"{w * 1e9:.2f}" for w in lens.wavelengths)
    weights = getattr(lens, "wavelength_weights", None)
    rows = [
        ("Wavelengths (nm)", wl),
        (
            "Wavelength weights",
            ", ".join(f"{w:g}" for w in weights) if weights else "equal",
        ),
        (
            "Object distance (mm)",
            "infinity" if lens.object_distance is None else _mm(lens.object_distance),
        ),
        _aperture_row(lens),
    ]
    if lens.num_configurations > 1:
        rows.append(
            (
                "Configurations",
                ", ".join(lens.configuration_names) or str(lens.num_configurations),
            )
        )
    return "<h2>System data</h2>" + _kv(rows)


def _first_order_section(system) -> str:
    from . import raytrace as rt

    fo = rt.first_order(system)
    rows = [
        ("Effective focal length (mm)", _mm(fo.efl)),
        ("Back focal length (mm)", _mm(fo.bfl)),
        ("F-number", _num(fo.f_number)),
        ("Working F-number", _num(fo.working_f_number)),
        ("Image-space NA", _num(fo.na_image)),
        ("Entrance pupil diameter (mm)", _mm(2 * fo.entrance_pupil_semi_diameter)),
        ("Exit pupil position (mm, from image)", _mm(fo.exit_pupil_z - fo.image_z)),
        (
            (
                "F-theta image height (mm)"
                if fo.ideal_image == "f_theta"
                else "Paraxial image height (mm)"
            ),
            _mm(fo.image_height),
        ),
        ("Magnification", _num(fo.magnification)),
    ]
    if fo.object_infinite:
        rows.append(("Half field angle (deg)", _num(math.degrees(fo.field_angle))))
    return "<h2>First-order properties</h2>" + _kv(rows)


def _position_notes(s) -> list[str]:
    """Tilts and decenters of a row, and where the axis goes after it."""
    notes = []
    for axis in "xyz":
        if shift := getattr(s, f"decenter_{axis}"):
            notes.append(f"decenter {axis} {_mm(shift)}")
    for axis in "xyz":
        if tilt := getattr(s, f"tilt_{axis}"):
            notes.append(f"tilt {axis} {math.degrees(tilt):.6g}°")
    if notes and s.break_order == "tilt_then_decenter":
        notes.append("(tilted first)")
    if notes and s.axis_after == "bend":
        notes.append("axis bent")
    return notes


def _prescription_section(lens: LensData) -> str:
    rows = []
    for i, s in enumerate(lens.surfaces):
        extra = []
        if s.conic:
            extra.append(f"k={s.conic:.6g}")
        if s.aspheric_coefficients:
            terms = [
                f"A{4 + 2 * k}={c:.4e}"
                for k, c in enumerate(s.aspheric_coefficients)
                if c
            ]
            extra.extend(terms)
        if s.coating is not None:
            extra.append("coated")
        extra += _position_notes(s)
        name = f"{i}{' (stop)' if s.is_stop else ''}"
        rows.append(
            [
                name,
                s.surface_type,
                "∞" if not s.radius else _mm(s.radius),
                _mm(s.thickness),
                material_label(s.material),
                _mm(s.semi_diameter, 3) if s.semi_diameter else "auto",
                " ".join(extra),
            ]
        )
    return "<h2>Prescription</h2>" + _table(
        [
            "Surface",
            "Type",
            "Radius (mm)",
            "Thickness (mm)",
            "Material",
            "Semi-diameter (mm)",
            "Notes",
        ],
        rows,
        numeric_from=2,
    )


def _field_section(system) -> str:
    from .fields import field_summary

    fs = field_summary(system)
    angle = fs["field_type"] in ANGLE_TYPES
    ftheta = fs["distortion_reference"] == "f_theta"
    rows = []
    for f in fs["fields"]:
        value = math.hypot(f["x"], f["y"])
        rows.append(
            [
                f["index"] + 1,
                f"{math.degrees(value):.3f}" if angle else _mm(value),
                "—" if f["chief_ray"] is None else _mm(math.hypot(*f["chief_ray"])),
                "—" if f["distortion"] is None else f"{f['distortion'] * 100:.4f}",
                "—" if f["rms_spot"] is None else f"{f['rms_spot'] * 1e6:.3f}",
                f"{f['vignetted_fraction'] * 100:.1f}",
            ]
        )
    return (
        "<h2>Field performance</h2>"
        + _table(
            [
                "Field",
                "Field (deg)" if angle else "Object height (mm)",
                "Chief ray height (mm)",
                "F-theta distortion (%)" if ftheta else "Distortion (%)",
                "RMS spot (µm)",
                "Vignetted (%)",
            ],
            rows,
        )
        + f'<p class="note">Weighted RMS spot: {fs["weighted_rms_spot"] * 1e6:.3f} µm (polychromatic).</p>'
    )


def _mtf_section(system, frequencies: Optional[list[float]]) -> str:
    from .fields import field_mtf, resolve_fields
    from .mtf_analysis import diffraction_limited_mtf

    _, fields = resolve_fields(system)
    series = []
    cutoff = None
    for k in range(len(fields)):
        m = field_mtf(system, k, frequencies)
        f = m["frequency_cyc_per_mm"]
        cutoff = m.get("cutoff_cyc_per_mm", cutoff)
        color = _COLORS[k % len(_COLORS)]
        series.append(
            {"label": f"F{k + 1} T", "x": f, "y": m["tangential"], "color": color}
        )
        series.append(
            {
                "label": f"F{k + 1} S",
                "x": f,
                "y": m["sagittal"],
                "color": color,
                "dashed": True,
            }
        )
    if cutoff:
        xs = series[0]["x"]
        dl = diffraction_limited_mtf([x / cutoff for x in xs])
        series.append({"label": "Diffraction", "x": xs, "y": list(dl), "color": "#111"})
    svg = line_plot_svg(
        series, "Spatial frequency (cycles/mm)", "MTF", y_range=(0.0, 1.0)
    )
    return "<h2>Polychromatic MTF</h2>" + svg


def _line_spread_section(system) -> str:
    from .fields import resolve_fields
    from .line_spread import line_spread

    results: dict[int, dict] = {}
    missing = []
    for k in range(len(resolve_fields(system)[1])):
        try:
            results[k] = line_spread(system, k)
        except ValueError as e:  # the chief ray cannot be traced
            missing.append(f'<p class="note">F{k + 1}: {escape(str(e))}.</p>')
    if not results:
        return "<h2>Line spread</h2>" + "".join(missing)
    rows, plots = [], []
    for k, r in results.items():
        limit = max(r["diffraction_limit"])
        best = max(r["peak_ratio"].values())
        # only as wide as the line is above 1 % of its peak
        lit = [
            i
            for i, pair in enumerate(zip(r["tangential"], r["sagittal"]))
            if max(pair) >= 0.01 * best * limit
        ]
        part = slice(max(0, lit[0] - 1), lit[-1] + 2)
        color = _COLORS[k % len(_COLORS)]
        curves = [("Tangential", "tangential", color), ("Sagittal", "sagittal", color)]
        if best > 0.1:  # else it would dwarf the line
            curves.append(("Diffraction", "diffraction_limit", "#999"))
        series = [
            {
                "label": label,
                "x": [v * 1e3 for v in r["position_mm"][part]],
                "y": [v / limit for v in r[key][part]],
                "color": ink,
                "dashed": key != "tangential",
            }
            for label, key, ink in curves
        ]
        plots.append(
            f"<h3>Field {k + 1}</h3>"
            + line_plot_svg(
                series,
                "Position from the chief ray (µm)",
                "Relative to the limit",
                height=200,
                y_range=(0.0, max(1.0, best) if best > 0.1 else 1.05 * best),
            )
        )
        cells: list = [f"F{k + 1}"]
        for d in ("tangential", "sagittal"):
            w = r["fwhm_mm"][d]
            cells += [
                "—" if w is None else f"{w * 1e3:.3g}",
                f"{r['peak_ratio'][d]:.3f}",
            ]
        rows.append(cells + ["rays" if r["method"] == "geometric" else "diffraction"])
    note = (
        '<p class="note">Image of a thin line (its Fourier transform is the OTF), '
        "relative to the peak of the diffraction-limited one. Lines calculated from "
        "rays: the aberrations are too large for diffraction to matter.</p>"
    )
    header = ["Field", "FWHM T (µm)", "Peak T", "FWHM S (µm)", "Peak S", "From"]
    return (
        "<h2>Line spread</h2>"
        + "".join([*plots, *missing])
        + _table(header, rows)
        + note
    )


def _grid_svg(grid: dict, size: int = 300) -> str:
    """The ideal grid (grey) and the real one (blue)."""
    n = grid["points"]
    everything = [p for p in grid["ideal_mm"] + grid["real_mm"] if p is not None]
    reach = 1.05 * max(max(abs(v) for v in p) for p in everything)

    def lines(points, color, width):
        out = []
        rows = [[i * n + j for j in range(n)] for i in range(n)]
        for line in rows + [list(c) for c in zip(*rows)]:
            run: list[str] = []
            for i in line + [None]:
                p = None if i is None else points[i]
                if p is not None:
                    x = size / 2 * (1 + p[0] / reach)
                    y = size / 2 * (1 - p[1] / reach)
                    run.append(f"{x:.2f},{y:.2f}")
                    continue
                if len(run) > 1:
                    out.append(
                        f'<polyline points="{" ".join(run)}" fill="none" '
                        f'stroke="{color}" stroke-width="{width}"/>'
                    )
                run = []
        return "".join(out)

    return (
        f'<svg class="plot" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} '
        f'{size}" width="{size}" height="{size}">'
        + lines(grid["ideal_mm"], "#aaa", 0.8)
        + lines(grid["real_mm"], _COLORS[0], 1.2)
        + "</svg>"
    )


def _distortion_grid_section(system) -> str:
    from .image_quality import distortion_grid

    try:
        grid = distortion_grid(system)
    except ValueError as e:  # no field, or the image at infinity
        return f'<h2>Distortion grid</h2><p class="note">{escape(str(e))}.</p>'
    worst = grid["max_distortion"]
    ideal = "f-theta image" if grid["reference"] == "f_theta" else "paraxial image"
    rows = [
        ("Largest distortion", "—" if worst is None else f"{worst * 100:+.3g} %"),
        ("Largest displacement (mm)", f"{grid['max_displacement_mm']:.4g}"),
    ]
    if grid["failed_count"]:
        rows.append(("Chief rays that cannot be traced", str(grid["failed_count"])))
    if grid["blocked_count"]:
        rows.append(("Chief rays blocked", str(grid["blocked_count"])))
    return (
        "<h2>Distortion grid</h2>"
        + _grid_svg(grid)
        + _kv(rows)
        + '<p class="note">Chief-ray image points of a square grid of field points '
        f"(blue) against the {ideal} (grey), to scale, in the paraxial image "
        "plane; the corners are the full field.</p>"
    )


def _footprint_svg(out: dict, size: int = 210) -> str:
    """One surface's footprints: dots pass, crosses are blocked there and
    circles are lost later."""
    clear = out["clear_aperture"]
    radius = clear and clear["semi_diameter"]
    box = [v for v in (radius, out["max_radius"]) if v]
    reach = 1.08 * max(box) if box else 1e-6

    def at(x, y):
        return size / 2 * (1 + x / reach), size / 2 * (1 - y / reach)

    marks = []
    for b in out["beams"]:
        color = _COLORS[b["field"] % len(_COLORS)]
        for x, y, status in zip(b["x"], b["y"], b["status"]):
            if x is None or status.endswith("_before"):
                continue
            px, py = at(x, y)
            if status == "passed":
                marks.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.3" fill="{color}"/>'
                )
            elif status == "blocked_here":
                marks.append(
                    f'<path d="M{px - 2:.1f} {py - 2:.1f}l4 4m0-4l-4 4" '
                    f'stroke="{color}" stroke-width="0.8"/>'
                )
            else:
                marks.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.6" fill="none" '
                    f'stroke="{color}" stroke-width="0.7"/>'
                )
    edge = ""
    if clear:
        shapes = []
        if radius:
            shapes.append((radius, radius, True))
        if clear["shape"] != "circular":
            shapes.append(
                (clear["half_x"], clear["half_y"], clear["shape"] == "elliptical")
            )
        if clear["obscuration"]:
            shapes.append((clear["obscuration"], clear["obscuration"], True))
        for half_x, half_y, round_ in shapes:
            w, h = size / 2 * half_x / reach, size / 2 * half_y / reach
            c = size / 2
            edge += (
                f'<ellipse cx="{c}" cy="{c}" rx="{w:.1f}" ry="{h:.1f}" '
                if round_
                else f'<rect x="{c - w:.1f}" y="{c - h:.1f}" width="{2 * w:.1f}" '
                f'height="{2 * h:.1f}" '
            ) + 'fill="none" stroke="#111" stroke-width="1"/>'
    return (
        f'<svg class="plot" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} '
        f'{size}" width="{size}" height="{size}">{edge}{"".join(marks)}</svg>'
    )


def _footprint_section(lens: LensData, configuration: int) -> str:
    from .footprint import footprint

    real = [
        i for i, s in enumerate(lens.surfaces) if s.surface_type != "coordinate_break"
    ]
    figures, rows = [], []
    for i in sorted({real[0], lens.stop_index, real[-1]}):
        out = footprint(lens, i, configuration)
        clear = out["clear_aperture"]
        figures.append(
            f'<div><h3>{escape(out["surface_name"])}</h3>{_footprint_svg(out)}</div>'
        )
        for b in out["beams"]:
            rows.append(
                [
                    out["surface_name"],
                    f"F{b['field'] + 1}",
                    _mm(b["max_radius"], 3),
                    _mm(clear["semi_diameter"], 3) if clear else "—",
                    f"{b['arrived_fraction'] * 100:.1f}",
                    f"{b['passed_fraction'] * 100:.1f}",
                    str(sum(v["rays"] for v in b["lost"])),
                ]
            )
    header = [
        "Surface",
        "Field",
        "Beam reaches (mm)",
        "Clear semi-diameter (mm)",
        "Arrives (%)",
        "Reaches the image (%)",
        f"Rays lost of {out['beams'][0]['rays']}",
    ]
    key = " ".join(
        f'<span style="color:{_COLORS[b["field"] % len(_COLORS)]}">●</span> '
        f"F{b['field'] + 1}"
        for b in out["beams"]
    )
    return (
        '<h2>Beam footprints</h2><div class="iso-columns">'
        + "".join(figures)
        + f"</div><p>{key}</p>"
        + _table(header, rows, numeric_from=2)
        + '<p class="note">Reference wavelength, one colour per field. Dots reach the '
        "image, crosses are blocked by the surface shown, circles are lost at a later "
        "one; shares are of the pupil's area.</p>"
    )


def _seidel_section(system) -> str:
    from .seidel import seidel_analysis

    s = seidel_analysis(system)
    sums = s.get("seidel_sums", {})
    names = {
        "S1": "Spherical",
        "S2": "Coma",
        "S3": "Astigmatism",
        "S4": "Petzval",
        "S5": "Distortion",
        "CL": "Axial colour",
        "CT": "Lateral colour",
    }
    rows = [[f"{k} {names.get(k, '')}", f"{v:.4e}"] for k, v in sums.items()]
    return "<h2>Third-order aberrations (Seidel sums, m)</h2>" + _table(
        ["Coefficient", "Value"], rows
    )


def _tolerance_section(lens: LensData, trials: int) -> str:
    from . import tolerancing as tol

    tols = tol.default_tolerances(lens)
    if not tols:
        return ""
    result = tol.analyze(lens, tols, trials=trials).to_dict()
    sens = sorted(
        result["sensitivities"],
        key=lambda d: -max(abs(d["change_plus"]), abs(d["change_minus"])),
    )
    rows = [
        [
            d["tolerance"],
            f"{d['limit']:.4g}",
            f"{d['change_plus']:+.4f}",
            f"{d['change_minus']:+.4f}",
        ]
        for d in sens[:20]
    ]
    pred = result["predicted"]
    pct = pred.get("percentiles", {})
    pct_rows = [
        (f"{k} % of builds below (waves RMS)", f"{v:.4f}") for k, v in pct.items()
    ]
    summary = _kv(
        [
            ("Nominal RMS wavefront (waves)", f"{result['nominal_rms']:.4f}"),
            ("RSS increase (waves)", f"{result['rss_increase']:.4f}"),
            ("Predicted mean (waves)", f"{pred['mean']:.4f}"),
            *pct_rows,
        ]
    )
    return (
        "<h2>Tolerance budget</h2>"
        + summary
        + "<h3>Largest sensitivities (change of RMS wavefront at the limits, waves)</h3>"
        + _table(["Tolerance", "Limit", "+ limit", "− limit"], rows)
        + f'<p class="note">Default tolerance set with back-focus compensation; '
        f"{result['trials']} Monte Carlo builds from the fitted model. Units: DLF/DFA/DFS fringes, "
        "DLT/DLX/DLY m, DLN index, DLV Abbe, TRX/TRY/BTX/BTY rad.</p>"
    )


def _drawings_section(lens: LensData) -> str:
    from .io.element_drawing import element_drawings

    drawings = element_drawings(lens)
    if not drawings:
        return ""
    return "<h2>Element drawings (ISO 10110)</h2>" + "".join(
        d["html"] for d in drawings
    )


def lens_report_html(
    lens: LensData,
    title: Optional[str] = None,
    configuration: int = 0,
    mtf: bool = True,
    frequencies: Optional[list[float]] = None,
    tolerances: bool = True,
    trials: int = 2000,
    drawings: bool = True,
    author: str = "",
    plots: bool = True,
) -> str:
    """
    The design report of a lens as a self-contained HTML document.

    Args:
        lens: The prescription.
        title: Report title (default: the lens name).
        configuration: Configuration analysed (multi-configuration lenses).
        mtf: Include the MTF plot.
        frequencies: MTF frequencies in cycles/mm (default: up to cutoff).
        tolerances: Include the tolerance budget (default tolerance set).
        trials: Monte Carlo builds for the predicted RMS wavefront.
        drawings: Include ISO 10110 element drawings.
        author: Printed under the title.
        plots: Include the line spreads, distortion grid and beam footprints.
    """
    from . import __version__
    from .lens_data import configured

    every = lens
    if lens.num_configurations > 1:
        lens = configured(lens, configuration)
    lens = resolve(lens)
    system = to_system(lens)
    name = title or lens.name or "Lens"
    sections = [
        _system_section(lens),
        _first_order_section(system),
        _prescription_section(lens),
        _field_section(system),
    ]
    if mtf:
        sections.append(_mtf_section(system, frequencies))
    if plots:
        sections.append(_line_spread_section(system))
        sections.append(_distortion_grid_section(system))
        sections.append(_footprint_section(every, configuration))
    sections.append(_seidel_section(system))
    if tolerances:
        sections.append(_tolerance_section(lens, trials))
    if drawings:
        sections.append(_drawings_section(lens))
    date = _dt.date.today().isoformat()
    meta = f"Kestrova {__version__} · {date}" + (
        f" · {escape(author)}" if author else ""
    )
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        f"<title>{escape(name)}</title><style>{_CSS}</style></head><body>"
        f'<h1>{escape(name)}</h1><div class="meta">{meta}</div>'
        + "".join(sections)
        + "</body></html>"
    )
