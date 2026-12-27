"""
Lens prescriptions (:class:`optics.lens_data.LensData`) to and from Code V
sequence files (.seq) and Zemax OpticStudio lens files (.zmx, text).

Everything both a format and Kestrova can express is carried over: the
surfaces (standard, even and odd asphere, toroid, Zemax paraxial,
coordinate breaks), glass
(catalog names and model glasses), the stop, clear semi-apertures, the
entrance pupil, wavelengths with weights, the field table with weights and
vignetting, and the paraxial image solve and variables where the format has
them. A surface that is tilted or decentered by itself, or a mirror that bends
the axis, is written between coordinate breaks (:mod:`optics.io.breaks`), with
a warning, and is read back as those breaks. Anything else is reported in the returned warnings, never silently
dropped: on reading, commands this module does not interpret; on writing,
solves and pickups that the format cannot express here (written as their
current values).

Numbers are written to 15 significant digits, so a lens written and read
back changes by less than 1e-14 relative, and writing it again gives the
same file. Every corpus lens survives a Code V file within the regression
snapshots' round-off tolerances (tests/test_corpus_lensfiles.py).

Code V commands read and written (lens units from DIM):

    LEN, TITLE, DIM M|C|I, WL, WTW, REF, EPD, FNO, NA (image space), NAO
    (object space), YAN/XAN, YOB/XOB, YIM/XIM,
    WTF, VUY/VLY/VUX/VLX, SO, S, STO, SI, ASP, K, A..J (r^4 .. r^20),
    CIR [Sk] r (clear aperture), CIR [Sk] OBS r (central obscuration;
    CIR EDG and other qualifiers are listed, not read), REFL,
    PIM (paraxial image solve on the last thickness),
    CCY Sk 0 / THC Sk 0 (curvature / thickness variables),
    XDE/YDE/ZDE/ADE/BDE/CDE (decenters, on a dummy surface), GO.

    Zoom: ZOO n (the number of positions), then one row per zoomed value,
    ZOO <cmd> <qualifier> v1 .. vn, for RDY/THI/K/CIR/XDE..CDE Sk,
    THI S0 (object distance), EPD/FNO/NA/NAO, and YAN/XAN/YOB/XOB Fj;
    CCY/THC Sk Zi 0
    flag a zoomed variable. Kestrova zooms a field table by one factor, so
    per-field rows must scale the table together. Configuration names and
    weights, which have no Code V command here, go in a comment line Code V
    ignores: "! KESTROVA ZOOM-NAMES ..." and "! KESTROVA ZOOM-WEIGHTS ...".

    FNO is the working F-number of the image cone, as Optiland and
    ray-optics read it. That is the focal length over the entrance pupil
    only for an object at infinity: at a finite distance an image F-number
    is written as the pupil diameter it gives, with a warning.

    Odd aspheres: Code V's odd polynomial, SPS ODD [nradius], with
    SCO [Sk] Cj|alias value and SCC [Sk] Cj 0 (variables). Per Code V's
    Lens System Setup Reference Manual, C1 (alias K) is the conic and
    C(n+1) (alias ARn) the coefficient of r^n, n = 1 .. 30, in lens units;
    a normalization radius of 0 or 1 means none. Kestrova writes 0 and,
    reading any other radius R, takes the coefficients as AR_n / R^n.

    A mirror is read from REFL on its own line or in the glass position
    (S r t REFL, as Code V writes it).

    Glass: catalog names in Code V's convention (N-BK7 -> NBK7_SCHOTT), a
    model glass written nd:vd, or a glass of the file's private catalog:
    PRV, PWL w1 w2 ... (nm), 'name' n1 n2 ... (the index at each PWL
    wavelength), END. The layout is the one ray-optics reads and Optiland
    writes; a private glass given any other way is refused if the lens uses
    it. Kestrova writes its user glasses this way.

    "&" at the end of a line continues it on the next.

Zemax keywords read and written:

    NAME, UNIT, ENPD, FNUM value [0 focal length / pupil | 1 paraxial
    working F-number], OBNA value [0 NA | 1 half cone angle, read only],
    WAVM n w weight, PWAV, FTYP (type, then the counts of
    field and wavelength slots in use), XFLN, YFLN, FWGN,
    VDXN/VDYN/VCXN/VCYN, SURF, TYPE STANDARD|EVENASPH|ODDASPHE|TOROIDAL|
    PARAXIAL|COORDBRK, COMM, CURV, CONI, PARM, DISZ, GLAS (catalog name, or
    ___BLANK with nd and Vd for a model glass; a name Kestrova does not have
    is looked up in the user's imported AGF catalogs), DIAM value [0 automatic |
    1 fixed], CLAP min max (circular aperture), FLAP (floating aperture),
    STOP.

    Read only, to report or check defaults: ENVD, GFAC, MNUM, COAT,
    HIDE. Layouts follow a file OpticStudio 2025 saved (UTF-16; see
    decode_lens_file). OpticStudio clips rays at CLAP/FLAP apertures, not at
    semi-diameters, so a semi-diameter without one reads as automatic.
    Multi-configuration rows, thickness solves and odd-asphere terms beyond
    r^8 are not written (no OpticStudio file to check their syntax against):
    a zoom lens is written at configuration 1, a solve as its value.

    Zemax vignetting (decenter VD, compression VC) maps exactly to Code V's
    factors: VD = (vl - vu) / 2, VC = (vu + vl) / 2.

The decenter and tilt conventions (signs and rotation order) of the two
programs are documented differently from Kestrova's; coordinate breaks
round-trip within Kestrova, but check tilted systems after moving them to
another program.
"""

from __future__ import annotations

import math
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from .. import raytrace as rt
from ..field_angles import (
    ANGLE_TYPES,
    WIDE_FIELD,
    as_type,
    is_wide,
    off_axis,
    relative_angle,
    scaled,
)
from ..lens_data import (
    APERTURE_KINDS,
    FieldPoint,
    LensData,
    LensSurface,
    Solve,
    ZoomRow,
    _merit_system,
    aperture_of,
    configured,
    resolve,
    set_aperture,
    with_pupil_diameter,
)
from ..materials import (
    D_LINE,
    MATERIALS,
    get_material,
    is_user_glass,
    material_label,
    model_glass_name,
    parse_model_glass,
    parse_perturbed_glass,
    refractive_index,
    table_glass_name,
)
from .breaks import with_coordinate_breaks
from .prescription import resolve_glass

_CODEV_UNITS = {"M": 1e-3, "C": 1e-2, "I": 25.4e-3}
_ZEMAX_UNITS = {"MM": 1e-3, "CM": 1e-2, "IN": 25.4e-3, "METER": 1.0, "M": 1.0}
_INFINITY = 1e10
_ASPHERE_LETTERS = "ABCDEFGHJ"  # Code V: A = r^4, B = r^6, ..., J = r^20


def _num(v: float) -> str:
    """A number to 15 significant digits, the most a double always keeps:
    a file round-trip loses less than 1e-14 relative, and writing the lens
    read back gives the same text (the unit conversions' round-off is far
    below the last digit)."""
    return format(float(v), ".15g").upper()


@dataclass
class LensFileResult:
    lens: LensData
    warnings: list[str] = field(default_factory=list)


# =============================================================================
# Shared
# =============================================================================


#: Code V aperture commands and what they give. FNO is the working F-number
#: at the actual conjugates; read as such, it is right at every object
#: distance, and at infinity it is the image F-number.
_CODEV_APERTURE = {
    "EPD": "entrance_pupil_diameter",
    "FNO": "working_f_number",
    "NA": "image_na",
    "NAO": "object_na",
}


def _codev_aperture_value(cmd: str, value: float, unit: float) -> tuple[str, float]:
    return _CODEV_APERTURE[cmd], value * unit if cmd == "EPD" else value


def _image_in_air(lens: LensData) -> bool:
    """Whether the F-number of the image cone needs no index: files do not
    say whether theirs includes the image medium's."""
    for s in reversed(lens.surfaces):
        if s.surface_type != "coordinate_break" and s.material != "MIRROR":
            return s.material is None
    return True


def _aperture_for_file(
    lens: LensData, held: tuple[str, ...], program: str, warnings: list[str]
) -> LensData:
    """The lens with its aperture in a form the program's files hold (one of
    the kinds ``held``), else as the entrance pupil diameter it gives."""
    aperture = aperture_of(lens)
    if aperture is None or aperture[0] in ("entrance_pupil_diameter", *held):
        return lens
    out = with_pupil_diameter(lens)
    now = aperture_of(out)
    as_what = (
        "the stop's size"
        if now is None
        else f"an entrance pupil diameter of {_num(now[1] * 1e3)} mm"
    )
    warnings.append(
        f"The aperture ({aperture[0].replace('_', ' ')} {aperture[1]:g}) is "
        f"written as {as_what}: {program} files do not hold it as given here"
    )
    return out


def _vignetting_to_zemax(vu: float, vl: float) -> tuple[float, float]:
    """Code V upper/lower factors -> Zemax (decenter, compression)."""
    return (vl - vu) / 2.0, (vu + vl) / 2.0


def _vignetting_from_zemax(vd: float, vc: float) -> tuple[float, float]:
    """Zemax (decenter, compression) -> Code V (upper, lower) factors."""
    return vc - vd, vc + vd


def _glass_for_file(material: Optional[str], warnings: list) -> Optional[str]:
    """The catalog or model glass a file can name (perturbed glasses, used
    only while tolerancing, are written as their base glass)."""
    if material is None or material == "MIRROR":
        return material
    perturbed = parse_perturbed_glass(material)
    if perturbed is not None:
        warnings.append(
            f"Perturbed glass {material} written as its base glass {perturbed[0]}"
        )
        return perturbed[0]
    return material


def _default_wavelength_index(lens: LensData) -> int:
    lam = lens.analysis_settings.wavelength
    return min(
        range(len(lens.wavelengths)), key=lambda k: abs(lens.wavelengths[k] - lam)
    )


def _finish(
    surfaces: list[LensSurface],
    object_distance: Optional[float],
    wavelengths: list[float],
    weights: Optional[list[float]],
    reference: int,
    aperture: Optional[tuple[str, float]],
    field_type: str,
    fields: list[FieldPoint],
    name: str,
    warnings: list[str],
    extra: Optional[dict[str, Any]] = None,
) -> LensFileResult:
    if not surfaces:
        raise ValueError("No surfaces found in the file")
    if not any(s.is_stop for s in surfaces):
        warnings.append("No stop surface in the file: the first surface is the stop")
        surfaces[0].is_stop = True
    wavelengths = wavelengths or [D_LINE]
    reference = min(max(reference, 0), len(wavelengths) - 1)
    max_field = max((math.hypot(f.x, f.y) for f in fields), default=0.0)
    kwargs: dict[str, Any] = dict(
        name=name,
        surfaces=surfaces,
        object_distance=object_distance,
        wavelengths=wavelengths,
        wavelength_weights=(
            weights if weights and any(w != 1 for w in weights) else None
        ),
        analysis_settings={"wavelength": wavelengths[reference]},
    )
    if aperture is not None:
        kwargs[aperture[0]] = aperture[1]
    if object_distance is None:
        if field_type == "object_height" and max_field > 0:
            raise ValueError("Object heights need a finite object distance")
        if field_type == "angle" and max_field >= WIDE_FIELD:
            # at such angles hypot(x, y) is no estimate of the angle off axis
            max_field = max(off_axis(f, "angle")[0] for f in fields)
        kwargs["field_angle"] = max_field if field_type == "angle" else 0.0
    else:
        kwargs["object_height"] = max_field if field_type == "object_height" else 0.0
    if fields and (len(fields) > 1 or max_field > 0):
        kwargs["fields"] = fields
        kwargs["field_type"] = field_type
    kwargs.update(extra or {})
    lens = LensData.model_validate(kwargs)
    return LensFileResult(lens, warnings)


def _solve_warnings(lens: LensData, keep: set[tuple[int, str]]) -> list[str]:
    out = []
    for i, s in enumerate(lens.surfaces):
        for name in s.solves:
            if (i, name) not in keep:
                out.append(f"Surface {i}: {name} solve written as its current value")
        for name in s.pickups:
            out.append(f"Surface {i}: {name} pickup written as its current value")
    return out


# =============================================================================
# Code V
# =============================================================================


def _codev_glass_name(name: str, private: dict[str, str]) -> str:
    if is_user_glass(name):
        return f"'{private[name]}'"
    model = parse_model_glass(name)
    if model is not None:
        return f"{_num(model[0])}:{_num(model[1])}"
    m = MATERIALS.get(name)
    if m is None or m.manufacturer in ("Literature", "N/A"):
        return name.replace("-", "")
    return f"{name.replace('-', '')}_{m.manufacturer.upper()}"


def _codev_private_names(lens: LensData) -> dict[str, str]:
    """{material: name in the file} of the lens's user glasses: at most
    eight letters and digits, and not a name another glass has."""
    glasses = []
    for s in lens.surfaces:
        glass = _glass_for_file(s.material, [])
        if glass is not None and glass not in glasses:
            glasses.append(glass)
    taken = {
        _codev_glass_name(g, {}).upper()
        for g in glasses
        if g != "MIRROR" and not is_user_glass(g)
    }
    names: dict[str, str] = {}
    for glass in filter(is_user_glass, glasses):
        base = re.sub(r"[^A-Za-z0-9]", "", material_label(glass))[:8] or "GLASS"
        if not base[0].isalpha():  # a number is a glass code
            base = "G" + base[:7]
        name, k = base, 1
        while name.upper() in taken:
            k += 1
            name = f"{base[: 8 - len(str(k))]}{k}"
        taken.add(name.upper())
        names[glass] = name
    return names


def _codev_private_catalog(
    names: dict[str, str], lens: LensData, warnings: list[str]
) -> list[str]:
    """The PRV block of the lens's user glasses. One index table is written
    for all: at the glasses' own wavelengths if they share them, else at
    the lens's wavelengths."""
    if not names:
        return []
    tables = set()
    for glass in names:
        d = get_material(glass).dispersion
        tables.add(d.P if d is not None and d.kind == "table" else None)
    shared = tables.pop() if len(tables) == 1 else None
    if shared is not None:
        wavelengths = [w * 1e-6 for w in reversed(shared)]
    else:
        wavelengths = sorted(set(lens.wavelengths), reverse=True)
        warnings.append(
            "User glasses "
            + ", ".join(material_label(g) for g in names)
            + " are written as their indices at the lens's wavelengths; their "
            "dispersion between and beyond them is not carried over"
        )
    lines = ["PRV", "  PWL " + " ".join(_num(w * 1e9) for w in wavelengths)]
    for glass, name in names.items():
        if name != material_label(glass):
            warnings.append(
                f"User glass {material_label(glass)} is called {name} in the file"
            )
        row = " ".join(_num(refractive_index(glass, w)) for w in wavelengths)
        lines.append(f"  '{name}' {row}")
    return lines + ["END"]


#: Code V's SPECIAL catalog names for crystals, plastics and liquids, and
#: the same material in Kestrova's catalog (Kestrova's own literature data,
#: so the dispersion fit can differ from Code V's).
_CODEV_SPECIAL = {
    "ACRYLIC": "PMMA",
    "BAF": "BaF2",
    "CAFL": "CaF2",
    "GAAS": "GaAs",
    "GERM": "Ge",
    "GERMLW": "Ge",
    "GERMMW": "Ge",
    "LIF": "LiF",
    "PCARB": "Polycarbonate",
    "PSTYR": "Polystyrene",
    "SAPHIR": "Sapphire",
    "SILICA": "FusedSilica",
    "SILICN": "Si",
    "SILICON": "Si",
    "WATER": "Water",
    "ZNS": "ZnS",
    "ZNSE": "ZnSe",
}
#: Successor prefixes of reformulated (lead- and arsenic-free) glasses by
#: vendor: Schott's BK7 became N-BK7, Ohara's BSM18 became S-BSM18.
_SUCCESSOR_PREFIX = {"SCHOTT": "N-", "OHARA": "S-"}


def _catalog_glass(name: str, warnings: list[str]) -> str:
    """A glass name from a lens file in Kestrova's catalog: the glass
    itself, else (with a warning) Code V's SPECIAL material or the lead-free
    successor of a discontinued Schott or Ohara glass."""
    try:
        return resolve_glass(name)
    except ValueError:
        pass
    base, _, vendor = name.upper().partition("_")
    if vendor in ("", "SPECIAL") and base in _CODEV_SPECIAL:
        material = _CODEV_SPECIAL[base]
        warnings.append(f"Material {name} read as Kestrova's {material}")
        return material
    for vend, prefix in _SUCCESSOR_PREFIX.items():
        if vendor in ("", vend):
            # the exact successor name from that vendor (hyphen kept: Ohara's
            # S-F4 is not Schott's SF4)
            wanted = (prefix + base.replace("-", "")).upper()
            found = [
                k
                for k, mat in MATERIALS.items()
                if k.upper() == wanted and mat.manufacturer.upper() == vend
            ]
            if len(found) != 1:
                continue
            successor = found[0]
            warnings.append(
                f"Glass {name} is not in the catalog; read as {successor}, its "
                "lead-free successor (the indices differ slightly)"
            )
            return successor
    raise ValueError(f"Glass '{name}' is not in the material catalog")


def _private_glass(
    name: str, values: list[str], wavelengths: list[float]
) -> Union[str, ValueError]:
    """The material of one glass of a private catalog: its indices at the
    PWL wavelengths (m). The error for a glass that cannot be read is
    returned, to be raised only if the lens uses the glass."""
    try:
        indices = [float(v) for v in values]
    except ValueError:
        return ValueError(
            f"Private glass '{name}' is not given as indices at the PWL "
            "wavelengths, the only form of a private glass Kestrova reads"
        )
    if not wavelengths:
        return ValueError(f"Private glass '{name}' has no PWL wavelengths")
    try:
        return table_glass_name(name, wavelengths, indices)
    except ValueError as e:
        return ValueError(f"Private glass: {e}")


def _codev_glass_from_file(
    token: str, warnings: list[str], private: dict[str, Union[str, ValueError]]
) -> Optional[str]:
    """A Code V glass name (Lens System Setup Reference Manual, About Glass
    Names): AIR, REFL, a catalog name, nd:vd, a fictitious glass code
    xxx.yyy (nd = 1.xxx, V = yyy / 10), or a 6-digit code of a catalog
    glass. Fictitious glasses become Kestrova model glasses with the same
    nd and V (Code V's own fictitious dispersion model can differ away from
    the d line)."""
    if token.upper() == "AIR":
        return None
    if token.upper() == "REFL":  # Code V's own files: S r t REFL
        return "MIRROR"
    own = private.get(token.upper())
    if isinstance(own, ValueError):
        raise own
    if own is not None:
        return own
    if re.fullmatch(r"\d+(\.\d*)?:\d+(\.\d*)?", token):
        nd, vd = (float(v) for v in token.split(":"))
        return model_glass_name(nd, vd)
    m = re.fullmatch(r"(\d+)\.(\d+)", token)
    if m:
        return model_glass_name(
            1.0 + float("0." + m.group(1)), 100.0 * float("0." + m.group(2))
        )
    if re.fullmatch(r"\d{6}", token):
        nd_code, vd_code = int(token[:3]), int(token[3:])
        matches = [
            k
            for k, mat in MATERIALS.items()
            if mat.manufacturer not in ("Literature", "N/A")
            and mat.nd is not None
            and mat.vd is not None
            and round((mat.nd - 1.0) * 1000) == nd_code
            and round(mat.vd * 10) == vd_code
        ]
        if len(matches) == 1:
            return matches[0]
        warnings.append(
            f"Glass code {token} matches {len(matches)} catalog glasses; read as a "
            "model glass with that nd and V"
        )
        return model_glass_name(1.0 + nd_code / 1000, vd_code / 10)
    return _catalog_glass(token, warnings)


#: Surface parameters a Code V zoom row (ZOO <cmd> Sk ...) can carry, with
#: the factor from lens units ("len") or degrees ("deg") to Kestrova's SI.
_CODEV_ZOOM = {
    "radius": ("RDY", "len"),
    "thickness": ("THI", "len"),
    "conic": ("K", ""),
    "semi_diameter": ("CIR", "len"),
    "decenter_x": ("XDE", "len"),
    "decenter_y": ("YDE", "len"),
    "decenter_z": ("ZDE", "len"),
    "tilt_x": ("ADE", "deg"),
    "tilt_y": ("BDE", "deg"),
    "tilt_z": ("CDE", "deg"),
}
_CODEV_ZOOM_PARAM = {cmd: (name, kind) for name, (cmd, kind) in _CODEV_ZOOM.items()}
#: Kestrova keeps configuration names and weights, which Code V has no
#: command for here, in a comment line Code V ignores.
_KESTROVA_NOTE = "! KESTROVA"


def _zoom_fields(
    configs: list[list[FieldPoint]], ftype: str, warnings: list[str]
) -> tuple[list[FieldPoint], Optional[ZoomRow]]:
    """
    Field tables read per zoom position as Kestrova's one table plus a
    field_angle / object_height zoom row. Kestrova zooms the whole table by
    one factor (the tangent of the angle for angle fields, or the angle where
    it reaches 90 degrees), so positions must scale the first position's table
    uniformly; otherwise position 1 is used, with a warning.
    """
    base = configs[0]
    top = max((math.hypot(f.x, f.y) for f in base), default=0.0)
    if ftype == "paraxial_image_height" or top == 0:
        warnings.append(
            "Zoomed fields of this kind are not supported; position 1 is used"
        )
        return base, None
    if ftype == "angle" and any(is_wide(fields, ftype) for fields in configs):
        return _wide_zoom_fields(configs, warnings)
    scale = math.tan if ftype == "angle" else (lambda v: v)
    j = max(range(len(base)), key=lambda k: math.hypot(base[k].x, base[k].y))
    axis_ref = "x" if abs(base[j].x) > abs(base[j].y) else "y"
    values = []
    for fields in configs:
        r = scale(getattr(fields[j], axis_ref)) / scale(getattr(base[j], axis_ref))
        for f0, f in zip(base, fields):
            for axis in ("x", "y"):
                a, b = scale(getattr(f, axis)), r * scale(getattr(f0, axis))
                if abs(a - b) > 1e-12 * max(abs(a), abs(b), 1e-300):
                    warnings.append(
                        "Zoomed fields that do not scale the whole table together "
                        "are not supported; position 1 is used"
                    )
                    return base, None
        values.append(math.atan(r * math.tan(top)) if ftype == "angle" else r * top)
    name = "field_angle" if ftype == "angle" else "object_height"
    return base, ZoomRow(parameter=name, values=values)


def _wide_zoom_fields(
    configs: list[list[FieldPoint]], warnings: list[str]
) -> tuple[list[FieldPoint], Optional[ZoomRow]]:
    """_zoom_fields for angles that reach 90 degrees in some position."""
    base = configs[0]
    angles = [off_axis(f, "angle")[0] for f in base]
    j = max(range(len(base)), key=lambda k: angles[k])
    values = [off_axis(fields[j], "angle")[0] for fields in configs]
    for fields, value in zip(configs, values):
        table, kind = scaled(base, "angle", angles[j], value)
        for f0, f in zip(table, fields):
            a, ax, ay = off_axis(f0, kind)
            b, bx, by = off_axis(f, "angle")
            if math.hypot(a * ax - b * bx, a * ay - b * by) > 1e-12:
                warnings.append(
                    "Zoomed fields that do not scale the whole table together "
                    "are not supported; position 1 is used"
                )
                return base, None
    return base, ZoomRow(parameter="field_angle", values=list(values))


def _odd_order(key: str) -> Optional[int]:
    """The power of r an SPS ODD coefficient multiplies (Code V's table: C1
    is K, the conic, returned as 0; C2 .. C31 are AR1 .. AR30, the
    coefficients of r^1 .. r^30), or None for any other coefficient."""
    key = key.upper()
    if key in ("K", "C1"):
        return 0
    m = re.fullmatch(r"AR(\d+)", key) or re.fullmatch(r"C(\d+)", key)
    if m is None:
        return None
    n = int(m.group(1)) - (1 if key.startswith("C") else 0)
    return n if 1 <= n <= 30 else None


def _special_target(args: list[str], surfaces: list) -> tuple[Optional[int], list[str]]:
    """The surface an SPS / SCO / SCC command acts on (an explicit Sk, else
    the current surface) and the rest of its arguments."""
    if args and re.fullmatch(r"S\d+", args[0], re.IGNORECASE):
        return int(args[0][1:]) - 1, args[1:]  # Code V counts the object as S0
    return (len(surfaces) - 1 if surfaces else None), args


def _codev_aperture(
    args: list[str], surfaces: list[LensSurface], unit: float, warnings: list[str]
) -> None:
    """CIR [Sk] [qualifier] radius: with no qualifier the clear
    semi-aperture, with OBS a central obscuration of that radius. Others,
    such as EDG (an edge aperture, which Kestrova has no field for), are
    listed in the warnings and leave the surface unchanged."""
    i, rest = _special_target(args, surfaces)
    qual = rest[0].upper() if rest and rest[0][:1].isalpha() else ""
    values = rest[1:] if qual else rest
    command = " ".join(["CIR"] + args)
    if i is None or not 0 <= i < len(surfaces):
        warnings.append(f"{command}: no such surface; ignored")
    elif not values:
        warnings.append(f"Surface {i}: {command} has no radius; ignored")
    elif not qual:
        surfaces[i].semi_diameter = float(values[0]) * unit
    elif qual == "OBS":
        surfaces[i].obscuration_semi = float(values[0]) * unit
    elif qual == "EDG":
        warnings.append(
            f"Surface {i}: edge aperture CIR EDG {values[0]} not carried (Kestrova "
            "has no edge aperture); the clear aperture is unchanged"
        )
    else:
        warnings.append(f"Surface {i}: aperture CIR {qual} not interpreted; ignored")


def _apply_odd_surface(
    i: int, s: LensSurface, spec: dict, unit: float, warnings: list[str]
) -> None:
    """Set a surface read as Code V's SPS ODD: z = conic + sum AR_n r^n
    (n = 1 .. 30), with r divided by the normalization radius when it is
    neither 0 nor 1."""
    radius = spec["nradius"]
    if radius not in (0.0, 1.0):
        warnings.append(
            f"Surface {i}: SPS ODD normalization radius {radius} read as "
            "AR_n / NRADIUS^n (unnormalized coefficients)"
        )
    even: dict[int, float] = {}
    odd: dict[int, float] = {}
    for n, value in spec["terms"].items():
        if n == 0:
            s.conic = value
            continue
        if value == 0:
            continue
        a = value / unit ** (n - 1)
        if radius not in (0.0, 1.0):
            a /= radius**n
        if n in (1, 2):
            warnings.append(f"Surface {i}: the r^{n} asphere term is not supported")
        elif n % 2 == 0 and n <= 20:
            even[n] = a
        elif n % 2 == 1 and n <= 19:
            odd[n] = a
        else:
            warnings.append(f"Surface {i}: the r^{n} asphere term is not supported")
    s.aspheric_coefficients = [
        even.get(n, 0.0) for n in range(4, max(even, default=2) + 1, 2)
    ]
    s.odd_coefficients = [odd.get(n, 0.0) for n in range(3, max(odd, default=1) + 1, 2)]
    s.surface_type = "odd_asphere" if odd else ("even_asphere" if even else "standard")
    for n in spec["variables"]:
        name = "conic" if n == 0 else f"asphere_{n}"
        if n == 0 or n in even or n in odd:
            s.variables.append(name)
        else:
            warnings.append(f"Surface {i}: variable SPS ODD term r^{n} not supported")


def read_codev(text: str) -> LensFileResult:
    """Read a Code V sequence file."""
    unit = 1e-3
    warnings: list[str] = []
    skipped: dict[str, int] = {}
    name = ""
    wavelengths: list[float] = []
    weights: Optional[list[float]] = None
    reference = 0
    aperture: Optional[tuple[str, float]] = None
    fx: list[float] = []
    fy: list[float] = []
    ftype = "angle"
    fweights: list[float] = []
    vig: dict[str, list[float]] = {}
    object_distance: Optional[float] = 0.0
    seen_object = False
    surfaces: list[LensSurface] = []
    decenter: dict[str, float] = {}
    image_solve = False
    variables: list[tuple[str, int]] = []
    n_zoom = 1
    zoom_data: list[tuple[str, str, list[str]]] = []
    zoom_variables: set[tuple[str, int]] = set()
    zoom_names: list[str] = []
    zoom_weights: Optional[list[float]] = None
    special: dict[int, dict] = {}  # SPS ODD surfaces: nradius, terms, variables
    private: dict[str, Union[str, ValueError]] = {}  # private catalog (PRV)
    private_wavelengths: list[float] = []
    radius_mode = True  # RDM Y (radii) unless the file sets RDM N (curvatures)
    in_private = False

    def flush_decenter():
        """Turn decenters given on the current (dummy) surface into a
        coordinate break row."""
        if not decenter or not surfaces:
            return
        s = surfaces[-1]
        if s.radius != 0 or s.material not in (None, _medium_before(len(surfaces) - 1)):
            warnings.append(
                f"Decenter on a powered surface {len(surfaces) - 1} is not supported; "
                "ignored"
            )
        else:
            s.surface_type = "coordinate_break"
            s.material = None
            for key, attr in (
                ("XDE", "decenter_x"),
                ("YDE", "decenter_y"),
                ("ZDE", "decenter_z"),
            ):
                setattr(s, attr, decenter.get(key, 0.0) * unit)
            for key, attr in (("ADE", "tilt_x"), ("BDE", "tilt_y"), ("CDE", "tilt_z")):
                setattr(s, attr, math.radians(decenter.get(key, 0.0)))
        decenter.clear()

    def _medium_before(i: int) -> Optional[str]:
        return surfaces[i - 1].material if i > 0 else None

    # "&" at the end of a line continues it on the next
    for raw in re.sub(r"&[ \t]*\r?\n", " ", text).splitlines():
        if raw.strip().upper().startswith(_KESTROVA_NOTE):
            note = shlex.split(raw.strip()[len(_KESTROVA_NOTE) :])
            if note and note[0].upper() == "ZOOM-NAMES":
                zoom_names = note[1:]
            elif note and note[0].upper() == "ZOOM-WEIGHTS":
                zoom_weights = [float(v) for v in note[1:]]
            continue
        line = raw.split("!")[0].strip()
        if in_private:  # PRV ... END: a private catalog of index tables
            for row in (shlex.split(part) for part in line.split(";")):
                if not row:
                    continue
                if row[0].upper() == "END":
                    in_private = False
                elif row[0].upper() == "PWL":
                    private_wavelengths = [float(v) * 1e-9 for v in row[1:]]
                else:
                    private[row[0].upper()] = _private_glass(
                        row[0], row[1:], private_wavelengths
                    )
            continue
        if line.upper().split()[:1] == ["PRV"]:
            in_private = True
            continue
        for stmt in (st.strip() for st in line.split(";")):
            if not stmt:
                continue
            tok = shlex.split(stmt)
            cmd, args = tok[0].upper(), tok[1:]
            if cmd in ("LEN", "LENS", "GO"):
                continue
            if cmd == "ZOO":
                if len(args) == 1 and args[0].isdigit():
                    n_zoom = int(args[0])
                elif args:
                    # a qualifier (Sk, Fj, ...) starts with a letter, a value not
                    qual = args[1] if len(args) > 1 and args[1][0].isalpha() else ""
                    zoom_data.append(
                        (args[0].upper(), qual.upper(), args[2:] if qual else args[1:])
                    )
                continue
            if cmd == "TITLE":
                name = " ".join(args)
            elif cmd == "DIM":
                unit = _CODEV_UNITS[args[0].upper()[0]]
            elif cmd == "WL":
                wavelengths = [float(a) * 1e-9 for a in args]
            elif cmd == "WTW":
                weights = [float(a) for a in args]
            elif cmd == "REF":
                reference = int(args[0]) - 1
            elif cmd in _CODEV_APERTURE:
                aperture = _codev_aperture_value(cmd, float(args[0]), unit)
            elif cmd in ("YAN", "XAN"):
                ftype = "angle"
                vals = [math.radians(float(a)) for a in args]
                (fy if cmd == "YAN" else fx)[:] = vals
            elif cmd in ("YOB", "XOB", "YIM", "XIM"):
                ftype = (
                    "object_height" if cmd.endswith("OB") else "paraxial_image_height"
                )
                vals = [float(a) * unit for a in args]
                (fy if cmd.startswith("Y") else fx)[:] = vals
            elif cmd == "WTF":
                fweights = [float(a) for a in args]
            elif cmd in ("VUY", "VLY", "VUX", "VLX"):
                vig[cmd] = [float(a) for a in args]
            elif cmd == "RDM":
                radius_mode = not (args and args[0].upper().startswith("N"))
            elif cmd in ("SO", "S0"):
                seen_object = True
                t = float(args[1]) if len(args) > 1 else _INFINITY
                object_distance = None if abs(t) >= _INFINITY else t * unit
            elif cmd == "STO" and (not args or re.fullmatch(r"S\d+", args[0], re.I)):
                # STO [Sk]: the current (or the given) surface is the stop
                k = int(args[0][1:]) - 1 if args else len(surfaces) - 1
                if 0 <= k < len(surfaces):
                    for j, other in enumerate(surfaces):
                        other.is_stop = j == k
                else:
                    warnings.append(f"STO {' '.join(args)}: no such surface")
            elif cmd in ("S", "STO", "SI") or re.fullmatch(r"S\d+", cmd):
                # S [r t [glass]]; Sk with k the next surface; Kestrova's
                # earlier files also wrote STO r t [glass]
                flush_decenter()
                if cmd == "SI":
                    if args and float(args[0]) != 0:
                        warnings.append(
                            "The image surface is curved; Kestrova's image is flat"
                        )
                    continue
                if cmd not in ("S", "STO") and int(cmd[1:]) != len(surfaces) + 1:
                    warnings.append(
                        f"{cmd}: only the next surface can be entered by number; "
                        "ignored"
                    )
                    continue
                r = float(args[0]) if args else 0.0
                if not radius_mode:  # curvature mode (RDM N): r is a curvature
                    r = 1.0 / r if r else 0.0
                t = float(args[1]) if len(args) > 1 else 0.0
                glass = (
                    _codev_glass_from_file(args[2], warnings, private)
                    if len(args) > 2
                    else None
                )
                surfaces.append(
                    LensSurface(
                        label=f"S{len(surfaces) + 1}",
                        radius=r * unit,
                        thickness=t * unit,
                        material=glass,
                        is_stop=(cmd == "STO"),
                    )
                )
            elif cmd == "ASP" and surfaces:
                surfaces[-1].surface_type = "even_asphere"
            elif cmd == "K" and surfaces:
                surfaces[-1].conic = float(args[0])
            elif cmd in tuple(_ASPHERE_LETTERS) and surfaces and len(cmd) == 1:
                k = _ASPHERE_LETTERS.index(cmd)
                coeffs = list(surfaces[-1].aspheric_coefficients)
                while len(coeffs) <= k:
                    coeffs.append(0.0)
                coeffs[k] = float(args[0]) / unit ** (2 * k + 3)
                surfaces[-1].aspheric_coefficients = coeffs
                surfaces[-1].surface_type = "even_asphere"
            elif cmd in ("SPS", "SCO", "SCC"):
                i, rest = _special_target(args, surfaces)
                if cmd == "SPS" and i is not None and rest and rest[0].upper() == "ODD":
                    special[i] = {
                        "nradius": float(rest[1]) if len(rest) > 1 else 0.0,
                        "terms": {},
                        "variables": [],
                    }
                elif cmd != "SPS" and i in special and len(rest) >= 2:
                    key = rest[0].upper()
                    n = _odd_order(key)
                    if cmd == "SCO" and key in ("C33", "NRADIUS"):
                        special[i]["nradius"] = float(rest[1])
                    elif n is None:
                        warnings.append(
                            f"Surface {i}: SPS ODD coefficient {key} not interpreted"
                        )
                    elif cmd == "SCO":
                        special[i]["terms"][n] = float(rest[1])
                    elif float(rest[1]) == 0:
                        special[i]["variables"].append(n)
                else:
                    label = cmd + (
                        " " + rest[0].upper() if cmd == "SPS" and rest else ""
                    )
                    skipped[label] = skipped.get(label, 0) + 1
            elif cmd == "CIR" and surfaces:
                _codev_aperture(args, surfaces, unit, warnings)
            elif cmd == "REFL" and surfaces:
                surfaces[-1].material = "MIRROR"
            elif cmd == "PIM":
                image_solve = True
            elif (
                cmd in ("CCY", "THC")
                and len(args) >= 3
                and args[1].upper().startswith("Z")
            ):
                if float(args[2]) == 0:  # a zoomed variable (one per position)
                    zoom_variables.add((cmd, int(args[0].upper().lstrip("S"))))
            elif cmd in ("CCY", "THC") and len(args) >= 2:
                if float(args[1]) == 0:
                    variables.append((cmd, int(args[0].upper().lstrip("S"))))
            elif cmd in ("XDE", "YDE", "ZDE", "ADE", "BDE", "CDE"):
                decenter[cmd] = float(args[0])
            else:
                skipped[cmd] = skipped.get(cmd, 0) + 1
    flush_decenter()
    if not seen_object:
        # Code V starts every lens with an object surface; its files often
        # leave it out when the object is at infinity
        warnings.append("No object surface (SO) in the file: the object is at infinity")
        object_distance = None
    # no SI: Code V always has an image surface; its files leave a flat one out
    for i, spec in sorted(special.items()):
        if 0 <= i < len(surfaces):
            _apply_odd_surface(i, surfaces[i], spec, unit, warnings)
    for cmd, n in sorted(skipped.items()):
        warnings.append(f"Code V command {cmd} not interpreted ({n}x)")
    for cmd, k in variables:
        i = k - 1  # Code V counts the object as surface 0
        if not 0 <= i < len(surfaces):
            warnings.append(f"{cmd} S{k}: no such surface")
            continue
        surfaces[i].variables.append("radius" if cmd == "CCY" else "thickness")
    if image_solve and surfaces:
        last = surfaces[-1]
        if "thickness" in last.variables:
            last.variables.remove("thickness")
            warnings.append(
                f"Surface {len(surfaces) - 1}: thickness is both solved (PIM) and "
                "variable; kept the solve"
            )
        last.solves["thickness"] = Solve(kind="marginal_height")
    n = max(len(fx), len(fy))
    fields = []
    for k in range(n):
        f = FieldPoint(
            x=fx[k] if k < len(fx) else 0.0,
            y=fy[k] if k < len(fy) else 0.0,
            weight=fweights[k] if k < len(fweights) else 1.0,
        )
        for key, attr in (
            ("VUY", "vuy"),
            ("VLY", "vly"),
            ("VUX", "vux"),
            ("VLX", "vlx"),
        ):
            if key in vig and k < len(vig[key]):
                setattr(f, attr, vig[key][k])
        fields.append(f)
    extra: dict[str, Any] = {}
    if n_zoom > 1:
        rows, object_distance, aperture, fields = _codev_zoom_rows(
            n_zoom,
            zoom_data,
            zoom_variables,
            surfaces,
            unit,
            object_distance,
            aperture,
            ftype,
            fields,
            warnings,
        )
        names = zoom_names if len(zoom_names) == n_zoom else []
        extra = {
            "configuration_names": names or [f"Z{k + 1}" for k in range(n_zoom)],
            "zoom": rows,
        }
        if zoom_weights is not None and len(zoom_weights) == n_zoom:
            extra["configuration_weights"] = zoom_weights
    elif zoom_data:
        warnings.append("ZOO data without a number of zoom positions (ZOO n) ignored")
    result = _finish(
        surfaces,
        object_distance,
        wavelengths,
        weights,
        reference,
        aperture,
        ftype,
        fields,
        name,
        warnings,
        extra,
    )
    if result.lens.working_f_number is not None and not _image_in_air(result.lens):
        warnings.append(
            "FNO with an image that is not in air: read as 1 / (2 n' tan U'), "
            "the index included. Check the aperture"
        )
    return result


def _codev_zoom_rows(
    n: int,
    zoom_data: list[tuple[str, str, list[str]]],
    zoom_variables: set[tuple[str, int]],
    surfaces: list[LensSurface],
    unit: float,
    object_distance: Optional[float],
    aperture: Optional[tuple[str, float]],
    ftype: str,
    fields: list[FieldPoint],
    warnings: list[str],
) -> tuple[
    list[ZoomRow],
    Optional[float],
    Optional[tuple[str, float]],
    list[FieldPoint],
]:
    """Kestrova's zoom table from Code V's ZOO rows. Each surface row also
    sets the surface's own value to position 1's, as Code V shows it."""
    rows: list[ZoomRow] = []
    per_field: dict[tuple[str, int], list[float]] = {}
    for cmd, qual, raw_vals in zoom_data:
        if raw_vals and raw_vals[0][:1].isalpha():  # ZOO CIR Sk EDG ...
            warnings.append(
                f"Code V zoom row ZOO {cmd} {qual} {raw_vals[0].upper()} not "
                "interpreted"
            )
            continue
        if len(raw_vals) < n:
            warnings.append(
                f"ZOO {cmd} {qual}: fewer values than zoom positions; ignored"
            )
            continue
        vals = [float(v) for v in raw_vals[:n]]
        if cmd == "THI" and qual == "S0":
            dists = [None if abs(v) >= _INFINITY else v * unit for v in vals]
            rows.append(ZoomRow(parameter="object_distance", values=dists))
            object_distance = dists[0]
        elif cmd in _CODEV_APERTURE and not qual:
            given = [_codev_aperture_value(cmd, v, unit) for v in vals]
            rows = [r for r in rows if r.parameter not in APERTURE_KINDS]
            rows.append(ZoomRow(parameter=given[0][0], values=[v for _, v in given]))
            aperture = given[0]
        elif cmd in ("YAN", "XAN", "YOB", "XOB") and re.fullmatch(r"F\d+", qual):
            per_field[(cmd[0], int(qual[1:]) - 1)] = vals
        elif cmd in _CODEV_ZOOM_PARAM and re.fullmatch(r"S\d+", qual):
            i = int(qual[1:]) - 1
            if not 0 <= i < len(surfaces):
                warnings.append(f"ZOO {cmd} {qual}: no such surface")
                continue
            param, kind = _CODEV_ZOOM_PARAM[cmd]
            if kind == "len":
                vals = [v * unit for v in vals]
            elif kind == "deg":
                vals = [math.radians(v) for v in vals]
            setattr(surfaces[i], param, vals[0])
            var = {"radius": "CCY", "thickness": "THC"}.get(param)
            rows.append(
                ZoomRow(
                    surface=i,
                    parameter=param,
                    values=list[Optional[float]](vals),
                    variable=(var, i + 1) in zoom_variables,
                )
            )
        else:
            warnings.append(
                f"Code V zoom row ZOO {cmd} {qual} not interpreted".rstrip()
            )
    if per_field and (ftype == "angle") != (object_distance is None):
        warnings.append(
            "Zoomed fields are supported as angles with the object at infinity or "
            "object heights with a finite object; position 1 is used"
        )
    elif per_field:
        to_si = math.radians if ftype == "angle" else (lambda v: v * unit)
        configs = []
        for k in range(n):
            table = []
            for j, f in enumerate(fields):
                xs, ys = per_field.get(("X", j)), per_field.get(("Y", j))
                table.append(
                    f.model_copy(
                        update={
                            "x": to_si(xs[k]) if xs else f.x,
                            "y": to_si(ys[k]) if ys else f.y,
                        }
                    )
                )
            configs.append(table)
        fields, row = _zoom_fields(configs, ftype, warnings)
        if row is not None:
            rows.append(row)
    return rows, object_distance, aperture, fields


_TYPE_NAMES = {
    "q_asphere": "Q-type asphere",
    "toroid": "toroid",
    "zernike": "Zernike",
    "xy_polynomial": "XY polynomial",
    "diffractive": "diffractive",
}


def _unwritten(
    i: int, s, fmt: str, supported: tuple, warnings: list, obscuration: bool = False
) -> None:
    """Warn about a surface type or clear aperture the format does not get:
    the surface is written as its base conic and a circular aperture
    (keeping a central obscuration when the format takes one)."""
    if s.surface_type in _TYPE_NAMES and s.surface_type not in supported:
        warnings.append(
            f"Surface {i}: {_TYPE_NAMES[s.surface_type]} terms are not written to "
            f"{fmt} files (written as its base conic)"
        )
    if s.aperture_shape != "circular" or (s.obscuration_semi and not obscuration):
        warnings.append(
            f"Surface {i}: the obscuration / {s.aperture_shape} aperture is not "
            f"written to {fmt} files"
        )


def _field_table(lens: LensData) -> tuple[str, list[FieldPoint]]:
    """The field type and table a file gets (the default 0, 0.7, 1 table
    when the lens has none)."""
    ftype = lens.field_type or (
        "angle" if lens.object_distance is None else "object_height"
    )
    fields = lens.fields
    if fields is None:
        top = lens.field_angle if lens.object_distance is None else lens.object_height
        part = relative_angle(top, 0.7) if ftype == "angle" else 0.7 * top
        fields = (
            [FieldPoint(y=0.0), FieldPoint(y=part), FieldPoint(y=top)]
            if top
            else [FieldPoint()]
        )
    return ftype, fields


def _fields_for_file(lens: LensData, fmt: str, warnings: list[str]) -> LensData:
    """The lens with its angle fields as a lens file gives them, the angles of
    their direction tangents. Fields those cannot state are left out."""
    if lens.object_distance is not None:
        return lens
    if lens.fields and lens.field_type in ANGLE_TYPES:
        lost = set()
        for k in range(lens.num_configurations):
            one = configured(lens, k) if lens.num_configurations > 1 else lens
            assert one.fields is not None and one.field_type is not None
            for i, f in enumerate(one.fields):
                try:
                    as_type(f, one.field_type, "angle")
                except ValueError:
                    lost.add(i)
        kept = [
            as_type(f, lens.field_type, "angle")
            for i, f in enumerate(lens.fields)
            if i not in lost
        ]
        if lost:
            names = ", ".join(str(i + 1) for i in sorted(lost))
            warnings.append(
                f"Field{'s' if len(lost) > 1 else ''} {names} not written: {fmt} "
                "files give fields as direction tangents, which cannot state 90 "
                "degrees or more off axis in both x and y"
            )
        elif lens.field_type != "angle":
            warnings.append(
                "The polar field angles are written as the angles of their "
                "direction tangents (the same directions)"
            )
        lens = lens.model_copy(
            update={"fields": kept or [FieldPoint()], "field_type": "angle"}
        )
    reaches = [lens.field_angle] + [
        v
        for r in lens.zoom
        if r.surface is None and r.parameter == "field_angle"
        for v in r.values
        if v is not None
    ]
    if lens.fields:
        # the table, not the field angle, is what is written
        tables = [
            configured(lens, k) if lens.num_configurations > 1 else lens
            for k in range(lens.num_configurations)
        ]
        reaches = [
            off_axis(f, "angle")[0]
            for one in tables
            for f in one.fields or []
            if one.field_type in (None, "angle")
        ]
    if any(abs(a) >= WIDE_FIELD for a in reaches):
        warnings.append(
            f"Fields of 90 degrees or more are written to the {fmt} file as they "
            "are. Kestrova reads them back; other programs may not take them"
        )
    return lens


def _codev_aperture_command(kind: str) -> str:
    if kind == "image_f_number":  # only written where FNO is the same number
        return "FNO"
    return next(c for c, k in _CODEV_APERTURE.items() if k == kind)


def _codev_zoom(
    lens: LensData, conv_field, ycmd: str, xcmd: str, warnings: list[str]
) -> tuple[list[str], list[str]]:
    """Code V ZOO rows for the zoom table, and its zoomed variables."""
    n = lens.num_configurations
    mm = 1e3
    lines: list[str] = []
    variables: list[str] = []
    for row in lens.zoom:
        if row.surface is None:
            if row.parameter == "object_distance":
                lines.append(
                    "ZOO THI S0 "
                    + " ".join(
                        "1.0E+20" if v is None else _num(v * mm) for v in row.values
                    )
                )
            elif row.parameter in APERTURE_KINDS:
                cmd = _codev_aperture_command(row.parameter)
                scale = mm if cmd == "EPD" else 1.0
                lines.append(
                    f"ZOO {cmd} "
                    + " ".join(_num(v * scale) for v in row.values if v is not None)
                )
            continue  # zoomed fields: written per field below
        spec = _CODEV_ZOOM.get(row.parameter)
        if spec is None:
            warnings.append(
                f"Surface {row.surface}: zoomed {row.parameter} is not written to "
                "Code V files (configuration 1's value is)"
            )
            continue
        cmd, kind = spec
        conv = {"len": lambda v: v * mm, "deg": math.degrees}.get(kind, float)
        lines.append(
            f"ZOO {cmd} S{row.surface + 1} "
            + " ".join(_num(conv(v)) for v in row.values if v is not None)
        )
        if row.variable:
            var = {"radius": "CCY", "thickness": "THC"}.get(row.parameter)
            if var is None:
                warnings.append(
                    f"Surface {row.surface}: zoomed variable {row.parameter} has no "
                    "Code V equivalent here"
                )
            else:
                variables += [f"{var} S{row.surface + 1} Z{k + 1} 0" for k in range(n)]
    per_config = [_field_table(configured(lens, k)) for k in range(n)]
    tables = [fields for _, fields in per_config]
    if any(ftype != per_config[0][0] for ftype, _ in per_config):
        warnings.append(
            "The field type changes between configurations (angles at infinity, "
            "object heights at a finite distance); configuration 1's fields are "
            "written for every configuration"
        )
    elif any(t != tables[0] for t in tables[1:]):
        for j in range(len(tables[0])):
            if any(t[j].x for t in tables):
                lines.append(
                    f"ZOO {xcmd} F{j + 1} "
                    + " ".join(_num(conv_field(t[j].x)) for t in tables)
                )
            lines.append(
                f"ZOO {ycmd} F{j + 1} "
                + " ".join(_num(conv_field(t[j].y)) for t in tables)
            )
    return lines, variables


def _configuration_warning(lens: LensData) -> list[str]:
    if lens.num_configurations > 1:
        return [
            f"Only configuration 1 of {lens.num_configurations} is written "
            "(the zoom table is not)"
        ]
    return []


def _targets_warning(lens: LensData) -> list[str]:
    """The merit function and constraints have no place in a lens file."""
    lost = [
        f"{len(targets)} {name}{'s' if len(targets) > 1 else ''}"
        for name, targets in (
            ("constraint", lens.constraints),
            ("merit operand", lens.merit.operands),
            ("Python target", lens.python_targets),
        )
        if targets
    ]
    if not lost:
        return []
    *others, last = lost
    listed = f"{', '.join(others)} and {last}" if others else last
    return [f"{listed} not written (a Kestrova project keeps them)"]


def write_codev(lens: LensData) -> tuple[str, list[str]]:
    """A Code V sequence file of the lens (millimetres) and the warnings.
    A zoom lens is written with its zoom table (ZOO rows); the surfaces
    and system data carry configuration 1's values."""
    warnings: list[str] = _targets_warning(lens)
    lens, _, moved = with_coordinate_breaks(lens, decenter_first=True)
    warnings += moved
    n_zoom = lens.num_configurations
    held = ["object_na", "image_na"]
    if _image_in_air(lens):
        held.append("working_f_number")
        distances = [lens.object_distance] + [
            d for r in lens.zoom if r.parameter == "object_distance" for d in r.values
        ]
        if all(d is None for d in distances):
            held.append("image_f_number")  # FNO is then the same number
    lens = _aperture_for_file(lens, tuple(held), "Code V", warnings)
    lens = _fields_for_file(lens, "Code V", warnings)
    zoomed = lens
    if n_zoom > 1:
        lens = configured(lens, 0).model_copy(update={"name": zoomed.name})
    resolved = resolve(lens, fill_apertures=False)
    mm = 1e3
    wl = lens.wavelengths
    lines = [
        "LEN NEW",
        "RDM Y",
        f"TITLE '{lens.name or 'Kestrova design'}'",
        "DIM M",
    ]
    if n_zoom > 1:
        lines.append(f"ZOO {n_zoom}")
        lines.append(
            f"{_KESTROVA_NOTE} ZOOM-NAMES {shlex.join(zoomed.configuration_names)}"
        )
        if zoomed.configuration_weights is not None:
            lines.append(
                f"{_KESTROVA_NOTE} ZOOM-WEIGHTS "
                + " ".join(_num(w) for w in zoomed.configuration_weights)
            )
    lines.append("WL " + " ".join(_num(w * 1e9) for w in wl))
    if lens.wavelength_weights:
        lines.append("WTW " + " ".join(_num(w) for w in lens.wavelength_weights))
    lines.append(f"REF {_default_wavelength_index(lens) + 1}")
    aperture = aperture_of(lens)
    if aperture is not None:
        cmd = _codev_aperture_command(aperture[0])
        lines.append(f"{cmd} {_num(aperture[1] * (mm if cmd == 'EPD' else 1.0))}")
    private = _codev_private_names(lens)
    lines += _codev_private_catalog(private, lens, warnings)
    ftype, fields = _field_table(lens)

    def conv(v: float) -> float:
        return math.degrees(v) if ftype == "angle" else v * mm

    if ftype == "angle":
        ycmd, xcmd = "YAN", "XAN"
    else:
        ycmd, xcmd = ("YOB", "XOB") if ftype == "object_height" else ("YIM", "XIM")
    if any(f.x for f in fields):
        lines.append(xcmd + " " + " ".join(_num(conv(f.x)) for f in fields))
    lines.append(ycmd + " " + " ".join(_num(conv(f.y)) for f in fields))
    if any(f.weight != 1 for f in fields):
        lines.append("WTF " + " ".join(_num(f.weight) for f in fields))
    for key in ("vuy", "vly", "vux", "vlx"):
        vals = [getattr(f, key) for f in fields]
        if any(vals):
            lines.append(key.upper() + " " + " ".join(_num(v) for v in vals))
    lines.append(
        "SO 0.0 1.0E+20"
        if lens.object_distance is None
        else f"SO 0.0 {_num(lens.object_distance * mm)}"
    )
    keep: set[tuple[int, str]] = set()
    variables = []
    n = len(resolved.surfaces)
    zoomed_params = {(row.surface, row.parameter) for row in zoomed.zoom}
    for i, (s, src) in enumerate(zip(resolved.surfaces, lens.surfaces)):
        if s.surface_type == "paraxial":
            raise ValueError(
                f"Surface {i}: Code V has no paraxial (ideal lens) surface; "
                "export to Zemax or replace it with real surfaces"
            )
        if s.surface_type == "component":
            raise ValueError(f"Surface {i}: a component surface cannot be written")
        if s.surface_type == "coordinate_break":
            lines.append(f"S 0.0 {_num(s.thickness * mm)}")
            if s.is_stop:
                lines.append("  STO")
            for key, attr, scale in (
                ("XDE", "decenter_x", mm),
                ("YDE", "decenter_y", mm),
                ("ZDE", "decenter_z", mm),
            ):
                if getattr(s, attr) or (i, attr) in zoomed_params:
                    lines.append(f"  {key} {_num(getattr(s, attr) * scale)}")
            for key, attr in (("ADE", "tilt_x"), ("BDE", "tilt_y"), ("CDE", "tilt_z")):
                if getattr(s, attr) or (i, attr) in zoomed_params:
                    lines.append(f"  {key} {_num(math.degrees(getattr(s, attr)))}")
            continue
        _unwritten(i, s, "Code V", (), warnings, obscuration=True)
        glass = _glass_for_file(s.material, warnings)
        g = "" if glass in (None, "MIRROR") else " " + _codev_glass_name(glass, private)
        lines.append(f"S {_num(s.radius * mm)} {_num(s.thickness * mm)}{g}")
        if s.is_stop:
            lines.append("  STO")
        if glass == "MIRROR":
            lines.append("  REFL")
        odd = s.surface_type == "odd_asphere" and any(s.odd_coefficients)
        aspheric = (
            not odd
            and s.surface_type in ("even_asphere", "odd_asphere")
            and any(s.aspheric_coefficients)
        )
        if odd:
            # Code V's odd polynomial: SCO C1 is K, C(n+1) is AR_n (r^n), in
            # lens units; a normalization radius of 0 means none
            lines.append("  SPS ODD 0.0")
            terms = {0: s.conic}
            terms.update(zip(range(4, 22, 2), s.aspheric_coefficients))
            terms.update(zip(range(3, 21, 2), s.odd_coefficients))
            for order, a in sorted(terms.items()):
                if a:
                    lines.append(
                        f"  SCO C{order + 1} {_num(a * (1e-3) ** max(order - 1, 0))}"
                    )
            for v in src.variables:
                if v == "conic" or v.startswith("asphere_"):
                    order = 0 if v == "conic" else int(v.split("_")[1])
                    lines.append(f"  SCC C{order + 1} 0")
        if aspheric:
            lines.append("  ASP")
        if s.conic and not odd:
            lines.append(f"  K {_num(s.conic)}")
        if aspheric:
            coeffs = s.aspheric_coefficients
            if len(coeffs) > len(_ASPHERE_LETTERS):
                warnings.append(f"Surface {i}: terms beyond r^20 dropped")
            for k, a in enumerate(coeffs[: len(_ASPHERE_LETTERS)]):
                if a:
                    lines.append(
                        f"  {_ASPHERE_LETTERS[k]} {_num(a * (1e-3) ** (2 * k + 3))}"
                    )
        if src.semi_diameter is not None and not src.semi_diameter_auto:
            lines.append(f"  CIR {_num(src.semi_diameter * mm)}")
        if src.obscuration_semi and src.aperture_shape == "circular":
            lines.append(f"  CIR OBS {_num(src.obscuration_semi * mm)}")
        solve = src.solves.get("thickness")
        if (
            i == n - 1
            and solve
            and solve.kind == "marginal_height"
            and solve.target == 0
        ):
            lines.append("  PIM")
            keep.add((i, "thickness"))
        for v in src.variables:
            if v in ("radius", "thickness"):
                variables.append(f"{'CCY' if v == 'radius' else 'THC'} S{i + 1} 0")
            elif odd and (v == "conic" or v.startswith("asphere_")):
                continue  # written above as SCC
            else:
                warnings.append(
                    f"Surface {i}: variable {v} has no Code V equivalent here"
                )
    lines.append("SI 0.0 0.0")
    if n_zoom > 1:
        zoom_lines, zoom_variables = _codev_zoom(zoomed, conv, ycmd, xcmd, warnings)
        lines += zoom_lines
        variables += zoom_variables
    lines += variables
    lines.append("GO")
    warnings += _solve_warnings(lens, keep)
    return "\n".join(lines) + "\n", warnings


# =============================================================================
# Zemax
# =============================================================================


def _zemax_glass_from_file(args: list[str], warnings: list[str]) -> Optional[str]:
    name = args[0]
    if name.upper() == "MIRROR":
        return "MIRROR"
    if name == "___BLANK":
        return model_glass_name(float(args[3]), float(args[4]))
    return _catalog_glass(name, warnings)


#: Zemax keywords with nothing for Kestrova's prescription (file and
#: display settings).
_ZEMAX_QUIET = {"VERS", "MODE", "NOTE", "GCAT", "BLNK", "MOFF", "RAIM"}


def _zemax_aperture(rs: dict, s: LensSurface, unit: float, no_aperture: bool) -> None:
    """The clear aperture of a surface read from a Zemax file. OpticStudio
    clips rays only at a surface aperture: CLAP min max (a circular
    aperture, min > 0 obscuring the centre) or FLAP (floating at the
    semi-diameter). A semi-diameter alone, fixed or automatic, is drawn but
    does not clip, so it reads as automatic, except at the stop when no
    aperture is given (the stop's size is then the aperture) and in
    Kestrova's earlier files, which wrote the clear aperture as DIAM alone."""
    if rs["clap"] is not None:
        low, high = rs["clap"]
        s.semi_diameter = high * unit
        if low > 0:
            s.obscuration_semi = low * unit
    elif rs["diam"] is not None and (
        rs["flap"] or rs["diam_legacy"] or (rs["stop"] and no_aperture)
    ):
        s.semi_diameter = rs["diam"] * unit


def decode_lens_file(raw: bytes) -> str:
    """The text of a lens file: UTF-16 with a byte-order mark (as
    OpticStudio saves), UTF-8, else Windows-1252 (older OpticStudio)."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    if "\x00" in text:
        raise ValueError("The file is not a text lens file")
    return text


def read_zemax(text: str) -> LensFileResult:
    """Read a Zemax OpticStudio sequential lens file (text .zmx)."""
    unit = 1e-3
    warnings: list[str] = []
    skipped: dict[str, int] = {}
    name = ""
    waves: dict[int, tuple[float, float]] = {}
    primary = 1
    aperture: Optional[tuple[str, float]] = None
    ftype = "angle"
    n_fields: Optional[int] = None  # FTYP's counts: the slots in use
    n_waves: Optional[int] = None
    fx: list[float] = []
    fy: list[float] = []
    fw: list[float] = []
    vd: dict[str, list[float]] = {"VDXN": [], "VDYN": [], "VCXN": [], "VCYN": []}
    raw_surfaces: list[dict] = []
    current: Optional[dict] = None
    for raw in text.splitlines():
        tok = raw.split()
        if not tok:
            continue
        key, args = tok[0].upper(), tok[1:]
        if key == "SURF":
            current = {
                "index": int(args[0]),
                "type": "STANDARD",
                "curv": 0.0,
                "coni": 0.0,
                "parm": {},
                "disz": 0.0,
                "glass": None,
                "diam": None,
                "diam_fixed": False,
                "diam_legacy": False,
                "clap": None,
                "flap": False,
                "coat": None,
                "hidden": False,
                "stop": False,
                "comm": "",
            }
            raw_surfaces.append(current)
        elif current is not None and key in (
            "TYPE",
            "CURV",
            "CONI",
            "PARM",
            "DISZ",
            "GLAS",
            "DIAM",
            "STOP",
            "COMM",
            "CLAP",
            "FLAP",
            "COAT",
            "HIDE",
            "MEMA",
            "OEMA",
        ):
            if key == "TYPE":
                current["type"] = args[0].upper()
            elif key == "CURV":
                current["curv"] = float(args[0])
            elif key == "CONI":
                current["coni"] = float(args[0])
            elif key == "PARM":
                current["parm"][int(args[0])] = float(args[1])
            elif key == "DISZ":
                current["disz"] = (
                    math.inf if args[0].upper() == "INFINITY" else float(args[0])
                )
            elif key == "GLAS":
                current["glass"] = _zemax_glass_from_file(args, warnings)
            elif key == "DIAM":
                # DIAM value [0 automatic | 1 fixed] ...; Kestrova's own
                # earlier files wrote the value alone, as a clear aperture
                current["diam"] = float(args[0])
                current["diam_fixed"] = len(args) > 1 and args[1] == "1"
                current["diam_legacy"] = len(args) == 1
            elif key == "CLAP":  # circular aperture: min max
                current["clap"] = (float(args[0]), float(args[1]))
            elif key == "FLAP":  # floating aperture at the semi-diameter
                current["flap"] = True
            elif key == "COAT":
                current["coat"] = " ".join(args)
            elif key == "HIDE":
                current["hidden"] = any(a not in ("0", "0.0") for a in args)
            elif key in ("MEMA", "OEMA"):
                pass  # mechanical semi-aperture and its margin: drawing only
            elif key == "STOP":
                current["stop"] = True
            elif key == "COMM":
                current["comm"] = " ".join(args)
        elif key == "NAME":
            name = " ".join(args)
        elif key == "UNIT":
            unit = _ZEMAX_UNITS[args[0].upper()]
        elif key == "ENPD":
            aperture = ("entrance_pupil_diameter", float(args[0]))
        elif key in ("FNUM", "OBNA"):
            flag = int(float(args[1])) if len(args) > 1 else 0
            value = float(args[0])
            if key == "FNUM":
                aperture = ("working_f_number" if flag else "image_f_number", value)
            elif flag:  # half angle of the object cone in degrees; object in air
                aperture = ("object_na", math.sin(math.radians(value)))
            else:
                aperture = ("object_na", value)
        elif key == "WAVM":
            waves[int(args[0])] = (
                float(args[1]) * 1e-6,
                float(args[2]) if len(args) > 2 else 1.0,
            )
        elif key == "PWAV":
            primary = int(args[0])
        elif key == "FTYP":
            # FTYP type ? fields wavelengths ...: the counts say how many of
            # the field and wavelength slots are in use
            code = int(args[0])
            ftype = {
                0: "angle",
                1: "object_height",
                2: "paraxial_image_height",
                3: "paraxial_image_height",
            }.get(code, "angle")
            if code == 3:
                warnings.append(
                    "Zemax field type 3 (real image height) read as paraxial "
                    "image heights: Kestrova has no real-image-height fields"
                )
            elif code > 3:
                warnings.append(
                    f"Zemax field type {code} is not supported; read as angles"
                )
            if len(args) > 3:
                n_fields, n_waves = int(args[2]), int(args[3])
        elif key == "ENVD":
            if [float(a) for a in args[:2]] != [20.0, 1.0]:
                warnings.append(
                    f"Environment ENVD {' '.join(args[:2])} (temperature, "
                    "pressure) not read: the lens is read at 20 C and 1 atm"
                )
        elif key == "GFAC":
            if args and float(args[0]) != 0:
                warnings.append("Pupil apodization (GFAC) not read")
        elif key == "MNUM":
            if args and int(args[0]) > 1:
                warnings.append(
                    f"The file has {args[0]} configurations; only the base "
                    "prescription is read"
                )
        elif key in ("XFLN", "YFLN", "FWGN"):
            vals = [float(a) for a in args]
            {"XFLN": fx, "YFLN": fy, "FWGN": fw}[key][:] = vals
        elif key in vd:
            vd[key] = [float(a) for a in args]
        elif key in _ZEMAX_QUIET:
            continue
        else:
            skipped[key] = skipped.get(key, 0) + 1
    if not raw_surfaces or raw_surfaces[0]["index"] != 0:
        raise ValueError("Lens file has no object surface (SURF 0)")
    if len(raw_surfaces) < 2:
        raise ValueError("Lens file has no image surface")
    if skipped:
        warnings.append(
            "Zemax keywords not interpreted: "
            + ", ".join(f"{k} ({n}x)" for k, n in sorted(skipped.items()))
        )
    obj = raw_surfaces[0]
    object_distance = (
        None
        if (not math.isfinite(obj["disz"]) or abs(obj["disz"]) >= _INFINITY)
        else obj["disz"] * unit
    )
    surfaces: list[LensSurface] = []
    for rs in raw_surfaces[1:-1]:
        t = rs["disz"] * unit if math.isfinite(rs["disz"]) else 0.0
        s = LensSurface(label=rs["comm"], thickness=t, is_stop=rs["stop"])
        if rs["type"] == "COORDBRK":
            p = rs["parm"]
            s.surface_type = "coordinate_break"
            s.decenter_x = p.get(1, 0.0) * unit
            s.decenter_y = p.get(2, 0.0) * unit
            s.tilt_x = math.radians(p.get(3, 0.0))
            s.tilt_y = math.radians(p.get(4, 0.0))
            s.tilt_z = math.radians(p.get(5, 0.0))
            s.break_order = (
                "tilt_then_decenter" if p.get(6, 0.0) else "decenter_then_tilt"
            )
        elif rs["type"] == "PARAXIAL":
            s.surface_type = "paraxial"
            s.focal_length = rs["parm"].get(1, 0.0) * unit
        elif rs["type"] == "TOROIDAL":
            s.surface_type = "toroid"
            s.radius = 1.0 / (rs["curv"] / unit) if rs["curv"] else 0.0
            s.conic = rs["coni"]
            s.material = rs["glass"]
            p = rs["parm"]
            s.radius_x = p.get(1, 0.0) * unit
            if any(v for k, v in p.items() if k >= 2):
                warnings.append(
                    f"Surface {rs['index']}: toroid aspheric terms are not supported"
                )
        elif rs["type"] in ("ODDASPHE", "ODDASPH"):
            s.radius = 1.0 / (rs["curv"] / unit) if rs["curv"] else 0.0
            s.conic = rs["coni"]
            s.material = rs["glass"]
            p = rs["parm"]
            for k in (1, 2):
                if p.get(k):
                    warnings.append(
                        f"Surface {rs['index']}: the r^{k} asphere term is not supported"
                    )
            terms = {k: p.get(k, 0.0) / unit ** (k - 1) for k in range(3, 9)}
            even = [terms[k] for k in (4, 6, 8)]
            odd = [terms[k] for k in (3, 5, 7)]
            while even and even[-1] == 0:
                even.pop()
            while odd and odd[-1] == 0:
                odd.pop()
            s.aspheric_coefficients = even
            s.odd_coefficients = odd
            s.surface_type = (
                "odd_asphere" if odd else ("even_asphere" if even else "standard")
            )
        elif rs["type"] in ("STANDARD", "EVENASPH"):
            s.radius = 1.0 / (rs["curv"] / unit) if rs["curv"] else 0.0
            s.conic = rs["coni"]
            s.material = rs["glass"]
            if rs["type"] == "EVENASPH":
                p = rs["parm"]
                if p.get(1):
                    warnings.append(
                        f"Surface {rs['index']}: the r^2 asphere term is not supported"
                    )
                coeffs = [p.get(k, 0.0) / unit ** (2 * k - 1) for k in range(2, 11)]
                while coeffs and coeffs[-1] == 0:
                    coeffs.pop()
                s.aspheric_coefficients = coeffs
                s.surface_type = "even_asphere" if coeffs else "standard"
        else:
            raise ValueError(
                f"Surface {rs['index']}: type {rs['type']} is not supported"
            )
        if s.surface_type != "coordinate_break":
            _zemax_aperture(rs, s, unit, aperture is None)
        i = rs["index"] - 1
        if rs["coat"]:
            warnings.append(f"Surface {i}: coating COAT {rs['coat']} not carried")
        if rs["hidden"]:
            warnings.append(
                f"Surface {i}: HIDE flags are set (hidden or ignored in "
                "OpticStudio); read as a normal surface"
            )
        surfaces.append(s)
    if aperture is not None and aperture[0] == "entrance_pupil_diameter":
        aperture = (aperture[0], aperture[1] * unit)
    order = sorted(waves)[:n_waves]
    wavelengths = [waves[k][0] for k in order]
    weights = [waves[k][1] for k in order]
    reference = order.index(primary) if primary in order else 0
    n = max(len(fx), len(fy))
    if n_fields is not None:
        n = min(n, n_fields)
    fields = []
    for k in range(n):
        x = fx[k] if k < len(fx) else 0.0
        y = fy[k] if k < len(fy) else 0.0
        if ftype == "angle":
            x, y = math.radians(x), math.radians(y)
        else:
            x, y = x * unit, y * unit
        f = FieldPoint(x=x, y=y, weight=fw[k] if k < len(fw) else 1.0)
        vdx = vd["VDXN"][k] if k < len(vd["VDXN"]) else 0.0
        vdy = vd["VDYN"][k] if k < len(vd["VDYN"]) else 0.0
        vcx = vd["VCXN"][k] if k < len(vd["VCXN"]) else 0.0
        vcy = vd["VCYN"][k] if k < len(vd["VCYN"]) else 0.0
        f.vux, f.vlx = _vignetting_from_zemax(vdx, vcx)
        f.vuy, f.vly = _vignetting_from_zemax(vdy, vcy)
        fields.append(f)
    return _finish(
        surfaces,
        object_distance,
        wavelengths,
        weights,
        reference,
        aperture,
        ftype,
        fields,
        name,
        warnings,
    )


def _write_zemax_glass(material, lines: list, warnings: list) -> None:
    glass = _glass_for_file(material, warnings)
    if glass == "MIRROR":
        lines.append("  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0")
    elif glass is not None:
        model = parse_model_glass(glass)
        if is_user_glass(glass):
            m = get_material(glass)
            label = material_label(glass)
            nd, vd = m.nd or 1.5, m.vd or 40.0
            name = "_".join(label.split())
            lines.append(f"  GLAS {name} 0 0 {_num(nd)} {_num(vd)} 0 0 0 0 0 0")
            warnings.append(
                f"User glass {label} is written by name: a Zemax file has no "
                "place for its data, so OpticStudio needs the catalog it is in"
            )
        elif model is not None:
            lines.append(
                f"  GLAS ___BLANK 1 0 {_num(model[0])} {_num(model[1])} 0 0 0 0 0 0"
            )
        else:
            lines.append(f"  GLAS {glass} 0 0 1.5 40 0 0 0 0 0 0")


def write_zemax(lens: LensData) -> tuple[str, list[str]]:
    """A Zemax text lens file of the lens (millimetres) and the warnings."""
    warnings: list[str] = _configuration_warning(lens) + _targets_warning(lens)
    lens, _, moved = with_coordinate_breaks(lens)
    warnings += moved
    if lens.image_na is not None:
        # the same image cone as a paraxial working F-number, which the
        # format has: 1 / (2 n' tan U') with n' sin U' the NA
        n = rt.first_order(_merit_system(lens)).n_image
        slope = math.tan(math.asin(lens.image_na / n))
        warnings.append(
            f"The aperture (image na {lens.image_na:g}) is written as the "
            "paraxial working F-number it equals"
        )
        lens = lens.model_copy(deep=True)
        set_aperture(lens, "working_f_number", 1 / (2 * n * slope))
    # only configuration 1 is written, which is what the table shows
    first = lens.model_copy(update={"zoom": [], "configuration_names": []})
    first = _fields_for_file(first, "Zemax", warnings)
    lens = lens.model_copy(
        update={"fields": first.fields, "field_type": first.field_type}
    )
    resolved = resolve(lens, fill_apertures=False)
    mm = 1e3
    lines = [
        "VERS 0",
        "MODE SEQ",
        f"NAME {lens.name or 'Kestrova design'}",
        "UNIT MM X W X CM MR CPMM",
    ]
    aperture = aperture_of(lens)
    if aperture is not None:
        kind, value = aperture
        lines.append(
            {
                "entrance_pupil_diameter": f"ENPD {_num(value * mm)}",
                "image_f_number": f"FNUM {_num(value)} 0",
                "working_f_number": f"FNUM {_num(value)} 1",
                "object_na": f"OBNA {_num(value)} 0",
            }[kind]
        )
    weights = lens.wavelength_weights or [1.0] * len(lens.wavelengths)
    for k, (w, wt) in enumerate(zip(lens.wavelengths, weights), start=1):
        lines.append(f"WAVM {k} {_num(w * 1e6)} {_num(wt)}")
    lines.append(f"PWAV {_default_wavelength_index(lens) + 1}")
    ftype, fields = _field_table(lens)
    code = {"angle": 0, "object_height": 1, "paraxial_image_height": 2}[ftype]
    conv = math.degrees if ftype == "angle" else (lambda v: v * mm)
    lines.append(f"FTYP {code} 0 {len(fields)} {len(lens.wavelengths)} 0 0 0")
    lines.append("XFLN " + " ".join(_num(conv(f.x)) for f in fields))
    lines.append("YFLN " + " ".join(_num(conv(f.y)) for f in fields))
    lines.append("FWGN " + " ".join(_num(f.weight) for f in fields))
    zx = [_vignetting_to_zemax(f.vux, f.vlx) for f in fields]
    zy = [_vignetting_to_zemax(f.vuy, f.vly) for f in fields]
    lines.append("VDXN " + " ".join(_num(d) for d, _ in zx))
    lines.append("VDYN " + " ".join(_num(d) for d, _ in zy))
    lines.append("VCXN " + " ".join(_num(c) for _, c in zx))
    lines.append("VCYN " + " ".join(_num(c) for _, c in zy))
    obj_t = (
        "INFINITY" if lens.object_distance is None else _num(lens.object_distance * mm)
    )
    lines += ["SURF 0", "  TYPE STANDARD", "  CURV 0.0", f"  DISZ {obj_t}"]
    for i, (s, src) in enumerate(zip(resolved.surfaces, lens.surfaces), start=1):
        fixed_sd = src.semi_diameter is not None and not src.semi_diameter_auto
        lines.append(f"SURF {i}")
        if s.label:
            lines.append(f"  COMM {s.label}")
        if s.is_stop:
            lines.append("  STOP")
        if s.surface_type == "coordinate_break":
            lines.append("  TYPE COORDBRK")
            params = [
                s.decenter_x * mm,
                s.decenter_y * mm,
                math.degrees(s.tilt_x),
                math.degrees(s.tilt_y),
                math.degrees(s.tilt_z),
                1.0 if s.break_order != "decenter_then_tilt" else 0.0,
            ]
            for k, v in enumerate(params, start=1):
                lines.append(f"  PARM {k} {_num(v)}")
            if s.decenter_z:
                warnings.append(
                    f"Surface {i - 1}: a z decenter is written as thickness only"
                )
            lines.append(f"  DISZ {_num((s.thickness + s.decenter_z) * mm)}")
            continue
        if s.surface_type == "component":
            raise ValueError(f"Surface {i - 1}: a component surface cannot be written")
        if s.surface_type == "paraxial":
            lines += [
                "  TYPE PARAXIAL",
                f"  PARM 1 {_num((s.focal_length or 0.0) * mm)}",
            ]
        elif s.surface_type == "toroid":
            # Zemax's toroid: the y-z curve (CURV, CONI) swept about an axis
            # parallel to y at the radius of rotation (PARM 1, 0 = flat in x)
            _unwritten(i - 1, s, "Zemax", ("toroid",), warnings, obscuration=fixed_sd)
            lines.append("  TYPE TOROIDAL")
            curv = 1.0 / (s.radius * mm) if s.radius else 0.0
            lines.append(f"  CURV {_num(curv)}")
            if s.conic:
                lines.append(f"  CONI {_num(s.conic)}")
            lines.append(f"  PARM 1 {_num(s.radius_x * mm)}")
            _write_zemax_glass(s.material, lines, warnings)
        else:
            _unwritten(i - 1, s, "Zemax", ("toroid",), warnings, obscuration=fixed_sd)
            odd = s.surface_type == "odd_asphere" and any(s.odd_coefficients)
            aspheric = s.surface_type in ("even_asphere", "odd_asphere") and any(
                s.aspheric_coefficients
            )
            if odd:
                lines.append("  TYPE ODDASPHE")
            else:
                lines.append("  TYPE EVENASPH" if aspheric else "  TYPE STANDARD")
            curv = 1.0 / (s.radius * mm) if s.radius else 0.0
            lines.append(f"  CURV {_num(curv)}")
            if s.conic:
                lines.append(f"  CONI {_num(s.conic)}")
            if odd:
                # Zemax's odd asphere: PARM k is the r^k coefficient, k = 1 .. 8
                terms = {
                    order: a
                    for order, a in zip(range(4, 22, 2), s.aspheric_coefficients)
                }
                terms.update(zip(range(3, 21, 2), s.odd_coefficients))
                if any(a for order, a in terms.items() if order > 8):
                    warnings.append(
                        f"Surface {i - 1}: odd asphere terms beyond r^8 dropped"
                    )
                for order in range(3, 9):
                    if terms.get(order):
                        lines.append(
                            f"  PARM {order} {_num(terms[order] * (1e-3) ** (order - 1))}"
                        )
            elif aspheric:
                for k, a in enumerate(s.aspheric_coefficients[:9], start=2):
                    lines.append(f"  PARM {k} {_num(a * (1e-3) ** (2 * k - 1))}")
            _write_zemax_glass(s.material, lines, warnings)
        if src.semi_diameter is not None and not src.semi_diameter_auto:
            # a fixed semi-diameter and a circular aperture, which is what
            # clips rays in OpticStudio (min: a central obscuration)
            sd = _num(src.semi_diameter * mm)
            lines.append(f'  DIAM {sd} 1 0 0 1 ""')
            obsc = src.obscuration_semi if src.aperture_shape == "circular" else None
            lines.append(f"  CLAP {_num((obsc or 0.0) * mm)} {sd} 0")
        lines.append(f"  DISZ {_num(s.thickness * mm)}")
        for var in src.variables:
            warnings.append(f"Surface {i - 1}: variable {var} written as a fixed value")
    lines += [
        f"SURF {len(resolved.surfaces) + 1}",
        "  TYPE STANDARD",
        "  CURV 0.0",
        "  DISZ 0",
    ]
    warnings += _solve_warnings(lens, set())
    return "\n".join(lines) + "\n", warnings


def read_lens_file(text: str, filename: str) -> LensFileResult:
    """Read a .seq or .zmx file by its extension."""
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext == "seq":
        return read_codev(text)
    if ext == "zmx":
        return read_zemax(text)
    raise ValueError(
        f"Unsupported lens file '.{ext}': use .seq (Code V) or .zmx (Zemax)"
    )
