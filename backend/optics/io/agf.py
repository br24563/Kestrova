"""
Glass catalogs in the AGF text format OpticStudio uses.

Each glass is a group of lines, keyed by their first word:

    NM name formula MIL nd Vd ...       starts the glass
    ED cte cte_100_300 density ...      1e-6/K (-30..+70 C), g/cm^3
    CD c0 c1 ...                        dispersion coefficients (um)
    TD D0 D1 D2 E0 E1 lambda_tk T       Schott dn/dT constants about T (C)
    LD min max                          wavelength range (um)

A line that starts with a number continues the one before it: Nikon's
catalog wraps its CD and TD lines so.

Comments (CC, GC), other data (OD) and transmittance (IT) are not used.
Indices are relative to air at the catalog's temperature, as in Kestrova's
own catalogs.
"""

import math
import re
from dataclasses import dataclass, field

from ..materials import (
    AGF_COEFFICIENTS,
    MATERIALS,
    get_material,
    user_glass_name,
)

#: The stated and the computed index may differ by this before it is reported.
_ND_TOLERANCE = 1e-4


@dataclass
class AgfCatalog:
    """The glasses of an AGF file as material names, by glass name."""

    glasses: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _numbers(tokens: list[str]) -> list[float]:
    """Leading numbers of a line ("-" stands for a value not given)."""
    out = []
    for token in tokens:
        if token in ("-", "_"):
            out.append(0.0)
            continue
        try:
            value = float(token)
        except ValueError:
            break
        out.append(value if math.isfinite(value) else 0.0)
    return out


def _glass(
    name: str, catalog: str, rec: dict[str, list[str]], disagree: list[str]
) -> str:
    formula = int(float(rec["NM"][1]))
    c = _numbers(rec.get("CD", []))
    if not any(c):
        raise ValueError("no dispersion coefficients")
    limits = _numbers(rec.get("LD", []))[:2]
    range_um = (limits[0], limits[1]) if len(limits) == 2 and any(limits) else None

    properties: dict[str, float] = {}
    ed = _numbers(rec.get("ED", []))
    if len(ed) > 0 and ed[0] > 0:
        properties["cte"] = ed[0]
    if len(ed) > 2 and ed[2] > 0:
        properties["density"] = ed[2]
    td = _numbers(rec.get("TD", []))
    if len(td) >= 6 and any(td[:5]):
        keys = ("D0", "D1", "D2", "E0", "E1", "lambda_tk")
        properties.update(zip(keys, td))
        properties["T0"] = td[6] if len(td) > 6 else 20.0
    label = f"{name}_{catalog}" if catalog and name in MATERIALS else name
    material = user_glass_name(
        label, formula, c[: AGF_COEFFICIENTS.get(formula)], range_um, **properties
    )

    stated = _numbers(rec["NM"][3:4])
    nd = get_material(material).nd
    if nd is None and (range_um is None or range_um[0] <= 0.5875618 <= range_um[1]):
        raise ValueError("its dispersion formula gives no index at the d line")
    if (
        nd is not None
        and stated
        and stated[0] > 1
        and abs(nd - stated[0]) > (_ND_TOLERANCE)
    ):
        disagree.append(f"{name} (nd {nd:.6f}, stated {stated[0]:.6f})")
    return material


def read_agf(text: str, catalog: str = "") -> AgfCatalog:
    """The glasses of an AGF catalog. A glass that cannot be read is left
    out and named in the warnings; ValueError if there is none at all. A glass
    with a built-in glass's name is labelled ``NAME_catalog``."""
    out = AgfCatalog()
    disagree: list[str] = []
    records: list[dict[str, list[str]]] = []
    last = "NM"
    for line in text.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        key = tokens[0].upper()
        if key == "NM" and len(tokens) >= 3:
            records.append({"NM": tokens[1:]})
            last = "NM"
        elif not records:
            continue
        elif _numbers(tokens[:1]):
            records[-1][last].extend(tokens)
        else:
            last = key
            records[-1][key] = tokens[1:]
    if not records:
        raise ValueError("The file has no glasses: it is not an AGF glass catalog")
    for rec in records:
        name = rec["NM"][0]
        try:
            material = _glass(name, catalog, rec, disagree)
        except (ValueError, OverflowError) as e:
            out.warnings.append(
                f"{name} left out: " + re.sub(r"^Glass [^:]*: ", "", str(e))
            )
            continue
        if name in out.glasses:
            out.warnings.append(f"{name} is in the file twice; the last one is used")
        out.glasses[name] = material
    if disagree:
        more = f" and {len(disagree) - 3} more" if len(disagree) > 3 else ""
        out.warnings.append(
            "The dispersion formula does not give the index the catalog states, "
            f"and is used: {', '.join(disagree[:3])}{more}"
        )
    if not out.glasses:
        raise ValueError(f"No glass could be read. {out.warnings[0]}")
    return out
