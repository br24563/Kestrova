"""
Optical materials and refractive index data.

This is the single source of refractive-index data for the engine. Every
built-in material comes from one of two places, and nothing is estimated:

1. **Manufacturer glass catalogs** (Schott, Ohara, Hoya, CDGM), copied
   into ``data/glass_catalog.json`` by ``tools/build_glass_catalog.py``.
   Index, Abbe number, dispersion constants and physical properties are
   the vendor's published values.
2. **Crystals, IR materials, polymers and water** in :data:`LITERATURE`,
   each with the dispersion formula and validity range of a cited
   peer-reviewed measurement (formulas as compiled in the public-domain
   refractiveindex.info database).

A user glass (from a private catalog in a lens file, or an imported AGF
catalog) carries its own data in its name: see :func:`user_glass_name`.

Indices are relative to air, as in the vendor catalogs and in sequential
design programs; ``air`` is therefore exactly 1.

Wavelengths are in meters. The reference wavelength is the helium d-line,
587.5618 nm.
"""

import dataclasses
import functools
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

# Fraunhofer / spectral-line wavelengths (meters)
D_LINE = 587.5618e-9  # helium d
E_LINE = 546.0740e-9  # mercury e
F_LINE = 486.1327e-9  # hydrogen F
C_LINE = 656.2725e-9  # hydrogen C
G_LINE = 435.8343e-9  # mercury g


# ---------------------------------------------------------------------------
# Dispersion formulas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Dispersion:
    """
    A dispersion formula, wavelength in micrometres.

    ``sellmeier``:    n^2 = A + sum_i B_i * l^p_i / (l^2 - C_i)
                      (the classic Sellmeier form is A = 1, p_i = 2)
    ``power_series``: n^2 = sum_i A_i * l^p_i
                      (Hoya: powers 0, 2, -2, -4, -6, -8)
    ``cauchy``:       n = sum_i A_i * l^p_i
    ``herzberger``:   n = B0 + B1 L + B2 L^2 + B3 l^2 + B4 l^4 + B5 l^6,
                      L = 1 / (l^2 - 0.028)
    ``table``:        n = B_i at the wavelengths P_i, and between them a
                      cubic spline (see :func:`_table_coordinate`)
    """

    kind: str
    A: float = 1.0
    B: tuple = ()
    C: tuple = ()
    P: tuple = ()
    range_um: Optional[tuple] = None  # (min, max) validity range

    def n(self, lam_um: float) -> float:
        l2 = lam_um * lam_um
        if self.kind == "sellmeier":
            powers = self.P or (2,) * len(self.B)
            n2 = self.A + sum(
                b * lam_um**p / (l2 - c) for b, c, p in zip(self.B, self.C, powers)
            )
        elif self.kind == "power_series":
            n2 = sum(a * lam_um**p for a, p in zip(self.B, self.P))
        elif self.kind == "cauchy":
            return sum(a * lam_um**p for a, p in zip(self.B, self.P))
        elif self.kind == "herzberger":
            L = 1.0 / (l2 - 0.028)
            b = self.B
            return (
                b[0]
                + b[1] * L
                + b[2] * L * L
                + b[3] * l2
                + b[4] * l2 * l2
                + b[5] * l2**3
            )
        elif self.kind == "table":
            if lam_um in self.P:  # exactly the tabulated value
                return self.B[self.P.index(lam_um)]
            if len(self.P) == 1:
                return self.B[0]
            return float(
                _table_spline(self.P, self.B)(_table_coordinate(self.P)(lam_um))
            )
        else:
            raise ValueError(f"Unknown dispersion formula '{self.kind}'")
        if n2 <= 0:
            raise ValueError(f"Dispersion formula gives n^2 = {n2:.4g} at {lam_um} um")
        return math.sqrt(n2)


def _table_coordinate(wavelengths_um: tuple) -> Callable:
    """The variable an index table is interpolated in.

    In Buchdahl's chromatic coordinate w = dl / (1 + 2.5 dl), dl = l -
    0.5876 um (H. A. Buchdahl, J. Opt. Soc. Am. 44, 125 (1954)) the index of a
    glass is close to a parabola: through the F, d and C lines alone it is
    within 5e-6 between them for the median catalog glass, five times closer
    than in 1 / l^2. Infrared tables are smoothest in the wavelength itself;
    the coordinate has its pole at 0.19 um, so deep UV tables use 1 / l^2.
    """
    shortest = min(wavelengths_um)
    if shortest < 0.25:
        return lambda lam: 1.0 / lam**2
    if shortest >= 1.0:
        return lambda lam: lam
    return lambda lam: (lam - 0.5876) / (1.0 + 2.5 * (lam - 0.5876))


@functools.lru_cache(maxsize=256)
def _table_spline(wavelengths_um: tuple, indices: tuple):
    from scipy.interpolate import CubicSpline

    x = _table_coordinate(wavelengths_um)(np.asarray(wavelengths_um))
    order = np.argsort(x)
    return CubicSpline(x[order], np.asarray(indices)[order])


# ---------------------------------------------------------------------------
# Material record
# ---------------------------------------------------------------------------


@dataclass
class Material:
    """
    One optical material. Fields the source does not publish are ``None``.

    Units: density g/cm^3; cte 1e-6/K; dn_dT 1e-6/K (absolute, d-line,
    20 C); thermal_conductivity W/(m K); specific_heat J/(kg K);
    youngs_modulus GPa.
    """

    name: str
    manufacturer: str
    nd: Optional[float]
    vd: Optional[float]
    dispersion: Optional[Dispersion]
    source: str
    material_type: str = "crown"
    status: Optional[str] = None
    relative_price: Optional[float] = None
    melt_frequency: Optional[str] = None
    density: Optional[float] = None
    cte: Optional[float] = None
    dn_dT: Optional[float] = None
    dn_dT_constants: Optional[dict] = None
    thermal_conductivity: Optional[float] = None
    specific_heat: Optional[float] = None
    youngs_modulus: Optional[float] = None
    poissons_ratio: Optional[float] = None
    knoop_hardness: Optional[float] = None
    internal_transmittance_10mm: Optional[dict] = None  # {nm: tau}
    notes: str = ""

    # Backward-compatible views of the dispersion constants
    @property
    def sellmeier_b(self) -> list:
        d = self.dispersion
        return list(d.B) if d is not None and d.kind == "sellmeier" else []

    @property
    def sellmeier_c(self) -> list:
        d = self.dispersion
        return list(d.C) if d is not None and d.kind == "sellmeier" else []

    @property
    def transmission_range(self) -> Optional[tuple]:
        """Validity range of the dispersion data in nm (None if unpublished)."""
        if self.dispersion is None or self.dispersion.range_um is None:
            return None
        lo, hi = self.dispersion.range_um
        return (lo * 1000.0, hi * 1000.0)

    def index(self, wavelength: float = D_LINE) -> float:
        return refractive_index(self.name, wavelength)


def classify_glass(name: str, nd: float, vd: Optional[float]) -> str:
    """
    Glass family by the conventional glass-map rule.

    Crowns have vd > 50 (nd < 1.60) or vd > 55 (nd >= 1.60); everything else
    is a flint. Lanthanum-bearing families are recognised from the vendors'
    naming conventions (Schott/Ohara/CDGM 'LA', Hoya 'LA' and 'TA').
    """
    family = re.sub(r"^[A-Z]{1,2}-", "", name.upper())
    if "LA" in family or re.match(r"^(TAC|TAF|TAFD)\d", family):
        return "lanthanum"
    if vd is None:
        return "crown"
    if (nd < 1.60 and vd > 50.0) or (nd >= 1.60 and vd > 55.0):
        return "crown"
    return "flint"


def _schott_dn_dT(n: float, lam_um: float, k: Optional[dict]) -> Optional[float]:
    """Absolute dn/dT at 20 C from the Schott thermal constants, 1e-6/K."""
    if not k:
        return None
    d = lam_um * lam_um - k["lambda_tk"] ** 2
    return (n * n - 1.0) / (2.0 * n) * (k["D0"] + k["E0"] / d) * 1e6


# ---------------------------------------------------------------------------
# Literature materials
# ---------------------------------------------------------------------------


def _sq(*c):
    return tuple(x * x for x in c)


#: Non-catalog materials with published dispersion formulas.
#: B/C follow the generalized Sellmeier form documented on :class:`Dispersion`.
#: Densities (g/cm^3) are room-temperature values from the CRC Handbook of
#: Chemistry and Physics; polymer densities vary by grade and are omitted.
LITERATURE: dict[str, dict] = {
    "FusedSilica": dict(
        disp=Dispersion(
            "sellmeier",
            1.0,
            (0.6961663, 0.4079426, 0.8974794),
            _sq(0.0684043, 0.1162414, 9.896161),
            range_um=(0.21, 6.7),
        ),
        type="uv",
        density=2.201,
        source="I. H. Malitson, J. Opt. Soc. Am. 55, 1205 (1965); 20 C",
    ),
    "CaF2": dict(
        disp=Dispersion(
            "sellmeier",
            1.0,
            (0.5675888, 0.4710914, 3.8484723),
            _sq(0.050263605, 0.1003909, 34.649040),
            range_um=(0.23, 9.7),
        ),
        type="uv",
        density=3.18,
        source="I. H. Malitson, Appl. Opt. 2, 1103 (1963); 24 C",
    ),
    "MgF2": dict(
        disp=Dispersion(
            "sellmeier",
            1.0,
            (0.48755108, 0.39875031, 2.3120353),
            _sq(0.04338408, 0.09461442, 23.793604),
            range_um=(0.2, 7.0),
        ),
        type="uv",
        density=3.18,
        source="M. J. Dodge, Appl. Opt. 23, 1980 (1984); ordinary ray, 19 C",
        notes="Birefringent; ordinary-ray index.",
    ),
    "BaF2": dict(
        disp=Dispersion(
            "sellmeier",
            1.0,
            (0.643356, 0.506762, 3.8261),
            _sq(0.057789, 0.10968, 46.3864),
            range_um=(0.2652, 10.346),
        ),
        type="ir",
        density=4.89,
        source="I. H. Malitson, J. Opt. Soc. Am. 54, 628 (1964); 25 C",
    ),
    "LiF": dict(
        disp=Dispersion(
            "sellmeier",
            1.0,
            (0.92549, 6.96747),
            _sq(0.07376, 32.790),
            range_um=(0.10, 11.0),
        ),
        type="uv",
        density=2.64,
        source="H. H. Li, J. Phys. Chem. Ref. Data 5, 329 (1976); 24 C",
    ),
    "Sapphire": dict(
        disp=Dispersion(
            "sellmeier",
            1.0,
            (1.4313493, 0.65054713, 5.3414021),
            _sq(0.0726631, 0.1193242, 18.028251),
            range_um=(0.20, 5.0),
        ),
        type="uv",
        density=3.98,
        source="I. H. Malitson and M. J. Dodge, J. Opt. Soc. Am. 62, 1405 "
        "(1972); ordinary ray, 20 C",
        notes="Birefringent; ordinary-ray index.",
    ),
    "ZnSe": dict(
        disp=Dispersion(
            "sellmeier",
            1.0,
            (4.45813734, 0.467216334, 2.89566290),
            _sq(0.200859853, 0.391371166, 47.1362108),
            range_um=(0.54, 18.2),
        ),
        type="ir",
        density=5.27,
        source="J. Connolly et al., Proc. SPIE 181, 141 (1979); fit by "
        "B. Tatian, Appl. Opt. 23, 4477 (1984); CVD ZnSe, 23 C",
    ),
    "ZnS": dict(
        disp=Dispersion(
            "sellmeier",
            8.393,
            (0.14383, 4430.99),
            _sq(0.2421, 36.71),
            (0, 0),
            range_um=(0.405, 13.0),
        ),
        type="ir",
        density=4.09,
        source="M. Debenham, Appl. Opt. 23, 2238 (1984); equation by "
        "C. A. Klein, Appl. Opt. 25, 1873 (1986); cubic ZnS, 20 C",
    ),
    "Si": dict(
        disp=Dispersion(
            "sellmeier",
            11.67316,
            (1.0, 0.004482633),
            (0.0, 1.108205**2),
            (0, 0),
            range_um=(2.5, 22.222),
        ),
        type="ir",
        density=2.329,
        source="D. Chandler-Horowitz and P. M. Amirtharaj, J. Appl. Phys. 97, "
        "123526 (2005); room temperature",
    ),
    "Ge": dict(
        disp=Dispersion(
            "sellmeier",
            1.0,
            (0.4886331, 14.5142535, 0.0091224),
            (1.393959, 0.1626427, 752.190),
            range_um=(2.0, 14.0),
        ),
        type="ir",
        density=5.323,
        source="J. H. Burnett et al., Proc. SPIE 9974, 99740X (2016); 22 C",
    ),
    "GaAs": dict(
        disp=Dispersion(
            "sellmeier",
            1.0 + 4.372514,
            (5.466742, 0.02429960, 1.957522),
            _sq(0.4431307, 0.8746453, 36.9166),
            range_um=(0.97, 17.0),
        ),
        type="ir",
        density=5.32,
        source="T. Skauli et al., J. Appl. Phys. 94, 6447 (2003); 22 C",
    ),
    "TiO2": dict(
        disp=Dispersion(
            "sellmeier", 5.913, (0.2441,), (0.0803,), (0,), range_um=(0.43, 1.53)
        ),
        type="coating",
        density=4.23,
        source="J. R. Devore, J. Opt. Soc. Am. 41, 416 (1951); rutile, ordinary ray",
        notes="Bulk rutile; deposited TiO2 films are typically lower in index.",
    ),
    "Si3N4": dict(
        disp=Dispersion(
            "sellmeier",
            1.0,
            (3.0249, 40314.0),
            _sq(0.1353406, 1239.842),
            range_um=(0.310, 5.504),
        ),
        type="coating",
        density=None,
        source="K. Luke et al., Opt. Lett. 40, 4823 (2015); LPCVD film",
    ),
    "HfO2": dict(
        disp=Dispersion(
            "cauchy", B=(1.875, 6.28e-3, 5.80e-4), P=(0, -2, -4), range_um=(0.2, 2.0)
        ),
        type="coating",
        density=None,
        source="M. F. Al-Kuhaili, Opt. Mater. 27, 383 (2004); e-beam film",
    ),
    "PMMA": dict(
        disp=Dispersion(
            "sellmeier", 1.0, (1.1819,), (0.011313,), range_um=(0.4368, 1.052)
        ),
        type="polymer",
        density=None,
        source="N. Sultanova et al., Acta Phys. Pol. A 116, 585 (2009); 20 C",
    ),
    "Polycarbonate": dict(
        disp=Dispersion(
            "sellmeier", 1.0, (1.4182,), (0.021304,), range_um=(0.4368, 1.052)
        ),
        type="polymer",
        density=None,
        source="N. Sultanova et al., Acta Phys. Pol. A 116, 585 (2009); 20 C",
    ),
    "Polystyrene": dict(
        disp=Dispersion(
            "sellmeier", 1.0, (1.4435,), (0.020216,), range_um=(0.4368, 1.052)
        ),
        type="polymer",
        density=None,
        source="N. Sultanova et al., Acta Phys. Pol. A 116, 585 (2009); 20 C",
    ),
    "Water": dict(
        disp=Dispersion(
            "sellmeier",
            1.0,
            (5.684027565e-1, 1.726177391e-1, 2.086189578e-2, 1.130748688e-1),
            (5.101829712e-3, 1.821153936e-2, 2.620722293e-2, 1.069792721e1),
            range_um=(0.182, 1.129),
        ),
        type="liquid",
        density=0.998,
        source="M. Daimon and A. Masumura, Appl. Opt. 46, 3811 (2007); 20 C",
    ),
}

#: Alternative names that refer to exactly the same data.
ALIASES = {
    "SiO2": "FusedSilica",
    "Al2O3": "Sapphire",
    "Air": "air",
    "AIR": "air",
}


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

_CATALOG_PATH = Path(__file__).parent / "data" / "glass_catalog.json"


def _load() -> dict[str, Material]:
    mats: dict[str, Material] = {}
    payload = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    sources = payload["sources"]
    for name, g in payload["glasses"].items():
        f = g["dispersion"]
        # The vendors state their dispersion formulas hold over the range of
        # their tabulated transmittance data; with no table the range is
        # unpublished here and left as None (not checked).
        tau = g.get("internal_transmittance_10mm")
        rng = None
        if tau:
            wl_nm = sorted(float(w) for w in tau)
            rng = (wl_nm[0] / 1000.0, wl_nm[-1] / 1000.0)
        if f["type"] == "sellmeier":
            disp = Dispersion(
                "sellmeier", 1.0, tuple(f["B"]), tuple(f["C"]), range_um=rng
            )
        else:
            disp = Dispersion(
                "power_series", B=tuple(f["A"]), P=(0, 2, -2, -4, -6, -8), range_um=rng
            )
        k = g.get("dn_dT_constants")
        mats[name] = Material(
            name=name,
            manufacturer=g["vendor"],
            nd=g["nd"],
            vd=g["vd"],
            dispersion=disp,
            source=f"{g['vendor']} catalog ({sources[g['vendor']]})",
            material_type=classify_glass(name, g["nd"], g["vd"]),
            status=g.get("status"),
            relative_price=g.get("relative_price"),
            melt_frequency=g.get("melt_frequency"),
            density=g.get("density"),
            cte=g.get("cte"),
            dn_dT=_schott_dn_dT(g["nd"], D_LINE * 1e6, k),
            dn_dT_constants=k,
            thermal_conductivity=g.get("thermal_conductivity"),
            specific_heat=g.get("specific_heat"),
            youngs_modulus=g.get("youngs_modulus"),
            poissons_ratio=g.get("poissons_ratio"),
            knoop_hardness=g.get("knoop_hardness"),
            internal_transmittance_10mm=g.get("internal_transmittance_10mm"),
        )
    for name, m in LITERATURE.items():
        disp = m["disp"]
        lo, hi = disp.range_um
        lam_d = D_LINE * 1e6
        if lo <= lam_d <= hi:
            nd = disp.n(lam_d)
            fl, cl = F_LINE * 1e6, C_LINE * 1e6
            vd = (
                (nd - 1.0) / (disp.n(fl) - disp.n(cl))
                if lo <= fl and cl <= hi
                else None
            )
        else:
            nd, vd = None, None  # formula not valid at the d-line (IR material)
        mats[name] = Material(
            name=name,
            manufacturer="Literature",
            nd=nd,
            vd=vd,
            dispersion=disp,
            source=m["source"],
            material_type=m["type"],
            density=m.get("density"),
            cte=m.get("cte"),
            notes=m.get("notes", ""),
        )
    mats["air"] = Material(
        name="air",
        manufacturer="N/A",
        nd=1.0,
        vd=None,
        dispersion=None,
        source="Reference medium: indices are relative to air",
        material_type="gas",
    )
    return mats


MATERIALS: dict[str, Material] = _load()

#: d-line indices, kept for callers that only need a quick lookup.
REFRACTIVE_INDICES: dict[str, float] = {
    k: m.nd for k, m in MATERIALS.items() if m.nd is not None
}


def resolve_material_name(material: str) -> str:
    return ALIASES.get(material, material)


# ---------------------------------------------------------------------------
# Model (fictitious) glasses
# ---------------------------------------------------------------------------

#: Prefix of a model glass name: "MODEL:<nd>:<vd>", e.g. "MODEL:1.62:36.3".
MODEL_PREFIX = "MODEL:"
#: Validity of the model glass dispersion (visible and near infrared).
MODEL_RANGE_UM = (0.38, 1.0)


def model_glass_name(nd: float, vd: float) -> str:
    """The material name of a model glass with these nd and Vd."""
    return f"{MODEL_PREFIX}{nd:.12g}:{vd:.12g}"


def parse_model_glass(material: str) -> Optional[tuple[float, float]]:
    """(nd, vd) of a model glass name, or None for any other material."""
    if not material.upper().startswith(MODEL_PREFIX):
        return None
    try:
        nd_s, vd_s = material[len(MODEL_PREFIX) :].split(":")
        nd, vd = float(nd_s), float(vd_s)
    except ValueError:
        raise ValueError(f"A model glass is written MODEL:<nd>:<vd>, not '{material}'")
    if not (1.0 < nd < 3.0) or not (5.0 < vd < 120.0):
        raise ValueError(
            f"Model glass nd {nd} / Vd {vd} out of range (1 < nd < 3, 5 < Vd < 120)"
        )
    return nd, vd


@functools.lru_cache(maxsize=4096)
def _model_glass(nd: float, vd: float) -> Material:
    """
    A model glass: n = A + B / l^2 + C / l^4 (l in um) fitted exactly to nd,
    to the Abbe number (nF - nC = (nd - 1) / Vd) and to a partial dispersion
    P_g,F on Schott's normal line, P_g,F = 0.6438 - 0.001682 Vd (SCHOTT
    TIE-29), so model glasses have the secondary colour of ordinary glasses.
    """
    x = [1.0 / (lam * 1e6) ** 2 for lam in (D_LINE, F_LINE, C_LINE, G_LINE)]
    xd, xF, xC, xg = x
    dFC = (nd - 1.0) / vd
    dgF = (0.6438 - 0.001682 * vd) * dFC
    M = np.array(
        [
            [1.0, xd, xd * xd],
            [0.0, xF - xC, xF * xF - xC * xC],
            [0.0, xg - xF, xg * xg - xF * xF],
        ]
    )
    A, B, C = np.linalg.solve(M, np.array([nd, dFC, dgF]))
    return Material(
        name=model_glass_name(nd, vd),
        manufacturer="Model",
        nd=nd,
        vd=vd,
        dispersion=Dispersion(
            "cauchy",
            B=(float(A), float(B), float(C)),
            P=(0, -2, -4),
            range_um=MODEL_RANGE_UM,
        ),
        source="model glass (nd, Vd; partial dispersion on the SCHOTT normal line)",
        material_type=classify_glass("MODEL", nd, vd),
    )


# ---------------------------------------------------------------------------
# User glasses (private and imported catalogs)
# ---------------------------------------------------------------------------

#: Prefix of a user glass: "GLASS:<name>:<form>:<data>:<range>[:<properties>]".
USER_PREFIX = "GLASS:"
#: How far outside its table a table glass may be used, in micrometres: lens
#: files round the wavelengths of a private catalog (656.3 for 656.2725 nm).
TABLE_MARGIN_UM = 1e-3
#: Thermal and mechanical data a user glass can carry: the Schott dn/dT
#: constants, the temperature (C) they are defined about, CTE and density.
_THERMAL_KEYS = ("D0", "D1", "D2", "E0", "E1", "lambda_tk", "T0")
USER_GLASS_PROPERTIES = _THERMAL_KEYS + ("cte", "density")

_LAURENT = (0, 2, -2, -4, -6, -8)
#: Coefficients read by each dispersion formula of an AGF catalog, by number.
AGF_COEFFICIENTS = {
    1: 6,  # Schott
    2: 6,  # Sellmeier 1
    3: 6,  # Herzberger
    4: 5,  # Sellmeier 2
    5: 3,  # Conrady
    6: 8,  # Sellmeier 3
    7: 4,  # Handbook of Optics 1
    8: 4,  # Handbook of Optics 2
    9: 5,  # Sellmeier 4
    10: 8,  # Extended
    11: 10,  # Sellmeier 5
    12: 8,  # Extended 2
    13: 9,  # Extended 3
}


def agf_dispersion(
    formula: int, c: tuple, range_um: Optional[tuple] = None
) -> Dispersion:
    """The dispersion formula of an AGF glass from its number and the
    coefficients of its CD line (wavelength in micrometres)."""
    count = AGF_COEFFICIENTS.get(formula)
    if count is None:
        raise ValueError(f"unknown AGF dispersion formula {formula}")
    if len(c) < count:
        raise ValueError(
            f"AGF formula {formula} needs {count} coefficients, not {len(c)}"
        )
    c = tuple(float(v) for v in c[:count])
    if formula in (2, 6, 11):
        return Dispersion("sellmeier", 1.0, c[0::2], c[1::2], range_um=range_um)
    if formula == 3:
        return Dispersion("herzberger", B=c, range_um=range_um)
    if formula == 4:  # 1 + c0 + c1 l^2 / (l^2 - c2^2) + c3 / (l^2 - c4^2)
        return Dispersion(
            "sellmeier",
            1.0 + c[0],
            (c[1], c[3]),
            (c[2] ** 2, c[4] ** 2),
            (2, 0),
            range_um,
        )
    if formula == 5:
        return Dispersion("cauchy", B=c, P=(0, -1, -3.5), range_um=range_um)
    if formula in (7, 8):  # c0 + c1 [l^2] / (l^2 - c2) - c3 l^2
        return Dispersion(
            "sellmeier",
            c[0],
            (c[1], -c[3]),
            (c[2], 0.0),
            (0 if formula == 7 else 2, 4),
            range_um,
        )
    if formula == 9:
        return Dispersion(
            "sellmeier", c[0], (c[1], c[3]), (c[2], c[4]), range_um=range_um
        )
    powers = {
        1: _LAURENT,
        10: _LAURENT + (-10, -12),
        12: _LAURENT + (4, 6),
        13: (0, 2, 4, -2, -4, -6, -8, -10, -12),
    }[formula]
    return Dispersion("power_series", B=c, P=powers, range_um=range_um)


def _user_name(name: str, form: str, data: str, rng: str, properties: dict) -> str:
    label = " ".join(name.replace(":", "_").split())
    if not label:
        raise ValueError("A glass needs a name")
    if label in MATERIALS:  # never shown under a built-in glass's name
        label += "_USER"
    for key in properties:
        if key not in USER_GLASS_PROPERTIES:
            raise ValueError(f"'{key}' is not a property of a user glass")
    parts = [label, form, data, rng]
    if properties:
        parts.append(",".join(f"{k}={float(v)!r}" for k, v in properties.items()))
    material = USER_PREFIX + ":".join(parts)
    _user_glass(material)  # reject bad data where it is entered
    return material


def user_glass_name(
    name: str,
    formula: int,
    coefficients: list,
    range_um: Optional[tuple] = None,
    **properties: float,
) -> str:
    """The material name of a user glass with an AGF dispersion formula.

    The name holds the data, as a model glass's does, so a design keeps its
    own glasses wherever it is opened. ``properties`` are the optional
    :data:`USER_GLASS_PROPERTIES`.
    """
    return _user_name(
        name,
        f"AGF{int(formula)}",
        ",".join(repr(float(c)) for c in coefficients),
        "" if range_um is None else f"{float(range_um[0])!r},{float(range_um[1])!r}",
        properties,
    )


def table_glass_name(name: str, wavelengths: list, indices: list) -> str:
    """The material name of a user glass given by its indices (relative to
    air) at some wavelengths in meters."""
    if len(wavelengths) != len(indices):
        raise ValueError(
            f"Glass {name}: {len(indices)} indices for {len(wavelengths)} wavelengths"
        )
    data = ",".join(
        f"{float(f'{w * 1e6:.12g}')!r}={float(n)!r}"
        for w, n in zip(wavelengths, indices)
    )
    return _user_name(name, "TABLE", data, "", {})


def is_user_glass(material: Optional[str]) -> bool:
    return bool(material) and str(material).upper().startswith(USER_PREFIX)


def material_label(material: Optional[str]) -> str:
    """A material's name to show: a user glass without its data."""
    text = material or ""
    perturbed = parse_perturbed_glass(text)
    if perturbed is not None and is_user_glass(perturbed[0]):
        base, dn, dvd = perturbed
        return perturbed_glass_name(material_label(base), dn, dvd)
    return text[len(USER_PREFIX) :].split(":")[0] if is_user_glass(text) else text


@functools.lru_cache(maxsize=1024)
def _user_glass(material: str) -> Material:
    fields = material[len(USER_PREFIX) :].split(":")
    label = fields[0]
    try:
        if len(fields) not in (4, 5):
            raise ValueError(
                "a user glass is written GLASS:<name>:<form>:<data>:<range>"
            )
        form, data, rng = fields[1].upper(), fields[2], fields[3]
        range_um = None
        if rng:
            lo, hi = (float(v) for v in rng.split(","))
            if not 0 < lo < hi:
                raise ValueError(f"bad wavelength range {rng}")
            range_um = (lo, hi)
        if form == "TABLE":
            rows = sorted(
                tuple(float(v) for v in r.split("=")) for r in data.split(",")
            )
            wl, n = zip(*rows)
            if wl[0] <= 0 or not all(0 < v < 10 for v in n):
                raise ValueError("wavelengths and indices must be positive")
            if len(set(wl)) != len(wl):
                raise ValueError("a wavelength is given twice")
            disp = Dispersion(
                "table",
                B=n,
                P=wl,
                range_um=(wl[0] - TABLE_MARGIN_UM, wl[-1] + TABLE_MARGIN_UM),
            )
        elif re.fullmatch(r"AGF\d+", form):
            c = tuple(float(v) for v in data.split(","))
            if not all(math.isfinite(v) for v in c):
                raise ValueError("a coefficient is not a number")
            disp = agf_dispersion(int(form[3:]), c, range_um)
        else:
            raise ValueError(f"unknown form '{fields[1]}'")
        props = {}
        if len(fields) == 5:
            for item in fields[4].split(","):
                key, value = item.split("=")
                if key not in USER_GLASS_PROPERTIES:
                    raise ValueError(f"'{key}' is not a property of a user glass")
                props[key] = float(value)
    except ValueError as e:
        raise ValueError(f"Glass {label or '(no name)'}: {e}")

    def n_at(wavelength: float) -> Optional[float]:
        um = wavelength * 1e6
        r = disp.range_um
        if r is not None and not r[0] <= um <= r[1]:
            return None
        try:
            return disp.n(um)
        except (ValueError, ZeroDivisionError):
            return None

    nd, nF, nC = n_at(D_LINE), n_at(F_LINE), n_at(C_LINE)
    vd = None
    if nd is not None and nF is not None and nC is not None and nF != nC:
        vd = (nd - 1.0) / (nF - nC)
    k = None
    if all(key in props for key in ("D0", "E0", "lambda_tk")):
        k = {key: props.get(key, 0.0) for key in _THERMAL_KEYS if key != "T0"}
        k["T0"] = props.get("T0", 20.0)
    return Material(
        name=material,
        manufacturer="User",
        nd=nd,
        vd=vd,
        dispersion=disp,
        source=f"user glass {label}",
        material_type="crown" if nd is None else classify_glass("USER", nd, vd),
        density=props.get("density"),
        cte=props.get("cte"),
        dn_dT=None if nd is None else _schott_dn_dT(nd, D_LINE * 1e6, k),
        dn_dT_constants=k,
    )


# ---------------------------------------------------------------------------
# Perturbed glasses (index and Abbe-number tolerances)
# ---------------------------------------------------------------------------

#: Prefix of a perturbed glass: "PERTURB:<glass>:<dn>:<dVd>".
PERTURB_PREFIX = "PERTURB:"


def perturbed_glass_name(base: str, dn: float, dvd: float) -> str:
    """A glass whose nd is shifted by dn and Abbe number by dvd."""
    return f"{PERTURB_PREFIX}{base}:{dn:.12g}:{dvd:.12g}"


def parse_perturbed_glass(material: str) -> Optional[tuple[str, float, float]]:
    """(base glass, dn, dVd) of a perturbed glass name, or None."""
    if not material.upper().startswith(PERTURB_PREFIX):
        return None
    try:
        base, dn_s, dv_s = material[len(PERTURB_PREFIX) :].rsplit(":", 2)
        return base, float(dn_s), float(dv_s)
    except ValueError:
        raise ValueError(
            f"A perturbed glass is written PERTURB:<glass>:<dn>:<dVd>, not '{material}'"
        )


@functools.lru_cache(maxsize=1024)
def _perturbation(base: str, dn: float, dvd: float) -> tuple[float, float]:
    """(nd of the base glass, dispersion scale k) for a perturbed glass:
    n'(l) = nd + dn + k (n(l) - nd) with k = (nd + dn - 1) / (nd - 1) *
    Vd / (Vd + dVd), so nd' = nd + dn and Vd' = Vd + dVd exactly while the
    shape of the dispersion (partial dispersions) is the base glass's."""
    nd = _refractive_index(base, D_LINE)
    dFC = _refractive_index(base, F_LINE) - _refractive_index(base, C_LINE)
    vd = (nd - 1.0) / dFC
    if vd + dvd <= 0:
        raise ValueError(f"Abbe number change {dvd} makes Vd of {base} non-positive")
    return nd, (nd + dn - 1.0) / (nd - 1.0) * vd / (vd + dvd)


def get_material(material: str) -> Material:
    """Return the :class:`Material` record, raising ValueError if unknown."""
    perturbed = parse_perturbed_glass(material)
    if perturbed is not None:
        base, dn, dvd = perturbed
        rec = get_material(base)
        nd, k = _perturbation(base, dn, dvd)
        vd = (nd - 1.0) / (
            _refractive_index(base, F_LINE) - _refractive_index(base, C_LINE)
        )
        return dataclasses.replace(
            rec,
            name=material,
            nd=nd + dn,
            vd=vd + dvd,
            source=f"{rec.source} (perturbed)",
        )
    model = parse_model_glass(material)
    if model is not None:
        return _model_glass(*model)
    if is_user_glass(material):
        return _user_glass(material)
    name = resolve_material_name(material)
    m = MATERIALS.get(name)
    if m is None:
        raise ValueError(
            f"Unknown material: '{material}'. Use a catalog glass name "
            f"(e.g. 'N-BK7', 'S-BSL7', 'H-K9L') or one of: "
            f"{sorted(LITERATURE)} or 'air'."
        )
    return m


def material_names() -> list[str]:
    return sorted(MATERIALS)


def refractive_index(material: str, wavelength: float = D_LINE) -> float:
    """
    Refractive index (relative to air) of a material at a wavelength.
    Results are cached: the catalog is fixed once loaded.
    """
    return _refractive_index(material, float(wavelength))


@functools.lru_cache(maxsize=8192)
def _refractive_index(material: str, wavelength: float) -> float:
    """
    Refractive index (relative to air) of a material at a wavelength.

    The value always comes from the material's published dispersion
    formula, so it is continuous in wavelength.

    Args:
        material: Material name (e.g. "N-BK7", "CaF2", "air").
        wavelength: Wavelength in meters.

    Raises:
        ValueError: Unknown material, or a wavelength outside the range over
            which the source's formula was measured.
    """
    perturbed = parse_perturbed_glass(material)
    if perturbed is not None:
        base, dn, dvd = perturbed
        nd, k = _perturbation(base, dn, dvd)
        return nd + dn + k * (_refractive_index(base, wavelength) - nd)
    m = get_material(material)
    if m.dispersion is None:
        if m.nd is None:
            raise ValueError(f"{m.name}: no refractive index data")
        return m.nd
    lam_um = wavelength * 1e6
    rng = m.dispersion.range_um
    if rng is not None and not (rng[0] - 1e-9 <= lam_um <= rng[1] + 1e-9):
        raise ValueError(
            f"{material_label(m.name)}: {lam_um * 1000:.1f} nm is outside the measured range "
            f"{rng[0] * 1000:.0f}-{rng[1] * 1000:.0f} nm of {m.source}"
        )
    return m.dispersion.n(lam_um)


def refractive_index_sellmeier(material: str, wavelength: float) -> float:
    """Backward-compatible name for :func:`refractive_index`."""
    m = get_material(material)
    if m.dispersion is None:
        raise ValueError(f"No dispersion formula for material: '{material}'")
    return refractive_index(material, wavelength)


def abbe_number(material: str) -> Optional[float]:
    """Abbe number vd = (nd - 1)/(nF - nC) computed from the dispersion formula."""
    m = get_material(material)
    if m.dispersion is None:
        return None
    try:
        nd = refractive_index(material, D_LINE)
        return (nd - 1.0) / (
            refractive_index(material, F_LINE) - refractive_index(material, C_LINE)
        )
    except ValueError:
        return None  # formula not valid across the F-C range
