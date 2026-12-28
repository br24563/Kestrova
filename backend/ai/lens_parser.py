"""
Turn the AI assistant's prompts into lens-data commands.

:class:`LensCommandParser` is a deterministic rule-based parser that
works offline. :class:`LensLLMProvider` tries it first and, if enabled,
falls back to a local LLM (Ollama) asked for JSON in the
:mod:`ai.lens_commands` schema, which Pydantic validates.

Surfaces are named by number ("surface 2", "s2"), as "the stop", "the
first / last surface", or by their label. A length without a unit is in
millimetres and an angle without a unit in degrees, as the editor shows
them.
"""

from __future__ import annotations

import json
import math
import re
from typing import Optional

from pydantic import TypeAdapter

from optics.lens_data import Constraint

from .lens_commands import (
    AnalyzeCommand,
    DeleteSurfaceCommand,
    DesignCommand,
    DiagnoseCommand,
    ExplainCommand,
    FootprintCommand,
    HuygensCommand,
    InsertSurfaceCommand,
    LensCommand,
    OptimizeCommand,
    SetAxisCommand,
    SetMaterialCommand,
    SetParameterCommand,
    SetSystemCommand,
    VariableRef,
    VaryCommand,
)

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?"
_LENGTH_UNITS = {"nm": 1e-9, "um": 1e-6, "µm": 1e-6, "mm": 1e-3, "cm": 1e-2, "m": 1.0}
_LEN = rf"({_NUM})\s*(nm|um|µm|mm|cm|m)?\b"
_ANG = rf"({_NUM})\s*(deg|degrees?|°|rad|radians?|mrad)?"

#: Spoken names of the editor's parameters, longest first when matched.
_PARAMETERS = {
    "radius of curvature": "radius",
    "radius": "radius",
    "x radius": "radius_x",
    "radius x": "radius_x",
    "thickness": "thickness",
    "spacing": "thickness",
    "air gap": "thickness",
    "gap": "thickness",
    "conic constant": "conic",
    "conic": "conic",
    "semi-diameter": "semi_diameter",
    "semi diameter": "semi_diameter",
    "semidiameter": "semi_diameter",
    "clear aperture": "semi_diameter",
    "focal length": "focal_length",
    "x decenter": "decenter_x",
    "decenter x": "decenter_x",
    "y decenter": "decenter_y",
    "decenter y": "decenter_y",
    "z decenter": "decenter_z",
    "decenter z": "decenter_z",
    "x tilt": "tilt_x",
    "tilt x": "tilt_x",
    "y tilt": "tilt_y",
    "tilt y": "tilt_y",
    "z tilt": "tilt_z",
    "tilt z": "tilt_z",
}
_LENGTH_PARAMS = {
    "radius",
    "radius_x",
    "thickness",
    "semi_diameter",
    "focal_length",
    "decenter_x",
    "decenter_y",
    "decenter_z",
}
_ANGLE_PARAMS = {"tilt_x", "tilt_y", "tilt_z"}

_CONSTRAINTS = {
    "back focal length": "bfl",
    "focal length": "efl",
    "efl": "efl",
    "bfl": "bfl",
    "total track": "total_track",
    "track": "total_track",
    "magnification": "magnification",
}

EXAMPLES = (
    "set thickness of surface 2 to 5 mm; set the glass of surface 1 to N-SF5; "
    "vary radius of surface 1; optimize holding EFL 50 mm; set object at "
    "infinity; set entrance pupil diameter to 10 mm; analyze; footprint on "
    "surface 2; huygens mtf of field 1 at 50 lp/mm"
)


def _length(value: str, unit: Optional[str]) -> float:
    return float(value) * _LENGTH_UNITS[unit or "mm"]


def _angle(value: str, unit: Optional[str]) -> float:
    v = float(value)
    if unit and unit.startswith("rad"):
        return v
    if unit == "mrad":
        return v * 1e-3
    return math.radians(v)


def _param_pattern() -> str:
    names = sorted(_PARAMETERS, key=len, reverse=True)
    names = [re.escape(n).replace(r"\ ", r"[\s_-]*") for n in names]
    # asphere terms: "a4", "asphere 4", "asphere_4", "r^4 term"
    return r"(?P<param>" + "|".join(names) + r"|asphere\s*_?\d+|a\s*_?\d+)"


_PARAM = _param_pattern()


def _parameter(text: str) -> str:
    t = re.sub(r"[\s_-]+", " ", text.strip())
    m = re.fullmatch(r"(?:a|asphere)\s*(\d+)", t)
    if m:
        return f"asphere_{m.group(1)}"
    for spoken, name in _PARAMETERS.items():
        if re.sub(r"[\s_-]+", " ", spoken) == t:
            return name
    raise ValueError(f"Unknown parameter '{text}'")


class LensCommandParser:
    """Deterministic parser for the assistant's prompts on a lens."""

    def parse(self, prompt: str, context: Optional[dict] = None) -> list[LensCommand]:
        ctx = context or {}
        text = " ".join(prompt.strip().split())
        low = text.lower()
        surf = self._surface_pattern(ctx)

        def surface(m: re.Match, group: str = "surf") -> int:
            return self._surface_index(m.group(group), ctx)

        if re.search(r"\bexplain\b", low):
            return [ExplainCommand()]
        if re.search(r"\b(diagnos\w*|troubleshoot\w*|what'?s? wrong|problems?)\b", low):
            return [DiagnoseCommand()]
        if re.search(r"\bdesign\b.*?(imaging|magnif|power)", low):
            return [self._design(low)]

        if re.search(r"\boptimi[sz]e\b", low):
            return [self._optimize(low, surf, ctx)]
        if re.search(r"\bfootprints?\b", low):
            m = re.search(
                rf"\bfootprints?\b.*?\b(?:on|at|of|for)\s+(?:the\s+)?"
                rf"(?P<surf>image\b|{surf})",
                low,
            )
            if not m:
                raise ValueError(
                    "On which surface? For example: footprint on surface 2"
                )
            if m.group("surf") == "image":
                if not ctx.get("num_surfaces"):
                    raise ValueError("How many surfaces the lens has is not known")
                return [FootprintCommand(surface=int(ctx["num_surfaces"]))]
            return [FootprintCommand(surface=surface(m))]
        if re.search(r"\bhuygens\b", low):
            at = re.search(r"\bfield\s*#?\s*(\d+)", low)
            nu = re.search(
                r"([\d.]+)\s*(?:lp|line pairs?|cycles?|cy|c)\s*(?:/|per)\s*mm\b", low
            )
            return [
                HuygensCommand(
                    field=max(int(at.group(1)) - 1, 0) if at else None,
                    frequency=float(nu.group(1)) if nu else None,
                )
            ]
        if re.search(r"\banaly[sz]", low):
            return [AnalyzeCommand()]

        # vary / freeze
        m = re.search(
            rf"\b(?P<verb>vary|free|unfreeze|freeze|fix)\s+(?:the\s+)?{_PARAM}\s+"
            rf"(?:of|on|at|for)\s+(?P<surf>{surf})",
            low,
        ) or re.search(
            rf"\bmake\s+(?:the\s+)?{_PARAM}\s+(?:of|on|at|for)\s+(?P<surf>{surf})\s+"
            rf"(?:an?\s+)?(?P<verb>variable|fixed)",
            low,
        )
        if m:
            on = m.group("verb") in ("vary", "free", "unfreeze", "variable")
            return [
                VaryCommand(
                    surface=surface(m), parameter=_parameter(m.group("param")), on=on
                )
            ]

        # system data
        system = self._system(low)
        if system is not None:
            return [system]

        # insert / delete
        m = re.search(
            rf"\b(?:insert|add)\s+(?:a\s+)?(?:new\s+)?surface\s+"
            rf"(?P<where>before|after|at)\s+(?P<surf>{surf})",
            low,
        )
        if m:
            k = surface(m)
            index = k + 1 if m.group("where") == "after" else k
            return [self._insert(index, low)]
        m = re.search(rf"\b(?:delete|remove)\s+(?P<surf>{surf})", low)
        if m:
            return [DeleteSurfaceCommand(surface=surface(m))]

        # the axis after a mirror
        m = re.search(
            rf"\b(?P<axis>bend|fold|return)\s+(?:the\s+)?(?:optical\s+)?axis\s+"
            rf"(?:at|after|on|with)\s+(?P<surf>{surf})",
            low,
        )
        if m:
            back = m.group("axis") == "return"
            return [
                SetAxisCommand(surface=surface(m), axis="return" if back else "bend")
            ]

        # materials
        material = self._material(text, low, surf, surface)
        if material is not None:
            return [material]

        # set a parameter
        m = re.search(
            rf"\b(?:set|change|make)\s+(?:the\s+)?{_PARAM}\s+(?:of|on|at|for)\s+"
            rf"(?P<surf>{surf})\s+(?:to|=|at)\s+(?P<val>{_NUM})\s*(?P<unit>[a-zµ°]*)",
            low,
        ) or re.search(
            rf"\b(?:set|change|make)\s+(?P<surf>{surf})(?:'s)?\s+(?:the\s+)?{_PARAM}\s+"
            rf"(?:to|=|at)\s+(?P<val>{_NUM})\s*(?P<unit>[a-zµ°]*)",
            low,
        )
        if m:
            name = _parameter(m.group("param"))
            return [
                SetParameterCommand(
                    surface=surface(m),
                    parameter=name,
                    value=self._value(name, m.group("val"), m.group("unit")),
                )
            ]

        raise ValueError(f"Could not interpret '{prompt}'. Try for example: {EXAMPLES}")

    # -- pieces -------------------------------------------------------------

    @staticmethod
    def _surface_pattern(ctx: dict) -> str:
        labels = sorted(
            {lbl.lower() for lbl in ctx.get("labels", []) if lbl and lbl.strip()},
            key=len,
            reverse=True,
        )
        alternatives = [
            r"(?:surface|surf)\s*#?\s*\d+",
            r"s\d+",
            r"(?:the\s+)?stop(?:\s+surface)?",
            r"(?:the\s+)?(?:first|last)\s+surface",
        ] + [re.escape(lbl) for lbl in labels]
        return "(?:" + "|".join(alternatives) + ")"

    @staticmethod
    def _surface_index(ref: str, ctx: dict) -> int:
        ref = ref.strip().lower()
        n = ctx.get("num_surfaces")
        m = re.search(r"\d+", ref)
        if re.fullmatch(r"(?:surface|surf)\s*#?\s*\d+|s\d+", ref) and m:
            return int(m.group(0))
        if "stop" in ref:
            if ctx.get("stop") is None:
                raise ValueError("The lens has no stop surface")
            return int(ctx["stop"])
        if "first" in ref:
            return 0
        if "last" in ref:
            if not n:
                raise ValueError("Which surface is last is not known")
            return int(n) - 1
        for i, lbl in enumerate(ctx.get("labels", [])):
            if lbl and lbl.lower() == ref:
                return i
        raise ValueError(f"Unknown surface '{ref}'")

    @staticmethod
    def _value(name: str, value: str, unit: str) -> float:
        unit = unit or None
        if name in _LENGTH_PARAMS:
            if unit and unit not in _LENGTH_UNITS:
                raise ValueError(f"'{unit}' is not a length unit")
            return _length(value, unit)
        if name in _ANGLE_PARAMS:
            return _angle(value, unit)
        if unit:
            raise ValueError(f"{name} takes a plain number, not '{unit}'")
        return float(value)

    def _optimize(self, low: str, surf: str, ctx: dict) -> OptimizeCommand:
        variables = [
            VariableRef(
                surface=self._surface_index(m.group("surf"), ctx),
                parameter=_parameter(m.group("param")),
            )
            for m in re.finditer(rf"{_PARAM}\s+(?:of|on|at)\s+(?P<surf>{surf})", low)
        ]
        constraints = []
        names = "|".join(
            re.escape(k) for k in sorted(_CONSTRAINTS, key=len, reverse=True)
        )
        for m in re.finditer(rf"\b({names})\s*(?:of|at|=|to|:)?\s*{_LEN}", low):
            kind = _CONSTRAINTS[m.group(1)]
            value = (
                float(m.group(2))
                if kind == "magnification"
                else _length(m.group(2), m.group(3))
            )
            constraints.append(Constraint(kind=kind, target=value))
        m = re.search(
            rf"\b(?:f\s*/\s*#?|f-number|f number)\s*(?:of|at|=|to)?\s*({_NUM})", low
        )
        if m:
            constraints.append(
                Constraint(kind="working_f_number", target=float(m.group(1)))
            )
        # "MTF above 0.4 at 50 lp/mm": at least that, at the last field
        for m in re.finditer(
            r"\b(?:(?P<which>tangential|sagittal)\s+)?mtf\s*"
            r"(?:of|above|over|at least|>=?|=|to)?\s*"
            rf"(?P<value>{_NUM})\s*at\s+(?P<nu>{_NUM})\s*"
            r"(?:lp|cycles|c|line pairs)\s*(?:/|per)\s*mm",
            low,
        ):
            constraints.append(
                Constraint(
                    kind=f"mtf_{m.group('which') or 'average'}",  # type: ignore[arg-type]
                    minimum=float(m.group("value")),
                    frequency=float(m.group("nu")),
                )
            )
        return OptimizeCommand(variables=variables, constraints=constraints)

    @staticmethod
    def _system(low: str) -> Optional[SetSystemCommand]:
        if re.search(
            r"\b(object\s+(?:at\s+)?infinity|infinite\s+object|infinite\s+conjugate)",
            low,
        ):
            return SetSystemCommand(object_at_infinity=True)
        m = re.search(rf"\bobject\s+distance\s+(?:to|=|at)?\s*{_LEN}", low)
        if m:
            return SetSystemCommand(object_distance=_length(m.group(1), m.group(2)))
        m = re.search(rf"\bobject\s+height\s+(?:to|=|at)?\s*{_LEN}", low)
        if m:
            return SetSystemCommand(object_height=_length(m.group(1), m.group(2)))
        m = re.search(
            rf"\b(?:half[\s-]*)?field(?:\s+angle)?\s+(?:to|=|at|of)\s*{_ANG}", low
        )
        if m:
            return SetSystemCommand(field_angle=_angle(m.group(1), m.group(2)))
        m = re.search(
            rf"\b(working\s+)?(?:f\s*/\s*#|f[\s-]number)\s*(?:to|=|at|of)?\s*({_NUM})",
            low,
        ) or re.search(
            rf"\baperture\s+(?:to|=|at|of)\s*(working\s+)?f\s*/\s*({_NUM})", low
        )
        if m:
            if m.group(1):
                return SetSystemCommand(working_f_number=float(m.group(2)))
            return SetSystemCommand(image_f_number=float(m.group(2)))
        m = re.search(
            rf"\b(object|image)(?:[\s-]space)?\s+(?:na|numerical\s+aperture)\s*"
            rf"(?:to|=|at|of)?\s*({_NUM})",
            low,
        )
        if m:
            return SetSystemCommand(**{f"{m.group(1)}_na": float(m.group(2))})
        m = re.search(
            rf"\b(?:entrance\s+pupil(?:\s+diameter)?|epd|aperture\s+diameter)\s+"
            rf"(?:to|=|at|of)?\s*{_LEN}",
            low,
        )
        if m:
            return SetSystemCommand(
                entrance_pupil_diameter=_length(m.group(1), m.group(2))
            )
        m = re.search(
            r"\bwavelengths?\b(?:\s+(?:to|of|are|is)|\s*=)?\s*"
            r"((?:\d+\.?\d*\s*(?:,|and|\s)\s*)*\d+\.?\d*)\s*(nm|um|µm)?",
            low,
        )
        if m:
            values = [float(v) for v in re.findall(r"\d+\.?\d*", m.group(1))]
            if values:
                scale = 1e-9 if (m.group(2) or "nm") == "nm" else 1e-6
                return SetSystemCommand(wavelengths=[v * scale for v in values])
        return None

    @staticmethod
    def _insert(index: int, low: str) -> InsertSurfaceCommand:
        kw: dict = {"index": index}
        m = re.search(rf"\bthickness\s+(?:of\s+)?{_LEN}", low)
        if m:
            kw["thickness"] = _length(m.group(1), m.group(2))
        m = re.search(rf"\bradius\s+(?:of\s+)?{_LEN}", low)
        if m:
            kw["radius"] = _length(m.group(1), m.group(2))
        m = re.search(r"\b(?:glass|material)\s+([a-z0-9:.\-]+)", low)
        if m:
            kw["material"] = m.group(1)
        return InsertSurfaceCommand(**kw)

    @staticmethod
    def _material(text, low, surf, surface) -> Optional[SetMaterialCommand]:
        patterns = [
            rf"\b(?:set|change|make)\s+(?:the\s+)?(?:glass|material|medium)\s+"
            rf"(?:of|on|after|for)\s+(?P<surf>{surf})\s+(?:to|=)\s+(?P<mat>[\w:.\-]+)",
            rf"\b(?:set|change|make)\s+(?P<surf>{surf})(?:'s)?\s+(?:glass|material|medium)\s+"
            rf"(?:to|=)\s+(?P<mat>[\w:.\-]+)",
            rf"\bmake\s+(?P<surf>{surf})\s+(?:an?\s+)?(?P<mat>mirror|air)\b",
            rf"\b(?:set|change)\s+(?P<surf>{surf})\s+to\s+(?P<mat>air|mirror)\b",
        ]
        for p in patterns:
            m = re.search(p, low)
            if m:
                # the glass name in the user's own spelling
                start, end = m.span("mat")
                return SetMaterialCommand(surface=surface(m), material=text[start:end])
        return None

    @staticmethod
    def _design(low: str) -> DesignCommand:
        mag = re.search(rf"({_NUM})\s*x\b", low)
        wl = re.search(rf"\bat\s+{_LEN}", low)
        ap = re.search(rf"{_LEN}\s+aperture", low)
        return DesignCommand(
            magnification=float(mag.group(1)) if mag else None,
            wavelength=_length(wl.group(1), wl.group(2) or "nm") if wl else None,
            aperture_diameter=_length(ap.group(1), ap.group(2)) if ap else None,
        )


_ADAPTER = TypeAdapter(LensCommand)

SCHEMA_PROMPT = (
    "You are an optical design assistant working on a lens prescription "
    "(rows numbered from 0). Convert the user's request into a JSON array of "
    "commands. Each has an 'action': set_parameter {surface, parameter, "
    'value}; set_material {surface, material (null = air, "MIRROR")}; '
    'set_axis {surface, axis ("bend": the axis follows the reflection of this '
    'tilted mirror, "return")}; '
    "insert_surface {index, radius, thickness, material}; delete_surface "
    "{surface}; vary {surface, parameter, on}; set_system {object_distance, "
    "object_at_infinity, object_height, field_angle, wavelengths, and one "
    "aperture: entrance_pupil_diameter, image_f_number (focal length / pupil), "
    "working_f_number, image_na or object_na}; analyze; footprint {surface}; "
    "huygens {field, frequency (cycles/mm)} (the PSF and MTF added up on the "
    "image surface: tilted image surfaces, fast lenses; field null = all); "
    "optimize {variables: [{surface, parameter}], "
    "constraints: [{kind, and target or minimum and/or maximum}], targets: "
    "[{kind, target, weight}]}; explain; diagnose; design "
    "{magnification, wavelength, aperture_diameter}. Parameters: radius, "
    "thickness, conic, semi_diameter, focal_length, asphere_4 ... asphere_20, "
    "decenter_x, decenter_y, decenter_z, tilt_x, tilt_y, tilt_z (of a surface "
    "by itself, or of the axis at a coordinate break). Kinds of constraint and target: "
    "efl, bfl, working_f_number, magnification, total_track, center_thickness "
    "and edge_thickness {surface}, distortion, image_height, spot_rms and "
    "wavefront_rms {field}, ray_x, ray_y, ray_dir_x, ray_dir_y, ray_incidence "
    "and ray_refraction {surface (null = image), field, wavelength, pupil_x, "
    "pupil_y (fractions of the stop's radius)}, mtf_tangential, mtf_sagittal "
    "and mtf_average {field, frequency (cycles/mm)}, zernike {field, term "
    "(Noll)}; field and wavelength are indices from 0. Lengths in metres, "
    "angles in radians. Return ONLY the JSON array."
)


class LensLLMProvider:
    """The rule-based lens parser, then a local LLM (Ollama) if enabled."""

    def __init__(
        self,
        use_ollama: bool = False,
        model: str = "llama3.2",
        ollama_url: str = "http://localhost:11434",
    ):
        self.use_ollama = use_ollama
        self.model = model
        self.ollama_url = ollama_url
        self._lens_parser = LensCommandParser()

    def interpret(
        self, prompt: str, context: Optional[dict] = None
    ) -> list[LensCommand]:
        """Commands for the prompt; raises ValueError when neither the
        parser nor the LLM understands it."""
        try:
            return self._lens_parser.parse(prompt, context)
        except ValueError as rule_error:
            if not self.use_ollama:
                raise
            try:
                described = f"Lens: {context}\n" if context else ""
                raw = self._ollama_json(described + prompt, SCHEMA_PROMPT)
                return [_ADAPTER.validate_python(item) for item in raw]
            except Exception:
                raise rule_error

    def _ollama_json(self, prompt: str, system_prompt: str) -> list:
        """Ask Ollama for a JSON array and return it parsed (not validated).

        Raises:
            RuntimeError: If Ollama is not available or returns no JSON array.
        """
        import urllib.request

        payload = json.dumps(
            {
                "model": self.model,
                "prompt": f"{system_prompt}\n\nUser: {prompt}",
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            raise RuntimeError(f"Ollama request failed: {e}")
        match = re.search(r"\[.*\]", data.get("response", ""), re.DOTALL)
        if not match:
            raise RuntimeError("Ollama returned no valid JSON array.")
        try:
            raw = json.loads(match.group(0))
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Ollama returned invalid JSON: {e}")
        if not isinstance(raw, list):
            raise RuntimeError("Ollama did not return a JSON array.")
        return raw
