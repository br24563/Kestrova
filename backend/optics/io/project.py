"""
Kestrova project documents: a lens (:class:`optics.lens_data.LensData`)
with its variables, solves, pickups, constraints and merit function, in a
versioned JSON envelope. PROJECT_FORMAT.md at the repository root
documents the format.

A document looks like::

    {"format": "kestrova-project", "format_version": 3,
     "saved_by": "Kestrova 0.8.0", "lens": {...}}

``lens`` follows the JSON Schema committed for that version
(``schemas/kestrova-project-v<N>.schema.json`` beside this module).

Reading upgrades older documents step by step (``_UPGRADES``), so a
project saved by any earlier Kestrova opens. Version 0 is the bare lens
JSON, without the envelope, that projects held before the format was
versioned. A document from a newer Kestrova is refused rather than read
with its unknown parts dropped.

Every change to the lens model's schema bumps ``FORMAT_VERSION``, commits
the new schema, adds an upgrade (identity when old documents still
validate) and frozen example documents in tests/project_files.
tests/test_project_format.py fails until all four are done. The schema and
examples of a released version never change; until its release, further
changes may share the new version.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from ..lens_data import LensData

FORMAT = "kestrova-project"
FORMAT_VERSION = 3

#: What only coordinate breaks used before format 3.
_BREAK_FIELDS = {
    f"{kind}_{axis}" for kind in ("decenter", "tilt") for axis in "xyz"
} | {"break_order"}

SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"


def _v0_to_v1(doc: dict) -> dict:
    """Wrap the bare lens of an unversioned project in the envelope."""
    return {
        "format": FORMAT,
        "format_version": 1,
        "saved_by": "Kestrova 0.5.0 or earlier",
        "lens": doc,
    }


def _v1_to_v2(doc: dict) -> dict:
    """The aperture can also be an F-number or NA, and a material can be a
    user glass (``GLASS:...``); older lenses have neither."""
    return {**doc, "format_version": 2}


def _v2_to_v3(doc: dict) -> dict:
    """Operands and constraints can also be on a real ray, the MTF or a
    Zernike term, with settings that say where, or written in Python
    (``python_targets``); older lenses have none. The tilts and decenters of
    a surface are its own from now on: only a coordinate break's counted
    before, so any left on another surface go."""
    lens = doc.get("lens")
    if isinstance(lens, dict) and isinstance(lens.get("surfaces"), list):
        lens = {**lens, "surfaces": [_undisturbed(s) for s in lens["surfaces"]]}
        doc = {**doc, "lens": lens}
    return {**doc, "format_version": 3}


def _undisturbed(surface: Any) -> Any:
    """A surface of format 2 without values that did nothing."""
    if not isinstance(surface, dict):
        return surface
    if surface.get("surface_type") == "coordinate_break":
        return surface
    return {k: v for k, v in surface.items() if k not in _BREAK_FIELDS}


#: Upgrade from version N to N + 1, keyed by N.
_UPGRADES: dict[int, Callable[[dict], dict]] = {
    0: _v0_to_v1,
    1: _v1_to_v2,
    2: _v2_to_v3,
}


def version_of(doc: dict) -> int:
    """The format version of a project document (0 for a bare lens)."""
    if "format" not in doc:
        return 0
    if doc["format"] != FORMAT:
        raise ValueError(
            f"Not a Kestrova project: format is {doc['format']!r}, "
            f"expected {FORMAT!r}"
        )
    version = doc.get("format_version")
    if not isinstance(version, int) or version < 1:
        raise ValueError(f"Kestrova project has an invalid format_version: {version!r}")
    return version


def upgrade(doc: dict) -> dict:
    """The document upgraded to the current ``FORMAT_VERSION``."""
    version = version_of(doc)
    if version > FORMAT_VERSION:
        raise ValueError(
            f"This project was saved by a newer Kestrova (project format "
            f"{version}); this version reads formats up to {FORMAT_VERSION}. "
            "Update Kestrova to open it."
        )
    while version < FORMAT_VERSION:
        doc = _UPGRADES[version](doc)
        version += 1
    return doc


def to_document(lens: LensData) -> dict:
    """The project document of a lens, at the current version."""
    from .. import __version__

    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "saved_by": f"Kestrova {__version__}",
        "lens": lens.model_dump(mode="json"),
    }


def dumps(lens: LensData) -> str:
    """A lens as project-document JSON text."""
    return json.dumps(to_document(lens))


def loads(text: str) -> LensData:
    """The lens of project-document JSON text of any version up to the
    current one."""
    doc = json.loads(text)
    if not isinstance(doc, dict):
        raise ValueError("Kestrova project must be a JSON object")
    return LensData.model_validate(upgrade(doc)["lens"])


def schema() -> dict[str, Any]:
    """The JSON Schema of the current version's ``lens``, generated from
    the lens model."""
    return LensData.model_json_schema()


def schema_path(version: int = FORMAT_VERSION) -> Path:
    """Where the committed schema of a format version is kept."""
    return SCHEMA_DIR / f"kestrova-project-v{version}.schema.json"


if __name__ == "__main__":  # python -m optics.io.project: write the schema
    path = schema_path()
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(schema(), indent=2, sort_keys=True) + "\n")
    print(f"wrote {path}")
