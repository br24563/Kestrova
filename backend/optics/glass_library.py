"""
The user's own glass catalogs.

An imported AGF catalog is kept as the file it came from, in the ``glasses``
folder of Kestrova's data folder. It is only a place to look names up: a
glass put in a lens becomes a self-contained material name
(:func:`optics.materials.user_glass_name`), so a design does not change when
a catalog is replaced or removed, and opens where there is no such catalog.

A built-in glass wins over a user glass of the same name; ``NAME_CATALOG``
names the user's one.
"""

import functools
import re
from pathlib import Path
from typing import Optional

from .materials import ALIASES, MATERIALS


def library_dir() -> Path:
    """The folder of the imported catalogs (it may not exist yet)."""
    from persistence import data_dir

    return data_dir() / "glasses"


@functools.lru_cache(maxsize=64)
def _read(path: Path, mtime_ns: int, size: int):
    from .io.agf import read_agf
    from .io.lensfile import decode_lens_file

    return read_agf(decode_lens_file(path.read_bytes()), path.stem)


def _files() -> list[Path]:
    folder = library_dir()
    return sorted(folder.glob("*.agf")) if folder.is_dir() else []


def catalogs() -> dict[str, dict[str, str]]:
    """{catalog: {glass name: material}} of the imported catalogs."""
    out = {}
    for path in _files():
        try:
            info = path.stat()
            out[path.stem] = _read(path, info.st_mtime_ns, info.st_size).glasses
        except (OSError, ValueError):
            continue  # removed or damaged since it was imported
    return out


def catalog_name(filename: str) -> str:
    """A catalog's name: its file name without the extension."""
    stem = re.split(r"[\\/]", filename)[-1]
    stem = re.sub(r"\.agf$", "", stem, flags=re.I)
    name = re.sub(r"[^A-Za-z0-9-]+", "_", stem).strip("_-").upper()
    if not name:
        raise ValueError(f"'{filename}' is not a usable catalog name")
    return name


def import_catalog(filename: str, raw: bytes) -> tuple[str, list[str]]:
    """Add an AGF catalog, replacing one of the same name. Returns its name
    and the warnings from reading it."""
    from .io.agf import read_agf
    from .io.lensfile import decode_lens_file

    name = catalog_name(filename)
    catalog = read_agf(decode_lens_file(raw), name)
    folder = library_dir()
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / f"{name}.agf.tmp"
    temporary.write_bytes(raw)
    temporary.replace(folder / f"{name}.agf")
    return name, catalog.warnings


def remove_catalog(name: str) -> bool:
    """Forget an imported catalog; designs that use its glasses keep them."""
    for path in _files():
        if path.stem == name:
            path.unlink()
            return True
    return False


def _key(name: str) -> str:
    return re.sub(r"[-_ ]", "", name).upper()


def find(name: str) -> Optional[str]:
    """The material of a glass in the imported catalogs, written ``NAME`` or
    ``NAME_CATALOG`` (case, hyphens and spaces do not matter), or None.
    Raises ValueError if several catalogs have it."""
    wanted = _key(name)
    found = {}
    for catalog, glasses in catalogs().items():
        exact, loose = None, []
        for glass, material in glasses.items():
            if glass == name or f"{glass}_{catalog}" == name:
                exact = material
            elif wanted in (_key(glass), _key(f"{glass}_{catalog}")):
                loose.append(material)
        if exact is None and len(loose) == 1:
            exact = loose[0]
        if exact is not None:
            found[catalog] = exact
    if len(set(found.values())) > 1:
        raise ValueError(
            f"Glass '{name}' is in the catalogs {', '.join(found)}: write "
            f"{name}_{next(iter(found))} for the one you mean"
        )
    return next(iter(found.values()), None)


def expand(material: str) -> str:
    """The material a lens stores for a typed name: a user glass becomes
    self-contained, any other name is returned as it is."""
    if (
        material in MATERIALS
        or material in ALIASES
        or ":" in material
        or material.upper() == "MIRROR"
    ):
        return material
    return find(material) or material
