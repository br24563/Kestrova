"""
Glass names from Code V and Zemax design files.
"""

import re

from ..materials import MATERIALS

_VENDOR_SUFFIX = re.compile(r"_(SCHOTT|OHARA|HOYA|CDGM|HIKARI|SUMITA)$", re.I)


def resolve_glass(name: str) -> str:
    """
    Map a glass name from a design file to a catalog name: exact match,
    else without a vendor suffix (Code V 'NBK7_SCHOTT'), ignoring hyphens
    and case. Raises ValueError if the glass is not in the catalog.
    """
    if name in MATERIALS:
        return name
    base = _VENDOR_SUFFIX.sub("", name)
    key = re.sub(r"[-_ ]", "", base).upper()
    matches = [m for m in MATERIALS if re.sub(r"[-_ ]", "", m).upper() == key]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"Glass '{name}' is not in the material catalog")
    raise ValueError(f"Glass '{name}' is ambiguous: {matches}")
