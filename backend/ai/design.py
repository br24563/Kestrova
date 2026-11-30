"""
A first-order starting design from requirements, as lens data.

For a target magnification m the layout is built from ideal (paraxial)
lenses of focal length F, in closed form from the thin-lens equation:

- m < 0: one lens, object at F (1 - 1/m) before it, image F (1 - m)
  after it;
- m > 0: a relay of two lenses. The first images at unit magnification
  (object and image 2F from it); the second, m2 = -m, takes that image as
  its object at F (1 + 1/m).

The last thickness is an image solve (paraxial focus), so the lens comes
out in focus whatever the editor does next. The engine's first-order
trace then confirms the magnification. Ideal lenses carry no aberrations:
the result is a layout to replace with real elements, as a thin-lens
design is in practice.
"""

from __future__ import annotations

import math
from typing import Optional

from optics import lens_data as ld
from optics.lens_data import LensData, LensSurface, Solve

#: Focal length of each ideal lens (m).
FOCAL_LENGTH = 0.05
_DEFAULT_WAVELENGTH = 550e-9
_DEFAULT_APERTURE = 0.010
_OBJECT_HEIGHT = 0.001


def _ideal(f: float, thickness: float, **kw) -> LensSurface:
    return LensSurface(
        surface_type="paraxial", focal_length=f, thickness=thickness, **kw
    )


def design_from_requirements(
    magnification: Optional[float] = None,
    wavelength: Optional[float] = None,
    aperture_diameter: Optional[float] = None,
) -> LensData:
    """
    A lens of ideal elements meeting the target magnification (default -1),
    at the wavelength (default 550 nm) with the aperture as its entrance
    pupil diameter (default 10 mm). Raises ValueError for m = 0.
    """
    m = -1.0 if magnification is None else float(magnification)
    if m == 0.0 or not math.isfinite(m):
        raise ValueError("The magnification must be a finite, non-zero number")
    wl = wavelength if wavelength and wavelength > 0 else _DEFAULT_WAVELENGTH
    epd = (
        aperture_diameter
        if aperture_diameter and aperture_diameter > 0
        else _DEFAULT_APERTURE
    )
    f = FOCAL_LENGTH
    image = Solve(kind="marginal_height", target=0.0)

    if m < 0:
        object_distance = f * (1 - 1 / m)
        surfaces = [
            _ideal(
                f, f * (1 - m), is_stop=True, label="L1", solves={"thickness": image}
            )
        ]
    else:
        object_distance = 2 * f
        spacing = 2 * f + f * (1 + 1 / m)
        surfaces = [
            _ideal(f, spacing, is_stop=True, label="L1"),
            _ideal(f, f * (1 + m), label="L2", solves={"thickness": image}),
        ]

    lens = LensData(
        name=f"Ideal-lens layout, magnification {m:g}",
        surfaces=surfaces,
        object_distance=object_distance,
        object_height=_OBJECT_HEIGHT,
        entrance_pupil_diameter=epd,
        wavelengths=[wl],
        analysis_settings={"wavelength": wl},
    )
    return ld.resolve(lens)
