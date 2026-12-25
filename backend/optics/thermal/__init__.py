"""Thermal properties of glasses. A lens over temperature is
``optics.environment``; ``analysis`` here is the component model's
(internal)."""

from .material import (
    ThermalProperties,
    get_thermal_properties,
    index_at_temperature,
    thermal_expansion,
)

__all__ = [
    "ThermalProperties",
    "get_thermal_properties",
    "index_at_temperature",
    "thermal_expansion",
]


def __getattr__(name: str):
    from .._removed import missing

    raise missing(__name__, name)
