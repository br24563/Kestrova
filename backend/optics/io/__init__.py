"""Import/Export module for optical design files.

Lens files (Code V .seq, Zemax .zmx) are read and written by
``optics.io.lensfile``; project documents by ``optics.io.project``; ISO 10110
drawings are made by ``optics.io.element_drawing``. ``drawings`` and ``bom``
work on the component model (internal).
"""


def __getattr__(name: str):
    from .._removed import missing

    raise missing(__name__, name)
