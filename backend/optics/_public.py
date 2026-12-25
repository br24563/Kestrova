"""
How ``optics`` exposes its analyses to lens data.

The analyses run on the component model (:class:`optics.models.OpticalSystem`),
which is internal (ROADMAP.md, Decision 18). :func:`on_lens` gives each
exported one a form that takes the lens as :class:`optics.lens_data.LensData`
and converts it, so the result is the engine's own.
"""

import functools
import inspect
import re
from typing import Callable, Optional

from .lens_data import LensData, to_system


def _wrong_type(name: str, value) -> TypeError:
    text = (
        f"{name} takes lens data (optics.LensData), not "
        f"{'an' if type(value).__name__[0] in 'AEIOU' else 'a'} "
        f"{type(value).__name__}"
    )
    if isinstance(getattr(value, "data", None), LensData):
        text += "; pass lens.data"
    return TypeError(text)


def on_lens(func: Callable) -> Callable:
    """The public form of an analysis whose first parameter is ``system``:
    the same call on a lens, given as :class:`LensData`."""
    name = func.__name__
    signature = inspect.signature(func)
    first, *others = signature.parameters.values()
    assert first.name == "system", f"{name} does not take a system"
    optional = first.default is None
    annotation = Optional[LensData] if optional else LensData

    @functools.wraps(func)
    def call(*args, **kwargs):
        if "system" in kwargs:
            raise TypeError(f"{name} takes 'lens' (optics.LensData), not 'system'")
        if args:
            lens, *rest = args
            if "lens" in kwargs:
                raise TypeError(f"{name} got two values for 'lens'")
        else:
            lens, rest = kwargs.pop("lens", None), []
        if isinstance(lens, LensData):
            return func(to_system(lens), *rest, **kwargs)
        if lens is not None:
            raise _wrong_type(name, lens)
        if not optional:
            raise TypeError(f"{name} takes lens data (optics.LensData)")
        return func(None, *rest, **kwargs)

    # it is a function of the package, not the module's function
    del call.__wrapped__  # type: ignore[attr-defined]
    call.__module__ = "optics"
    call.__qualname__ = name
    call.__signature__ = signature.replace(  # type: ignore[attr-defined]
        parameters=[first.replace(name="lens", annotation=annotation), *others]
    )
    call.__annotations__ = {
        "lens": annotation,
        **{k: v for k, v in func.__annotations__.items() if k != "system"},
    }
    call.__doc__ = re.sub(
        r"^(\s*)system: .*$", r"\1lens: The lens.", func.__doc__ or "", flags=re.M
    )
    return call
