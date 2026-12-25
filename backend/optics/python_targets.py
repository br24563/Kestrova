"""
Merit targets written in Python.

A lens can carry small functions (:class:`~optics.lens_data.PythonTarget`),
each used by operands and constraints of kind "python"::

    def target(lens):
        # the worst spot of the field table, in um
        return max(lens.spot_rms(k) for k in range(lens.num_fields)) * 1e6

``target`` is called with a :class:`LensView` of one configuration and
returns a number, in whatever unit the operand's target or the constraint's
limits are given. ``np`` (NumPy) and ``math`` are there; anything else can be
imported. The code is executed afresh for every evaluation, so nothing is
carried over from one lens to the next.

Consent
-------
The code runs in the optimizer's own process with all the rights of the user:
it can read and delete files and use the network. There is no sandbox. So it
runs only once the user has approved it, and :func:`evaluate`, the one place
that runs it, checks that every time.

- An approval is for the exact text. Changed code has to be approved again.
- An approval is a file in Kestrova's data folder on this computer, named by
  a hash of the computer's name and the code. A project holds the code and
  nothing about approval, so it cannot approve itself.
- Code with characters that do not show as they are (:func:`problem`) cannot
  be approved: what the user reads must be what runs.

A target that was not run, or was stopped, raises :class:`TargetNotRun`. It
is not a ValueError, which is a lens on which the target has no value: a
search that skips such lenses must not skip this.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import math
import os
import platform
import threading
import time
import traceback
import unicodedata
from pathlib import Path
from typing import Any, Callable, Optional, get_args

import numpy as np
from pydantic import ValidationError

from .lens_data import (
    RAY_PROPERTIES,
    ConstraintKind,
    Operand,
    PythonTarget,
    check_surface,
    get_parameter,
)

#: Seconds one evaluation may take.
TIME_LIMIT = 30.0


class TargetNotRun(Exception):
    """A Python target was not run, or was stopped before it returned."""


# =============================================================================
# Consent
# =============================================================================


def _approval_file(code: str) -> Path:
    from persistence import data_dir

    text = f"{platform.node()}\n{code}".encode("utf-8", "surrogatepass")
    folder = data_dir() / "approved_targets"
    return folder / f"{hashlib.sha256(text).hexdigest()}.py"


#: Unicode categories: control, format, surrogate, private and unassigned
#: characters, line and paragraph separators.
_HIDDEN = {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}


def problem(code: str) -> Optional[str]:
    """Why the code cannot be shown to the user as it is, or None: control
    characters, and characters that are invisible or reorder the text."""
    for number, line in enumerate(code.split("\n"), 1):
        for ch in line:
            if ch != "\t" and unicodedata.category(ch) in _HIDDEN:
                return (
                    f"Line {number} has a character that does not show "
                    f"(U+{ord(ch):04X}). Remove it"
                )
    return None


def is_approved(code: str) -> bool:
    """Whether the user has approved exactly this code on this computer."""
    return _approval_file(code).is_file()


def approve(code: str) -> None:
    """Record that the user has read this code and lets it run. Only an
    action of the user may lead here. ValueError for code that cannot be
    approved; the code is not run."""
    reason = problem(code)
    if reason is None:
        try:
            _compiled(code, "<python target>")
        except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
            line = getattr(e, "lineno", None)
            where = f"line {line}: " if line else ""
            reason = f"{where}{type(e).__name__}: {getattr(e, 'msg', e)}"
    if reason is not None:
        raise ValueError(f"The code cannot be approved: {reason}")
    path = _approval_file(code)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")


def withdraw(code: str) -> None:
    """Forget that the code was approved."""
    _approval_file(code).unlink(missing_ok=True)


# =============================================================================
# What a target sees
# =============================================================================


class _ReadOnly:
    __slots__ = ()

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("The lens is read-only in a target")


class Ray(_ReadOnly):
    """
    One real ray at a surface, in the surface's own coordinates: ``x``,
    ``y``, ``z`` (m), the direction cosines ``dir_x``, ``dir_y``, ``dir_z``
    after it, and the angles ``incidence`` and ``refraction`` (rad).
    """

    __slots__ = ("_value",)
    _value: Callable[[str], float]

    def __init__(self, value: Callable[[str], float]):
        object.__setattr__(self, "_value", value)

    def __getattr__(self, name: str) -> float:
        if f"ray_{name}" in RAY_PROPERTIES:
            return self._value(f"ray_{name}")
        raise AttributeError(f"A ray has no '{name}'")


class LensView(_ReadOnly):
    """
    A read-only view of one configuration of a lens, as the optimizer sees
    it: solves and pickups applied, only the stop limiting the beam. SI
    units; surfaces, fields, wavelengths and configurations count from 0.
    """

    __slots__ = ("_state",)
    _state: Any

    def __init__(self, state: Any):
        object.__setattr__(self, "_state", state)

    def __len__(self) -> int:
        """The number of surfaces."""
        return len(self._state.lens.surfaces)

    @property
    def configuration(self) -> int:
        """The configuration being evaluated (0 for a lens with one)."""
        return self._state.configuration

    @property
    def num_fields(self) -> int:
        """The number of entries of the field table."""
        return self._state.num_fields

    @property
    def wavelengths(self) -> tuple[float, ...]:
        """The lens's wavelengths (m)."""
        return tuple(self._state.lens.wavelengths)

    def get(self, surface: int, parameter: str) -> float:
        """A parameter of a surface: radius, curvature, thickness, conic,
        semi_diameter, asphere_4, tilt_x, ..."""
        s = self._surface(surface)
        if parameter == "curvature":
            return 1.0 / s.radius if s.radius else 0.0
        if parameter == "semi_diameter":
            return float(self._state.apertures[surface])
        return float(get_parameter(s, parameter))

    def material(self, surface: int) -> Optional[str]:
        """The medium after a surface (None for air)."""
        return self._surface(surface).material

    def _surface(self, i: int):
        if not 0 <= i < len(self):
            raise ValueError(
                f"There is no surface {i}: the lens has 0 to {len(self) - 1}"
            )
        return self._state.lens.surfaces[i]

    def first_order(self) -> dict[str, float]:
        """Paraxial properties at the reference wavelength."""
        return first_order_summary(self._state.first_order)

    @property
    def efl(self) -> float:
        """Effective focal length (m)."""
        return self._state.first_order.efl

    @property
    def bfl(self) -> float:
        """Back focal length (m)."""
        return self._state.first_order.bfl

    @property
    def f_number(self) -> float:
        """Paraxial F-number (EFL / entrance pupil diameter)."""
        return self._state.first_order.f_number

    def value(self, kind: str, **where: Any) -> float:
        """Any built-in target, with the settings it takes: ``field``,
        ``surface``, ``wavelength``, ``pupil_x``, ``pupil_y``, ``frequency``
        (cycles/mm), ``term``."""
        if kind == "python":
            raise ValueError("A Python target cannot use another one")
        if kind not in get_args(ConstraintKind):
            raise ValueError(f"There is no property {kind!r}")
        for name in where:
            if name not in _SETTINGS:
                raise ValueError(f"There is no setting {name!r}")
        try:
            operand = Operand(kind=kind, **where)  # type: ignore[arg-type]
        except ValidationError as e:
            message = e.errors()[0]["msg"]
            raise ValueError(message.removeprefix("Value error, ")) from None
        check_surface(operand, self._state.lens.surfaces)
        return float(self._state.value(operand))

    def ray(
        self,
        field: Optional[int] = None,
        pupil_x: float = 0.0,
        pupil_y: float = 0.0,
        surface: Optional[int] = None,
        wavelength: Optional[int] = None,
    ) -> Ray:
        """One real ray at ``surface`` (None: the image). ``pupil_x`` and
        ``pupil_y`` say where it crosses the stop, as fractions of its
        radius; no field is the last one."""
        return Ray(
            lambda kind: self.value(
                kind,
                field=field,
                pupil_x=pupil_x,
                pupil_y=pupil_y,
                surface=surface,
                wavelength=wavelength,
            )
        )

    def spot_rms(self, field: Optional[int] = None) -> float:
        """RMS spot radius over all wavelengths (m); no field is the last."""
        return self.value("spot_rms", field=field)

    def wavefront_rms(self, field: Optional[int] = None) -> float:
        """RMS wavefront error (waves); no field is the last."""
        return self.value("wavefront_rms", field=field)


_SETTINGS = {
    "field",
    "surface",
    "wavelength",
    "pupil_x",
    "pupil_y",
    "frequency",
    "term",
}


def first_order_summary(fo) -> dict[str, float]:
    """The first-order properties that scripts and targets get, by name."""
    return {
        "efl": fo.efl,
        "bfl": fo.bfl,
        "f_number": fo.f_number,
        "working_f_number": fo.working_f_number,
        "image_z": fo.image_z,
        "image_height": fo.image_height,
        "magnification": fo.magnification,
        "entrance_pupil_diameter": 2 * fo.entrance_pupil_semi_diameter,
        "exit_pupil_z": fo.exit_pupil_z,
        "na_image": fo.na_image,
    }


# =============================================================================
# Running
# =============================================================================


class _Stop(BaseException):
    """Raised in the code's thread when its time is up."""


def _stop_thread(thread: int) -> None:
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(thread), ctypes.py_object(_Stop)
    )


def _within_time_limit(run: Callable[[], Any], seconds: float) -> Any:
    """
    The result of ``run``; _Stop when it takes longer. It is stopped between
    two steps of Python code, so not inside one long call of a library, and
    not for good when it catches every exception.

    A stop can arrive at any step of this thread, so its part here is made of
    steps that can be repeated, and it takes no lock: an exception just after
    a lock is taken, before the ``with`` block begins, leaves it locked.

    A stop that was sent must also arrive. Until it does, Python up to 3.12
    runs no loop of the process at full speed, and 3.11, under coverage or a
    debugger, lets no other thread enter a function. So it is not taken back
    (a null exception leaves that state for good), and this thread polls
    instead of blocking until the other one is done.
    """
    thread, gate = threading.get_ident(), threading.Lock()
    sent: list[bool] = []
    ended: list[bool] = []
    gate.acquire()

    def watch() -> None:
        wait = seconds
        while not gate.acquire(timeout=wait):  # until this thread is done
            sent.append(True)
            _stop_thread(thread)
            wait = 0.5  # again, if the code caught it
        ended.append(True)

    def settle() -> None:
        """No stop is sent any more, and none is on its way."""
        try:
            gate.release()
        except RuntimeError:  # it was already
            pass
        while not ended:
            time.sleep(0)
        if sent:
            for _ in range(100):  # it arrives between two rounds
                pass
        watcher.join()

    watcher = threading.Thread(target=watch, daemon=True)
    try:
        watcher.start()
        try:
            return run()
        finally:
            settle()
    except _Stop:
        while True:
            try:
                settle()
                break
            except _Stop:
                continue
        raise


@functools.lru_cache(maxsize=64)
def _compiled(code: str, filename: str):
    return compile(code, filename, "exec", dont_inherit=True)


def _number(result: Any) -> float:
    """What the function returned, as a float."""
    if result is None:
        raise ValueError("target(lens) returned None, not a number")
    if isinstance(result, (bool, np.bool_)) or not isinstance(
        result, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"target(lens) returned a {type(result).__name__}, not a number"
        )
    if not math.isfinite(result):
        raise ValueError(f"target(lens) returned {float(result)}")
    return float(result)


def evaluate(target: PythonTarget, state: Any) -> float:
    """
    The value of a Python target on a lens state
    (:class:`optics.targets.LensState`), if the user has approved its code.

    TargetNotRun when its code has not been approved, or took too long;
    ValueError, with the target's name and the line, when it fails or does
    not return a finite number.
    """
    name = f'Python target "{target.name}"'
    if os.environ.get("KESTROVA_DISABLE_SCRIPTING"):
        raise TargetNotRun(
            f"{name} was not run: Python is turned off (KESTROVA_DISABLE_SCRIPTING)"
        )
    if not is_approved(target.code):
        raise TargetNotRun(
            f"{name} was not run: its code has not been approved on this "
            "computer. Read it under Python targets in the Lens Data Editor, "
            "then approve it or remove the target"
        )
    filename = f"<{name}>"

    def run() -> Any:
        namespace: dict[str, Any] = {
            "np": np,
            "math": math,
            "__name__": "kestrova_target",
        }
        exec(_compiled(target.code, filename), namespace)
        function = namespace.get("target")
        if not callable(function):
            raise ValueError("it must define target(lens)")
        return function(LensView(state))

    try:
        return _number(_within_time_limit(run, TIME_LIMIT))
    except _Stop:
        raise TargetNotRun(
            f"{name} was stopped: it ran for more than {TIME_LIMIT:g} seconds"
        ) from None
    except (Exception, SystemExit) as e:
        line = None  # the last one of this code that led to the error
        for frame, number in traceback.walk_tb(e.__traceback__):
            if frame.f_code.co_filename == filename:
                line = number
        where = f", line {line}" if line else ""
        kind = "" if type(e) is ValueError else type(e).__name__
        text = ": ".join(t for t in (kind, str(e)) if t)
        raise ValueError(f"{name}{where}: {text}") from e
