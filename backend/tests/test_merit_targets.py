"""
Merit targets on rays at any surface, the MTF and Zernike terms
(optics/targets.py).

Expected values are closed forms:

- a ray parallel to the axis at height h meets a sphere of radius R at the
  angle of incidence asin(h / R) and is refracted by Snell's law;
- a plane parallel plate shifts a ray by t tan(theta') and leaves its
  direction as it was;
- an ideal lens sends a ray at height h to y = h (1 - d / f) a distance d
  behind it, and its MTF is that of a perfect circular pupil;
- a defocus dz of a perfect lens is a wavefront known exactly
  (test_reference_wavefront.py);
- what the MTF and wavefront analyses report for the same settings, which
  tests/test_reference_wavefront.py compares with Optiland.

tests/test_reference_targets.py compares all three with Optiland and
ray-optics.
"""

import json
import math

import numpy as np
import pytest

from optics import lens_data as ld
from optics.fields import field_mtf, gaussian_pupil, resolve_fields
from optics.lens_data import (
    MTF_PROPERTIES,
    RAY_PROPERTIES,
    Constraint,
    LensData,
    LensSurface,
    MeritSpec,
    Operand,
    Solve,
    ZoomRow,
    configured,
    optimize,
    resolve,
    to_system,
)
from optics.lens_optimize import (
    _PARAM_SCALE,
    DERIVATIVE_STEP,
    evaluate_constraints,
    merit_report,
)
from optics.materials import refractive_index
from optics.models import AnalysisSettings, FieldPoint
from optics.mtf_analysis import diffraction_limited_mtf
from optics.reference_lenses import DOUBLE_GAUSS, SASIAN_TRIPLET
from optics.targets import LensState, target_value
from optics.wavefront import zernike_decompose
from optics.zernike import zernike_standard

WL = 550e-9
F_LINE, C_LINE = 486.1327e-9, 656.2725e-9
F = 0.1
NEW_KINDS = (*RAY_PROPERTIES, *MTF_PROPERTIES, "zernike")


def lens_of(rows, field_deg=0.0, wavelengths=(WL,), reference=WL, **kw) -> LensData:
    fields = [FieldPoint(y=0.0)]
    if field_deg:
        fields.append(FieldPoint(y=math.radians(field_deg)))
    return LensData(
        surfaces=rows,
        field_angle=math.radians(field_deg),
        fields=fields,
        field_type="angle",
        wavelengths=list(wavelengths),
        analysis_settings=AnalysisSettings(wavelength=reference),
        **kw,
    )


def ideal(defocus=0.0, semi=0.004, gap=0.03, field_deg=0.0, **kw) -> LensData:
    """An ideal lens f = 100 mm at the stop, a dummy surface ``gap`` behind
    it and the image ``defocus`` beyond its focus."""
    rows = [
        LensSurface(
            surface_type="paraxial",
            focal_length=F,
            thickness=gap,
            semi_diameter=semi,
            is_stop=True,
        ),
        LensSurface(label="dummy", thickness=F - gap + defocus),
    ]
    return lens_of(rows, field_deg, **kw)


def sphere(radius=0.02, semi=0.008, wavelengths=(WL,), after=()) -> LensData:
    """A single refracting sphere into N-BK7, itself the stop."""
    rows = [
        LensSurface(
            radius=radius,
            material="N-BK7",
            thickness=0.05,
            semi_diameter=semi,
            is_stop=True,
        ),
        *after,
    ]
    return lens_of(rows, wavelengths=wavelengths)


def value(lens, kind, configuration=0, **where) -> float:
    return target_value(Operand(kind=kind, **where), lens, configuration)


def fresh(lens: LensData) -> LensData:
    return LensData.model_validate(lens.model_dump())


class TestRays:
    @pytest.mark.parametrize("py", [1.0, 0.5, -0.8])
    def test_a_sphere_refracts_by_snells_law(self, py):
        R, semi, n = 0.02, 0.008, refractive_index("N-BK7", WL)
        h = py * semi
        i = math.asin(h / R)
        t = math.asin(math.sin(i) / n)
        lens = sphere(R, semi)
        at = dict(surface=0, pupil_y=py)
        assert value(lens, "ray_incidence", **at) == pytest.approx(abs(i), rel=1e-12)
        assert value(lens, "ray_refraction", **at) == pytest.approx(abs(t), rel=1e-12)
        assert value(lens, "ray_x", **at) == pytest.approx(0, abs=1e-15)
        assert value(lens, "ray_y", **at) == pytest.approx(h, rel=1e-12)
        sag = R - math.sqrt(R * R - h * h)
        assert value(lens, "ray_z", **at) == pytest.approx(sag, rel=1e-12)
        bend = t - i  # the ray turns towards the axis
        assert value(lens, "ray_dir_y", **at) == pytest.approx(math.sin(bend), rel=1e-12)
        assert value(lens, "ray_dir_z", **at) == pytest.approx(math.cos(bend), rel=1e-12)
        # at the image surface, without a surface given
        y = h + (0.05 - sag) * math.tan(bend)
        assert value(lens, "ray_y", pupil_y=py) == pytest.approx(y, rel=1e-12)
        assert value(lens, "ray_z", pupil_y=py) == pytest.approx(0, abs=1e-15)
        for kind in ("ray_incidence", "ray_refraction"):
            assert value(lens, kind, pupil_y=py) == pytest.approx(abs(bend), rel=1e-12)

    def test_a_skew_ray(self):
        """The plane of incidence turned about the axis."""
        lens = sphere()
        a = math.radians(30)
        at = dict(surface=0, pupil_x=0.9 * math.sin(a), pupil_y=0.9 * math.cos(a))
        meridional = dict(surface=0, pupil_y=0.9)
        for q in ("ray", "ray_dir"):
            r = value(lens, f"{q}_y", **meridional)
            assert value(lens, f"{q}_x", **at) == pytest.approx(r * math.sin(a), rel=1e-12)
            assert value(lens, f"{q}_y", **at) == pytest.approx(r * math.cos(a), rel=1e-12)
        i = value(lens, "ray_incidence", **meridional)
        assert value(lens, "ray_incidence", **at) == pytest.approx(i, rel=1e-12)

    def test_the_wavelength(self):
        lens = sphere(wavelengths=(F_LINE, C_LINE))
        i = math.asin(0.008 / 0.02)
        for w, wl in ((0, F_LINE), (1, C_LINE), (None, WL)):
            t = math.asin(math.sin(i) / refractive_index("N-BK7", wl))
            got = value(lens, "ray_refraction", surface=0, pupil_y=1, wavelength=w)
            assert got == pytest.approx(t, rel=1e-12)
        with pytest.raises(ValueError, match="Wavelength 2 does not exist"):
            value(lens, "ray_refraction", surface=0, wavelength=2)

    def test_a_field_through_a_plate(self):
        """The stop in front, so the chief ray meets the plate off its axis."""
        t, gap, th = 0.01, 0.02, math.radians(20)
        inside = math.asin(math.sin(th) / refractive_index("N-BK7", WL))
        lens = lens_of(
            [
                LensSurface(is_stop=True, semi_diameter=0.002, thickness=gap),
                LensSurface(material="N-BK7", thickness=t),
                LensSurface(thickness=0.03),
                LensSurface(surface_type="paraxial", focal_length=F, thickness=F),
            ],
            field_deg=20,
        )
        y1 = gap * math.tan(th)
        assert value(lens, "ray_y", surface=1) == pytest.approx(y1, rel=1e-12)
        assert value(lens, "ray_incidence", surface=1) == pytest.approx(th, rel=1e-12)
        assert value(lens, "ray_refraction", surface=1) == pytest.approx(inside, rel=1e-12)
        y2 = y1 + t * math.tan(inside)
        assert value(lens, "ray_y", surface=2) == pytest.approx(y2, rel=1e-12)
        assert value(lens, "ray_incidence", surface=2) == pytest.approx(inside, rel=1e-12)
        assert value(lens, "ray_dir_y", surface=2) == pytest.approx(math.sin(th), rel=1e-12)
        # on axis, the first field of the table
        assert value(lens, "ray_y", surface=2, field=0) == pytest.approx(0, abs=1e-15)

    def test_a_dummy_surface_has_rays_too(self):
        lens = ideal(gap=0.03)
        y = 0.004 * (1 - 0.03 / F)
        assert value(lens, "ray_y", surface=1, pupil_y=1) == pytest.approx(y, rel=1e-12)

    def test_a_tilted_mirror_uses_its_own_coordinates(self):
        """A flat fold mirror at 30 degrees: the ray along the axis meets it at
        30 degrees and leaves at 30 degrees on the other side of its normal."""
        a = math.radians(30)
        lens = lens_of(
            [
                LensSurface(is_stop=True, semi_diameter=0.002, thickness=0.05),
                LensSurface(surface_type="coordinate_break", tilt_x=a),
                LensSurface(material="MIRROR", thickness=-0.05),
            ]
        )
        for kind in ("ray_incidence", "ray_refraction"):
            assert value(lens, kind, surface=2) == pytest.approx(a, rel=1e-12)
        assert abs(value(lens, "ray_dir_y", surface=2)) == pytest.approx(0.5, rel=1e-12)
        assert value(lens, "ray_dir_z", surface=2) == pytest.approx(-math.cos(a), rel=1e-12)
        # the edge ray, at height h, meets the mirror h / cos(a) from its vertex
        y = value(lens, "ray_y", surface=2, pupil_y=1)
        assert abs(y) == pytest.approx(0.002 / math.cos(a), rel=1e-12)
        with pytest.raises(ValueError, match="surface 1 is a coordinate break"):
            lens.merit.operands = [Operand(kind="ray_y", surface=1)]
            fresh(lens)

    @pytest.mark.parametrize("stop", range(6))
    def test_every_surface_of_a_real_lens(self, stop):
        """Each surface's own ray against one trace of the whole lens, with
        the stop on each surface in turn: on a powered surface the engine adds
        an aperture there, which is not that surface."""
        from optics import raytrace as rt

        lens = SASIAN_TRIPLET.build()
        old = lens.stop_index
        semi = min(s.semi_diameter for s in resolve(lens).surfaces)
        lens.surfaces[old].is_stop, lens.surfaces[stop].is_stop = False, True
        lens.entrance_pupil_diameter = None
        lens.surfaces[stop].semi_diameter = 0.5 * semi
        lens = fresh(lens)
        system, fields = resolve_fields(ld._merit_system(lens))
        b, seq, _ = rt.trace_field_rays(
            system, fields[2].hx, fields[2].hy, [0.0], [0.7], clip=False
        )
        z = np.cumsum([0.0] + [s.thickness for s in lens.surfaces])
        z += lens.first_surface_position
        points = b.points[0]
        where = dict(pupil_y=0.7)
        for i in range(len(lens.surfaces)):
            y, sag = (value(lens, k, surface=i, **where) for k in ("ray_y", "ray_z"))
            miss = np.abs(points[1:, 1] - y) + np.abs(points[1:, 2] - z[i] - sag)
            assert miss.min() < 1e-13
            shape = ld.surface_shape(lens.surfaces[i])
            assert sag == pytest.approx(float(shape.sag(0.0, y)), abs=1e-14)
            n1, n2 = (
                refractive_index(m, system.analysis_settings.wavelength) if m else 1.0
                for m in (
                    lens.surfaces[i - 1].material if i else None,
                    lens.surfaces[i].material,
                )
            )
            angles = [
                value(lens, k, surface=i, **where)
                for k in ("ray_incidence", "ray_refraction")
            ]
            assert n1 * math.sin(angles[0]) == pytest.approx(
                n2 * math.sin(angles[1]), rel=1e-12
            )

    def test_agrees_with_the_chief_ray_properties(self):
        lens = SASIAN_TRIPLET.build()
        assert abs(value(lens, "ray_y")) == pytest.approx(
            value(lens, "image_height"), rel=1e-12
        )
        assert value(lens, "ray_incidence") == pytest.approx(
            value(lens, "chief_ray_angle"), rel=1e-9
        )


class TestFailedRays:
    """A ray that fails gives an error that says where, not a number."""

    def test_a_ray_that_misses_the_surface(self):
        # the second surface is a sphere smaller than the beam
        after = [LensSurface(radius=0.003, thickness=0.05)]
        lens = sphere(radius=0.05, semi=0.008, after=after)
        for kind in RAY_PROPERTIES:
            with pytest.raises(ValueError, match="misses surface 1"):
                value(lens, kind, surface=1, pupil_y=1)
        with pytest.raises(ValueError, match="misses surface 1"):
            value(lens, "ray_y", pupil_y=1)
        # it is not lost before that surface, and other rays get through
        assert value(lens, "ray_y", surface=0, pupil_y=1) == pytest.approx(0.008)
        assert math.isfinite(value(lens, "ray_y", surface=1, pupil_y=0.1))

    def test_total_reflection(self):
        rows = [
            LensSurface(
                material="N-BK7", thickness=0.01, is_stop=True, semi_diameter=0.008
            ),
            LensSurface(radius=-0.01, thickness=0.05),  # sin(i') = n h / R > 1
        ]
        with pytest.raises(ValueError, match="surface 1 or is totally reflected"):
            value(lens_of(rows), "ray_refraction", surface=1, pupil_y=1)

    def test_clear_apertures_do_not_stop_a_ray(self):
        lens = sphere(after=[LensSurface(thickness=0.01, semi_diameter=1e-4)])
        assert value(lens, "ray_y", surface=1, pupil_y=1) > 9e-4

    def test_the_optimizer_says_why_it_cannot_start(self):
        lens = sphere(radius=0.05, after=[LensSurface(radius=0.003, thickness=0.05)])
        lens.surfaces[0].variables = ["thickness"]
        lens.merit = MeritSpec(
            image_weight=0.0,
            operands=[
                Operand(kind="efl"),
                Operand(kind="ray_y", surface=1, pupil_y=1.0),
            ],
        )
        with pytest.raises(ValueError, match=r"Operand 2 \(ray_y\).*misses surface 1"):
            optimize(fresh(lens))
        with pytest.raises(ValueError, match=r"Operand 2 \(ray_y\)"):
            merit_report(lens)

    def test_the_optimizer_does_not_step_to_a_lens_without_the_ray(self):
        """The edge ray exists only while the radius exceeds the ray's height:
        a target that pulls the radius below it stops short."""
        lens = sphere(radius=0.02, semi=0.008)
        lens.surfaces[0].variables = ["radius"]
        lens.merit = MeritSpec(
            image_weight=0.0,
            operands=[
                Operand(kind="ray_incidence", surface=0, pupil_y=1.0, target=2.0)
            ],
        )
        out = optimize(fresh(lens), max_evaluations=200)
        radius = out["variables"]["0.radius"]
        assert 0.008 <= radius < 0.009
        assert out["merit_after"] < out["merit_before"]
        got = value(out["lens"], "ray_incidence", surface=0, pupil_y=1.0)
        assert got == pytest.approx(math.asin(0.008 / radius), rel=1e-6)

    def test_wavefronts_need_rays(self):
        """A central obscuration takes rays from the pupil: the rest has the
        MTF and the wavefront. Over the whole stop it leaves nothing."""
        lens = ideal(1e-4)
        full = {k: value(lens, k, frequency=20) for k in MTF_PROPERTIES}
        term = value(lens, "zernike", term=4)
        lens.surfaces[1].obscuration_semi = 0.001  # the beam there is 2.8 mm
        lens = fresh(lens)
        for kind, v in full.items():
            assert 0 < value(lens, kind, frequency=20) < v - 0.01
        assert value(lens, "zernike", term=4) == pytest.approx(term, rel=1e-6)
        lens.surfaces[1].obscuration_semi = 0.02
        lens = fresh(lens)
        for kind in MTF_PROPERTIES:
            with pytest.raises(ValueError, match="No rays"):
                value(lens, kind, frequency=20)
        with pytest.raises(ValueError, match="Too few rays"):
            value(lens, "zernike", term=4)


class TestMtf:
    @pytest.mark.parametrize("frequency", [5.0, 40.0, 120.0])
    def test_a_perfect_lens_has_the_diffraction_limited_mtf(self, frequency):
        semi = 0.01
        na = math.sin(math.atan(semi / F))
        want = float(diffraction_limited_mtf(frequency * 1e3 * WL / (2 * na)))
        for kind in MTF_PROPERTIES:
            got = value(ideal(semi=semi), kind, frequency=frequency)
            assert got == pytest.approx(want, abs=1e-6)

    def test_beyond_the_cutoff_it_is_zero(self):
        assert value(ideal(), "mtf_tangential", frequency=1000) == 0.0

    def test_wavelengths_are_weighted(self):
        """The polychromatic MTF is the modulus of the weighted sum of the
        OTFs, which on axis are real: positive here, so the MTFs add."""
        lens = ideal(semi=0.01)
        lens.wavelengths, lens.wavelength_weights = [WL, 0.8 * WL], [3.0, 1.0]
        lens.surfaces[0].ideal_lens_glass = "N-BK7"
        nu = dict(frequency=10.0)
        each = [value(lens, "mtf_average", wavelength=w, **nu) for w in (0, 1)]
        limit = [
            float(diffraction_limited_mtf(1e4 * wl / (2 * math.sin(math.atan(0.1)))))
            for wl in lens.wavelengths
        ]
        assert each[0] == pytest.approx(limit[0], abs=1e-6)
        assert each[1] < limit[1] - 0.01  # out of focus: the lens is dispersive
        both = value(lens, "mtf_average", **nu)
        assert both == pytest.approx((3 * each[0] + each[1]) / 4, abs=1e-9)

    @pytest.mark.parametrize("field", [0, 1, 2])
    def test_is_what_the_mtf_analysis_reports(self, field):
        for build in (SASIAN_TRIPLET.build, DOUBLE_GAUSS.build):
            lens = build()
            nus = [10.0, 30.0]
            want = field_mtf(ld._merit_system(lens), field, nus)
            state = LensState(lens)
            for i, nu in enumerate(nus):
                at = dict(field=field, frequency=nu)
                t = state.value(Operand(kind="mtf_tangential", **at))
                s = state.value(Operand(kind="mtf_sagittal", **at))
                assert t == pytest.approx(want["tangential"][i], abs=1e-12)
                assert s == pytest.approx(want["sagittal"][i], abs=1e-12)
                average = state.value(Operand(kind="mtf_average", **at))
                assert average == pytest.approx((t + s) / 2, abs=1e-15)

    def test_the_analysis_clips_at_the_clear_apertures(self):
        """On the analyses' system the target is their MTF, clipped or not."""
        lens = SASIAN_TRIPLET.build()
        lens.surfaces[0].semi_diameter = 0.8 * resolve(lens).surfaces[0].semi_diameter
        lens.surfaces[0].semi_diameter_auto = False
        system = to_system(lens)
        target = Operand(kind="mtf_tangential", field=2, frequency=20)
        want = field_mtf(system, 2, [20.0])["tangential"][0]
        assert LensState(lens, system).value(target) == want
        assert target_value(target, lens) != pytest.approx(want, abs=1e-3)

    def test_targets_named_beforehand_are_computed_together(self, monkeypatch):
        from optics import targets as module

        calls = []

        def counted(system, field, frequencies):
            calls.append((field, tuple(frequencies)))
            return field_mtf(system, field, frequencies)

        monkeypatch.setattr(module, "field_mtf", counted)
        targets = [
            Operand(kind=kind, field=field, frequency=nu)
            for field in (0, 2)
            for nu in (10.0, 20.0)
            for kind in MTF_PROPERTIES
        ]
        lens = SASIAN_TRIPLET.build()
        state = LensState(lens, targets=targets)
        got = [state.value(t) for t in targets]
        assert calls == [(0, (10.0, 20.0)), (2, (10.0, 20.0))]
        monkeypatch.undo()
        assert got == pytest.approx([target_value(t, lens) for t in targets], abs=1e-12)


class TestZernike:
    DZ = 2e-4

    def defocus_wavefront(self, lens, rho):
        """The exact wavefront (waves) of an ideal lens at its stop imaging
        dz behind its focus: the exit pupil is the stop, D = f + dz away."""
        semi, D = lens.surfaces[0].semi_diameter, F + self.DZ
        u = np.arctan(rho * semi / F)
        path = self.DZ * np.cos(u) - np.sqrt(D**2 - (self.DZ * np.sin(u)) ** 2)
        return ((self.DZ - D) - path) / WL

    def test_defocus_of_a_perfect_lens(self):
        lens = ideal(self.DZ, semi=0.01)
        x, y, w = gaussian_pupil(20)
        rho, theta = np.hypot(x, y), np.arctan2(y, x)
        W = self.defocus_wavefront(lens, rho)
        for term in range(1, 38):
            want = float(np.sum(w * W * zernike_standard(term, rho, theta)))
            got = value(lens, "zernike", term=term)
            assert got == pytest.approx(want, abs=1e-8), term
        # to third order W020 rho^2 has the coefficient W020 / (2 sqrt 3)
        w020 = self.DZ * (1 - math.cos(math.atan(0.01 / F))) / WL
        got = value(lens, "zernike", term=4)
        assert got == pytest.approx(w020 / (2 * math.sqrt(3)), rel=0.01)

    @pytest.mark.parametrize("field", [0, 1, 2])
    def test_is_the_zernike_analysis(self, field):
        """The same terms as zernike_decompose, whose grid of rays converges
        to the target's integral over the pupil as it is refined."""
        lens = SASIAN_TRIPLET.build()
        system, fields = resolve_fields(ld._merit_system(lens))
        fraction = fields[field].hy
        got = [value(lens, "zernike", field=field, term=t) for t in range(1, 38)]
        wl = system.analysis_settings.wavelength
        for n, tol in ((51, 3e-3), (201, 3e-4)):
            z = zernike_decompose(system, n, 37, fraction)
            np.testing.assert_allclose(
                np.array(z.coefficients) / wl, got, atol=tol * max(map(abs, got))
            )

    def test_the_rms_wavefront_is_the_root_sum_of_squares(self):
        lens = SASIAN_TRIPLET.build()
        wl = lens.wavelengths[0]
        lens.wavelengths, lens.wavelength_weights = [wl], None
        lens.analysis_settings = AnalysisSettings(wavelength=wl)
        z = [value(lens, "zernike", term=t, field=1) for t in range(4, 38)]
        rms = value(lens, "wavefront_rms", field=1)
        assert math.sqrt(sum(c * c for c in z)) == pytest.approx(rms, rel=1e-4)

    def test_in_waves_of_the_chosen_wavelength(self):
        lens = ideal(self.DZ, semi=0.01, wavelengths=(F_LINE, WL))
        a = value(lens, "zernike", term=4, wavelength=1)
        assert value(lens, "zernike", term=4) == a  # the reference wavelength
        assert value(lens, "zernike", term=4, wavelength=0) != pytest.approx(a, rel=0.01)

    def test_vignetting_factors_keep_the_stop_as_the_unit_circle(self):
        lens = SASIAN_TRIPLET.build()
        h = lens.field_angle
        lens.fields = [FieldPoint(y=h), FieldPoint(y=h, vuy=0.3, vly=0.2, vux=0.1)]
        lens.field_type = "angle"
        lens = fresh(lens)
        for term in (4, 6, 7, 11):
            full, part = (value(lens, "zernike", term=term, field=k) for k in (0, 1))
            assert part == pytest.approx(full, abs=2e-3)


def two_lens_zoom(**kw) -> LensData:
    """Two ideal lenses f = 100 mm, 50 and 20 mm apart, the image at the
    paraxial focus by a solve in both configurations."""
    rows = [
        LensSurface(
            surface_type="paraxial",
            focal_length=F,
            thickness=0.05,
            is_stop=True,
            semi_diameter=0.005,
        ),
        LensSurface(
            surface_type="paraxial",
            focal_length=F,
            thickness=0.06,
            semi_diameter=0.02,
            solves={"thickness": Solve(kind="marginal_height", target=0.0)},
        ),
    ]
    return lens_of(
        rows,
        configuration_names=["wide", "tele"],
        zoom=[ZoomRow(surface=0, parameter="thickness", values=[0.05, 0.02])],
        **kw,
    )


class TestConfigurations:
    GAPS = (0.05, 0.02)

    def test_each_configuration_has_its_own_ray(self):
        lens = two_lens_zoom()
        for k, d in enumerate(self.GAPS):
            y = 0.005 * (1 - d / F)
            got = value(lens, "ray_y", configuration=k, surface=1, pupil_y=1.0)
            assert got == pytest.approx(y, rel=1e-12)

    def test_solves_follow_the_configuration(self):
        """The track and the thickness a solve gives are the configuration's
        own, not those of the first."""
        lens = two_lens_zoom(
            constraints=[
                Constraint(kind="total_track", maximum=1.0),
                Constraint(kind="center_thickness", surface=1, maximum=1.0),
            ]
        )
        rows = evaluate_constraints(lens)
        for k, d in enumerate(self.GAPS):
            bfl = F * (F - d) / (2 * F - d)
            got = {r["kind"]: r["value"] for r in rows if r["configuration"] == k}
            assert got["center_thickness"] == pytest.approx(bfl, rel=1e-9)
            assert got["total_track"] == pytest.approx(d + bfl, rel=1e-9)

    def test_merit_report_and_weights(self):
        ops = [
            Operand(kind="ray_y", surface=1, pupil_y=1.0, target=0.001, weight=7.0),
            Operand(kind="zernike", term=4, configuration=1, weight=2.0),
            Operand(kind="mtf_average", frequency=30, target=1.0, configuration=0),
        ]
        lens = two_lens_zoom(
            merit=MeritSpec(image_weight=0.0, operands=ops),
            configuration_weights=[1.0, 3.0],
        )
        rep = merit_report(lens)
        a, b = rep["configurations"]
        assert [o["index"] for o in a["operands"]] == [0, 2]
        assert [o["index"] for o in b["operands"]] == [0, 1]
        for c, d in zip((a, b), self.GAPS):
            y = 0.005 * (1 - d / F)
            assert c["operands"][0]["value"] == pytest.approx(y, rel=1e-12)
            assert c["operands"][0]["contribution"] == pytest.approx(
                (7 * (y - 0.001)) ** 2, rel=1e-9
            )
        assert rep["merit"] == pytest.approx(a["merit"] + 3 * b["merit"], rel=1e-12)

    def test_optimizing_a_zoomed_gap_on_ray_heights(self):
        """One gap per configuration, from the ray height wanted at the second
        lens: y = h (1 - d / f)."""
        lens = two_lens_zoom()
        lens.zoom[0].variable = True
        wanted = (0.0040, 0.0045)
        lens.merit = MeritSpec(
            image_weight=0.0,
            operands=[
                Operand(
                    kind="ray_y", surface=1, pupil_y=1.0, target=y, configuration=k
                )
                for k, y in enumerate(wanted)
            ],
        )
        out = optimize(fresh(lens), max_evaluations=200)
        for k, y in enumerate(wanted):
            gap = out["variables"][f"0.thickness@{k + 1}"]
            assert gap == pytest.approx(F * (1 - y / 0.005), rel=1e-6)


def target_of(kind: str) -> dict:
    """A place to measure each new kind in the Geiser triplet."""
    if kind in RAY_PROPERTIES:
        return dict(surface=3, field=1, pupil_x=0.4, pupil_y=0.6, wavelength=0)
    if kind in MTF_PROPERTIES:
        return dict(field=1, frequency=20.0)
    return dict(field=1, term=6)


class TestOptimizing:
    @pytest.mark.parametrize("kind", NEW_KINDS)
    def test_each_kind_reaches_its_target(self, kind):
        """The value of a nearby design, asked for as the target, is reached
        from the published one, and by the fresh evaluation of the result."""
        goal = SASIAN_TRIPLET.build()
        goal.surfaces[2].radius *= 1.002
        goal.surfaces[1].thickness *= 1.01
        where = target_of(kind)
        want = value(goal, kind, **where)
        lens = SASIAN_TRIPLET.build()
        start = value(lens, kind, **where)
        lens.surfaces[2].variables = ["radius"]
        lens.surfaces[1].variables = ["thickness"]
        lens.merit = MeritSpec(
            image_weight=0.0, operands=[Operand(kind=kind, target=want, **where)]
        )
        out = optimize(fresh(lens), max_evaluations=120)
        got = value(out["lens"], kind, **where)
        assert abs(got - want) < 1e-4 * abs(start - want)
        assert abs(start - want) > 1e-7

    def test_a_marginal_ray_finds_the_real_focus_of_a_sphere(self):
        """ray_y = 0 at the image: where the edge ray crosses the axis,
        R + R sin(i') / sin(i - i') from the vertex."""
        R, semi = 0.02, 0.008
        lens = sphere(R, semi)
        lens.surfaces[0].variables = ["thickness"]
        lens.merit = MeritSpec(
            image_weight=0.0, operands=[Operand(kind="ray_y", pupil_y=1.0)]
        )
        out = optimize(fresh(lens))
        i = math.asin(semi / R)
        t = math.asin(semi / R / refractive_index("N-BK7", WL))
        want = R + R * math.sin(t) / math.sin(i - t)
        assert out["variables"]["0.thickness"] == pytest.approx(want, rel=1e-8)

    @pytest.mark.parametrize(
        "operand, tol",
        [
            (Operand(kind="zernike", term=4), 1e-8),
            (Operand(kind="mtf_average", frequency=60, target=1.0), 2e-6),
        ],
    )
    def test_a_perfect_lens_is_focused(self, operand, tol):
        lens = ideal(1e-4, semi=0.01)
        lens.surfaces[1].variables = ["thickness"]
        lens.merit = MeritSpec(image_weight=0.0, operands=[operand])
        out = optimize(fresh(lens))
        assert out["variables"]["1.thickness"] == pytest.approx(F - 0.03, abs=tol)

    def test_limits_are_held(self):
        """Minimum and maximum constraints of each kind, active at the end:
        without them the default merit goes past the limit."""
        lens = SASIAN_TRIPLET.build()
        for i in (0, 2, 5):
            lens.surfaces[i].variables = ["radius"]
        free = optimize(fresh(lens), max_evaluations=60)["lens"]
        for kind, where in (
            ("ray_incidence", dict(surface=4, field=2, pupil_y=-1.0)),
            ("mtf_tangential", dict(field=2, frequency=15.0)),
            ("zernike", dict(field=2, term=7)),
        ):
            v0, v1 = value(lens, kind, **where), value(free, kind, **where)
            assert abs(v1 - v0) > 1e-6
            middle = (v0 + v1) / 2
            side = {"minimum" if v1 < v0 else "maximum": middle}
            lens.constraints = [Constraint(kind=kind, **side, **where)]
            out = optimize(fresh(lens), max_evaluations=90)
            assert out["success"], kind
            assert value(out["lens"], kind, **where) == pytest.approx(middle, rel=1e-6)


class TestDerivatives:
    VARIABLES = [(1, "thickness"), (2, "radius"), (5, "radius"), (-1, "thickness")]

    @pytest.mark.parametrize("kind", NEW_KINDS)
    @pytest.mark.parametrize(
        "build", [SASIAN_TRIPLET.build, DOUBLE_GAUSS.build], ids=["triplet", "gauss"]
    )
    def test_the_optimizers_differences_are_the_derivatives(self, kind, build):
        """The optimizer's one-sided difference, over a step h of 1e-6 of the
        variable, is f' + h f'' / 2 to the next order in h. f' and f'' come
        from fourth-order central differences over steps ten times larger,
        where round-off (or a wavefront fit that changed between the
        two points) does not matter."""
        lens = build()
        where = target_of(kind)

        def at(i, name, x):
            moved = lens.model_copy(deep=True)
            ld._set(moved.surfaces[i], name, 1 / x if name == "radius" else x)
            return value(moved, kind, **where)

        for i, name in self.VARIABLES:
            if name == "radius" and lens.surfaces[i].radius == 0:
                continue
            x0 = ld.get_parameter(lens.surfaces[i], name)
            if name == "radius":
                x0, scale = 1 / x0, max(abs(1 / x0), 1.0)
            else:
                scale = max(abs(x0), _PARAM_SCALE[name])
            h = DERIVATIVE_STEP * scale
            H = 10 * h
            f = {k: at(i, name, x0 + k * H) for k in (-2, -1, 0, 1, 2)}
            used = (at(i, name, x0 + h) - f[0]) / h
            first = (f[-2] - 8 * f[-1] + 8 * f[1] - f[2]) / (12 * H)
            second = (-f[-2] + 16 * f[-1] - 30 * f[0] + 16 * f[1] - f[2]) / (12 * H * H)
            want = first + second * h / 2
            assert used == pytest.approx(want, rel=1e-4, abs=1e-7 / scale), (i, name)


class TestModel:
    @pytest.mark.parametrize(
        "settings, message",
        [
            (dict(kind="mtf_average"), "needs a frequency"),
            (dict(kind="zernike"), "needs a term"),
            (dict(kind="zernike", term=38), "less than or equal to 37"),
            (dict(kind="mtf_average", frequency=0), "greater than 0"),
            (dict(kind="ray_y", pupil_x=0.8, pupil_y=0.8), "outside the stop"),
            (dict(kind="ray_y", frequency=10), "does not take a frequency"),
            (dict(kind="zernike", term=4, surface=1), "does not take a surface"),
            (dict(kind="spot_rms", wavelength=0), "does not take a wavelength"),
            (dict(kind="efl", pupil_y=1.0), "does not take a pupil_y"),
        ],
    )
    @pytest.mark.parametrize("model", [Operand, Constraint])
    def test_settings_are_checked(self, model, settings, message):
        with pytest.raises(ValueError, match=message):
            model(target=0.0, **settings)

    def test_surfaces_are_checked(self):
        lens = SASIAN_TRIPLET.build()
        lens.merit.operands = [Operand(kind="ray_y", surface=99)]
        with pytest.raises(ValueError, match="surface 99 does not exist"):
            fresh(lens)

    def test_a_missing_field_is_named(self):
        for kind in NEW_KINDS:
            with pytest.raises(ValueError, match="Field 7 does not exist"):
                value(SASIAN_TRIPLET.build(), kind, **{**target_of(kind), "field": 7})

    def test_the_old_kinds_are_evaluated_as_before(self):
        """target_value and the reports agree for every kind (Python targets
        are in test_python_targets.py)."""
        lens = SASIAN_TRIPLET.build()
        kinds = [k for k in ld.ConstraintKind.__args__ if k != "python"]
        assert set(NEW_KINDS) < set(kinds)
        ops = []
        for kind in kinds:
            where = target_of(kind) if kind in NEW_KINDS else {}
            if kind in ld.SURFACE_CONSTRAINTS:
                where = dict(surface=0)
            ops.append(Operand(kind=kind, **where))
        lens.merit = MeritSpec(operands=ops)
        lens.constraints = [
            Constraint(**{**o.model_dump(exclude={"weight"}), "target": 0.0}) for o in ops
        ]
        report = merit_report(fresh(lens))["configurations"][0]["operands"]
        checked = evaluate_constraints(fresh(lens))
        for o, r, c in zip(ops, report, checked, strict=True):
            v = target_value(o, lens)
            assert r["value"] == pytest.approx(v, rel=1e-12, abs=1e-15)
            assert c["value"] == pytest.approx(v, rel=1e-12, abs=1e-15)
        assert configured(lens, 0).merit.operands == ops


def test_the_scripting_api_evaluates_any_target():
    import kestrova

    lens = kestrova.Lens(SASIAN_TRIPLET.build())
    at = dict(surface=3, field=1, pupil_y=0.5, wavelength=0)
    assert lens.value("ray_incidence", **at) == value(lens.data, "ray_incidence", **at)
    mtf = lens.mtf(2, [20.0])["tangential"][0]
    assert lens.value("mtf_tangential", field=2, frequency=20.0) == mtf
    assert lens.value("zernike", field=0, term=11) == pytest.approx(
        value(lens.data, "zernike", field=0, term=11), rel=1e-9
    )
    with pytest.raises(ValueError, match="needs a frequency"):
        lens.value("mtf_average")


def test_the_api_reports_and_optimizes_new_targets():
    from fastapi.testclient import TestClient

    from api.main import app

    client = TestClient(app)
    lens = ideal(1e-4, semi=0.01)
    lens.surfaces[1].variables = ["thickness"]
    lens.merit = MeritSpec(
        image_weight=0.0,
        operands=[
            Operand(kind="zernike", term=4),
            Operand(kind="ray_y", surface=1, pupil_y=1.0, target=0.007, weight=0),
        ],
    )
    body = json.loads(lens.model_dump_json())
    r = client.post("/api/lens/merit", json={"lens": body}).json()
    values = [o["value"] for o in r["configurations"][0]["operands"]]
    assert values[1] == pytest.approx(0.007, rel=1e-12)
    out = client.post("/api/lens/optimize", json={"lens": body}).json()
    assert out["variables"]["1.thickness"] == pytest.approx(F - 0.03, abs=1e-8)
    bad = dict(body, merit={"operands": [{"kind": "ray_y", "surface": 1, "field": 9}]})
    r = client.post("/api/lens/merit", json={"lens": bad})
    assert r.status_code == 400
    assert "Operand 1 (ray_y): Field 9 does not exist" in r.text
