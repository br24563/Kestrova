"""
Tests for Code V (.seq) and Zemax (.zmx) lens files (optics.io.lensfile).

References:
- a lens written and read back must keep its first-order properties and
  Seidel sums (computed independently from each prescription) to round-off,
  and writing it again must give the same file;
- hand-written files in other units (inches) are checked against the values
  converted by hand: 1 in = 25.4 mm; an even asphere coefficient of r^(2k+4)
  scales as length^-(2k+3);
- Zemax vignetting maps to Code V's factors by VD = (vl - vu)/2,
  VC = (vu + vl)/2 (both describe the pupil -(1 - vl) .. (1 - vu)).
"""

import math

import pytest

from optics import lens_data as ld
from optics import raytrace as rt
from optics.io import lensfile as LF
from optics.lens_data import (
    Constraint,
    FieldPoint,
    LensData,
    LensSurface,
    Operand,
    Solve,
    aperture_of,
)
from optics.materials import C_LINE, D_LINE, F_LINE
from optics.reference_lenses import get_reference


def doublet():
    return LensData(
        name="Test doublet",
        surfaces=[
            LensSurface(label="STO", is_stop=True, semi_diameter=0.01, thickness=0.002),
            LensSurface(element="D", radius=0.06131, thickness=0.006, material="N-BK7",
                        variables=["radius"]),
            LensSurface(element="D", radius=-0.04385, thickness=0.0025,
                        material="MODEL:1.65:34", surface_type="even_asphere",
                        conic=-0.3, aspheric_coefficients=[1.2e-3, -4e-6]),
            LensSurface(element="D", radius=-0.12886, thickness=0.095,
                        solves={"thickness": Solve(kind="marginal_height")}),
        ],
        object_distance=None, field_angle=math.radians(1),
        wavelengths=[F_LINE, D_LINE, C_LINE], wavelength_weights=[1, 2, 1],
        fields=[FieldPoint(y=0), FieldPoint(y=math.radians(0.7), weight=2),
                FieldPoint(y=math.radians(1), vuy=0.1, vly=0.2)],
        field_type="angle", analysis_settings={"wavelength": D_LINE},
    )


def cassegrain():
    return LensData(
        surfaces=[
            LensSurface(label="M1", radius=-1.0, conic=-1.0, material="MIRROR",
                        is_stop=True, semi_diameter=0.05, thickness=-0.35),
            LensSurface(label="M2", radius=-0.4, conic=-2.5, material="MIRROR",
                        thickness=0.6),
        ],
        object_distance=None, field_angle=math.radians(0.2),
        wavelengths=[D_LINE], analysis_settings={"wavelength": D_LINE},
    )


def tilted():
    return LensData(
        surfaces=[
            LensSurface(label="STO", is_stop=True, semi_diameter=0.005, thickness=0.01),
            LensSurface(label="CB", surface_type="coordinate_break", decenter_y=1e-4,
                        tilt_x=math.radians(0.5), thickness=0.0),
            LensSurface(element="L", radius=0.05, thickness=0.004, material="N-SF5"),
            LensSurface(element="L", radius=-0.05, thickness=0.09),
        ],
        object_distance=0.2, object_height=0.002,
        wavelengths=[D_LINE], analysis_settings={"wavelength": D_LINE},
    )


def summary(lens):
    s = ld.to_system(lens)
    fo = rt.first_order(s)
    out = [fo.efl, fo.image_z]
    try:
        ss = rt.seidel_sums(s)
        out += [ss.S1, ss.S2, ss.S3, ss.S4]
    except ValueError:
        pass
    return out


FORMATS = {
    "seq": (LF.write_codev, LF.read_codev),
    "zmx": (LF.write_zemax, LF.read_zemax),
}


class TestRoundTrip:

    @pytest.mark.parametrize("fmt", FORMATS)
    @pytest.mark.parametrize("make", [doublet, cassegrain])
    def test_optics_survive_and_files_are_stable(self, fmt, make):
        write, read = FORMATS[fmt]
        lens = make()
        text, _ = write(lens)
        back = read(text)
        assert back.warnings == []
        assert summary(back.lens) == pytest.approx(summary(lens), rel=1e-12, abs=1e-15)
        assert write(back.lens)[0] == write(read(write(back.lens)[0]).lens)[0]

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_system_data_survive(self, fmt):
        write, read = FORMATS[fmt]
        back = read(write(doublet())[0]).lens
        assert back.name == "Test doublet"
        assert back.wavelengths == pytest.approx([F_LINE, D_LINE, C_LINE], rel=1e-9)
        assert back.wavelength_weights == [1, 2, 1]
        assert back.analysis_settings.wavelength == pytest.approx(D_LINE, rel=1e-9)
        assert [f.weight for f in back.fields] == [1, 2, 1]
        assert back.fields[2].y == pytest.approx(math.radians(1), rel=1e-9)
        assert (back.fields[2].vuy, back.fields[2].vly) == pytest.approx((0.1, 0.2))
        s = back.surfaces[2]
        assert s.material == "MODEL:1.65:34"
        assert s.conic == pytest.approx(-0.3)
        assert s.aspheric_coefficients == pytest.approx([1.2e-3, -4e-6], rel=1e-9)
        assert back.surfaces[0].is_stop and back.surfaces[0].semi_diameter == pytest.approx(0.01)

    def test_codev_keeps_variables_and_the_image_solve(self):
        text, warnings = LF.write_codev(doublet())
        assert warnings == []
        assert "PIM" in text and "CCY S2 0" in text
        back = LF.read_codev(text).lens
        assert back.surfaces[1].variables == ["radius"]
        assert back.surfaces[3].solves["thickness"].kind == "marginal_height"

    def test_zemax_reports_what_it_writes_as_values(self):
        _, warnings = LF.write_zemax(doublet())
        assert any("variable radius" in w for w in warnings)
        assert any("thickness solve written as its current value" in w for w in warnings)

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_coordinate_breaks_round_trip(self, fmt):
        write, read = FORMATS[fmt]
        back = read(write(tilted())[0]).lens
        cb = back.surfaces[1]
        assert cb.surface_type == "coordinate_break"
        assert cb.decenter_y == pytest.approx(1e-4)
        assert cb.tilt_x == pytest.approx(math.radians(0.5))
        a = rt.build_sequence(ld.to_system(tilted()))
        b = rt.build_sequence(ld.to_system(back))
        assert b.image_origin == pytest.approx(a.image_origin, abs=1e-12)


class TestHandWrittenFiles:

    def test_codev_in_inches(self):
        text = """! a singlet in inches
LEN NEW
TITLE 'Inch singlet'
DIM I
WL 656.27 587.56 486.13
REF 2
WTW 1 1 1
EPD 1.0
YAN 0 5
SO 0 1e20
STO 4.0 0.2 NBK7_SCHOTT
S -4.0 3.8
  CIR 0.6
  ASP
  A 1.0E-3
SI 0 0
PIM
THC S1 0
POL Y
GO
"""
        res = LF.read_codev(text)
        lens = res.lens
        inch = 25.4e-3
        assert lens.name == "Inch singlet"
        assert lens.entrance_pupil_diameter == pytest.approx(inch)
        assert lens.surfaces[0].material == "N-BK7"
        assert lens.surfaces[0].radius == pytest.approx(4 * inch)
        assert lens.surfaces[1].semi_diameter == pytest.approx(0.6 * inch)
        # A (r^4) in in^-3 -> m^-3
        assert lens.surfaces[1].aspheric_coefficients[0] == pytest.approx(1e-3 / inch**3)
        assert lens.fields[1].y == pytest.approx(math.radians(5))
        assert lens.surfaces[0].variables == ["thickness"]
        assert lens.analysis_settings.wavelength == pytest.approx(587.56e-9)
        assert res.warnings == ["Code V command POL not interpreted (1x)"]

    def test_codev_solve_and_variable_on_one_thickness(self):
        res = LF.read_codev(
            "SO 0 1e20\nSTO 50 5 NBK7_SCHOTT\nS -50 90\nSI 0 0\nPIM\nTHC S2 0\n"
        )
        last = res.lens.surfaces[1]
        assert "thickness" in last.solves and last.variables == []
        assert any("kept the solve" in w for w in res.warnings)

    def test_codev_model_glass_and_object_height(self):
        text = "DIM M\nWL 587.56\nYOB 0 2\nSO 0 200\nSTO 50 5 1.62:36.3\nS -50 90\nSI 0 0\n"
        lens = LF.read_codev(text).lens
        assert lens.surfaces[0].material == "MODEL:1.62:36.3"
        assert lens.object_distance == pytest.approx(0.2)
        assert lens.field_type == "object_height" and lens.fields[1].y == pytest.approx(2e-3)

    def test_zemax_in_inches_with_vignetting(self):
        text = """VERS 0
NAME Inch lens
UNIT IN
ENPD 1
WAVM 1 0.58756 2
PWAV 1
FTYP 1 0 2 1 0 0 0
YFLN 0 0.1
XFLN 0 0
FWGN 1 1
VDYN 0 0.05
VCYN 0 0.15
SURF 0
  TYPE STANDARD
  DISZ 10
SURF 1
  STOP
  TYPE EVENASPH
  CURV 0.25
  PARM 2 1e-3
  GLAS ___BLANK 1 0 1.62 36.3 0 0 0 0 0 0
  DISZ 0.2
SURF 2
  TYPE PARAXIAL
  PARM 1 4
  DISZ 4
SURF 3
  TYPE STANDARD
  DISZ 0
"""
        lens = LF.read_zemax(text).lens
        inch = 25.4e-3
        s = lens.surfaces[0]
        assert s.radius == pytest.approx(4 * inch)
        assert s.aspheric_coefficients[0] == pytest.approx(1e-3 / inch**3)
        assert s.material == "MODEL:1.62:36.3"
        assert lens.surfaces[1].surface_type == "paraxial"
        assert lens.surfaces[1].focal_length == pytest.approx(4 * inch)
        assert lens.object_distance == pytest.approx(10 * inch)
        assert lens.entrance_pupil_diameter == pytest.approx(inch)
        f = lens.fields[1]
        assert f.y == pytest.approx(0.1 * inch)
        # VD = 0.05, VC = 0.15 -> vu = VC - VD = 0.10, vl = VC + VD = 0.20
        assert (f.vuy, f.vly) == pytest.approx((0.10, 0.20))

    def test_vignetting_conversion_is_inverse(self):
        for vu, vl in ((0.1, 0.2), (0.0, 0.5), (0.3, 0.3)):
            assert LF._vignetting_from_zemax(*LF._vignetting_to_zemax(vu, vl)) == \
                pytest.approx((vu, vl))

    def test_asphere_units_in_the_file(self):
        text, _ = LF.write_codev(doublet())
        # 1.2e-3 m^-3 = 1.2e-12 mm^-3
        line = next(ln for ln in text.splitlines() if ln.strip().startswith("A "))
        assert float(line.split()[1]) == pytest.approx(1.2e-12, rel=1e-15)

    def test_numbers_are_written_at_full_precision(self):
        lens = doublet()
        lens.surfaces[1].radius = 0.0613101234567891
        lens.fields[2].y = math.radians(5 / 60)  # 5 arcminutes, as Hubble's field
        for write, read in ((LF.write_codev, LF.read_codev), (LF.write_zemax, LF.read_zemax)):
            back = read(write(lens)[0]).lens
            assert back.surfaces[1].radius == pytest.approx(lens.surfaces[1].radius, rel=1e-14)
            assert back.fields[2].y == pytest.approx(lens.fields[2].y, rel=1e-14)


class TestErrors:

    def test_codev_has_no_paraxial_surface(self):
        lens = LensData(
            surfaces=[LensSurface(surface_type="paraxial", focal_length=0.1, is_stop=True,
                                  semi_diameter=0.005, thickness=0.1)],
            object_distance=None, wavelengths=[D_LINE],
            analysis_settings={"wavelength": D_LINE})
        with pytest.raises(ValueError, match="paraxial"):
            LF.write_codev(lens)
        assert "TYPE PARAXIAL" in LF.write_zemax(lens)[0]

    def test_incomplete_or_unknown_files(self):
        with pytest.raises(ValueError, match="No surfaces"):
            LF.read_codev("WL 550\nGO\n")
        with pytest.raises(ValueError, match="not in the material catalog"):
            LF.read_codev("SO 0 1e20\nSTO 10 1 UNOBTAINIUM\nSI 0 0\n")
        with pytest.raises(ValueError, match="not supported"):
            LF.read_zemax("SURF 0\nDISZ INFINITY\nSURF 1\nTYPE SZERNSAG\nSURF 2\n")
        with pytest.raises(ValueError, match="Unsupported"):
            LF.read_lens_file("x", "lens.txt")

    def test_missing_stop_is_reported(self):
        res = LF.read_codev("SO 0 1e20\nS 50 5 NBK7_SCHOTT\nS -50 90\nSI 0 0\n")
        assert res.lens.surfaces[0].is_stop
        assert any("No stop" in w for w in res.warnings)


class TestCodeVApertures:
    """CIR with qualifiers, on hand-written files (lens units mm): a plain
    CIR is the clear aperture, CIR OBS a central obscuration of that
    radius, CIR EDG an edge aperture Kestrova has no field for."""

    LENS = "DIM M\nWL 550\nEPD 10\nSO 0 1e20\nSTO 50 5 NBK7_SCHOTT\n{s1}S -50 90\n{s2}SI 0 0\n"

    def read(self, s1="", s2=""):
        return LF.read_codev(self.LENS.format(s1=s1, s2=s2))

    def test_obscuration_on_the_current_surface(self):
        res = self.read(s1="CIR 12\nCIR OBS 2\n")
        s = res.lens.surfaces[0]
        assert s.semi_diameter == pytest.approx(0.012)
        assert s.obscuration_semi == pytest.approx(0.002)
        assert not any("CIR" in w for w in res.warnings)

    def test_qualifiers_on_a_numbered_surface(self):
        res = self.read(s2="CIR S1 OBS 2\nCIR S2 11\n")
        assert res.lens.surfaces[0].obscuration_semi == pytest.approx(0.002)
        assert res.lens.surfaces[1].semi_diameter == pytest.approx(0.011)

    def test_lower_case_qualifier(self):
        res = self.read(s1="cir obs 2\n")
        assert res.lens.surfaces[0].obscuration_semi == pytest.approx(0.002)

    def test_edge_aperture_is_listed_and_leaves_the_clear_aperture(self):
        res = self.read(s1="CIR 12\nCIR EDG 13\n")
        assert res.lens.surfaces[0].semi_diameter == pytest.approx(0.012)
        assert any("Surface 0" in w and "CIR EDG" in w for w in res.warnings)

    def test_unknown_qualifier_is_listed(self):
        res = self.read(s1="CIR HOL 3\n")
        assert res.lens.surfaces[0].semi_diameter is None
        assert res.lens.surfaces[0].obscuration_semi is None
        assert any("CIR HOL" in w for w in res.warnings)

    def test_zoomed_qualified_aperture_is_listed(self):
        text = self.LENS.format(s1="", s2="").replace(
            "SI 0 0\n", "SI 0 0\nZOO 2\nZOO CIR S1 EDG 12 13\n"
        )
        res = LF.read_codev(text)
        assert any("ZOO CIR S1" in w for w in res.warnings)

    def test_bad_surface_number(self):
        res = self.read(s2="CIR S9 OBS 2\n")
        assert any("CIR S9" in w and "no such surface" in w for w in res.warnings)

    def test_obscuration_round_trips_through_codev(self):
        lens = doublet()
        lens.surfaces[1].semi_diameter = 0.012
        lens.surfaces[1].obscuration_semi = 0.003
        text, warnings = LF.write_codev(lens)
        assert "CIR OBS 3" in text
        assert not any("obscuration" in w for w in warnings)
        back = LF.read_codev(text).lens
        assert back.surfaces[1].obscuration_semi == pytest.approx(0.003, rel=1e-14)
        assert back.surfaces[1].semi_diameter == pytest.approx(0.012, rel=1e-14)

    def test_zemax_still_reports_the_obscuration(self):
        lens = doublet()
        lens.surfaces[1].obscuration_semi = 0.003
        assert any("obscuration" in w for w in LF.write_zemax(lens)[1])


#: A synthetic lens in the syntax OpticStudio 2025 writes (line layouts
#: checked against a file it saved; the lens itself is made up): 8-field
#: FTYP with the field and wavelength counts, 24 wavelength slots of which
#: the first FTYP-count are used, DIAM <value> <0 automatic | 1 fixed> ...,
#: and circular (CLAP min max) and floating (FLAP) apertures.
OPTICSTUDIO = """VERS 251111 60 1154525 01154525
MODE SEQ
NAME Synthetic singlet
AUTH
UNIT MM X W X CM MR CPMM LU
{aperture}
ENVD 20 1 0
GFAC 0 0
GCAT SCHOTT
RAIM 0 0 1 1 0 0 0 0 0 1
FTYP {ftype} 0 2 3 0 0 0 2
XFLN 0 0 0 0 0 0 0 0 0 0 0 0
YFLN 0 5 0 0 0 0 0 0 0 0 0 0
FWGN 1 1 1 1 1 1 1 1 1 1 1 1
VDXN 0 0
VDYN 0 0
VCXN 0 0
VCYN 0 0
""" + "".join(
    f"WAVM {k} {w} 1\n"
    for k, w in enumerate([0.58756, 0.48613, 0.65627] + [0.55] * 21, start=1)
) + """PWAV 1
SURF 0
  TYPE STANDARD
  CURV 0.0 0 0 0 0 ""
  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0
  DISZ INFINITY
SURF 1
  SSID 3
  STOP
  TYPE STANDARD
  CURV 0.02 0 0 0 0 ""
  COAT MGF2
  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0
  MIRR 2 0
  SLAB 4
  DISZ 5
  GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0
  DIAM 6 1 0 0 1 ""
  MEMA 6.5 0 0 0 1 ""
  CLAP {clap_min} 6 0
SURF 2
  TYPE STANDARD
  CURV -0.02 0 0 0 0 ""
  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0
  DISZ 45
  DIAM 5.8 1 0 0 1 ""
  FLAP 0 5.8 0
SURF 3
  TYPE STANDARD
  CURV 0.0 0 0 0 0 ""
  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0
  DISZ 0
  DIAM 2.5 0 0 0 1 ""
SURF 4
  TYPE STANDARD
  CURV 0.0 0 0 0 0 ""
  DISZ 0
  DIAM 1 0 0 0 1 ""
BLNK
TOL TOFF   0   0 0 0   0 0 0 0 0
MNUM {mnum} 1
MOFF   0   1 "" 0 0 0 1 1 0 0.0 "" 0
"""


def opticstudio(aperture="ENPD 10", ftype=2, clap_min=0, mnum=1):
    return OPTICSTUDIO.format(
        aperture=aperture, ftype=ftype, clap_min=clap_min, mnum=mnum
    )


class TestOpticStudioFiles:

    def test_counts_from_ftyp(self):
        res = LF.read_zemax(opticstudio())
        lens = res.lens
        assert lens.wavelengths == pytest.approx([587.56e-9, 486.13e-9, 656.27e-9])
        assert len(lens.fields) == 2
        assert lens.fields[1].y == pytest.approx(0.005)
        assert lens.field_type == "paraxial_image_height"
        assert lens.entrance_pupil_diameter == pytest.approx(0.010)

    def test_apertures(self):
        s = LF.read_zemax(opticstudio(clap_min=1.5)).lens.surfaces
        assert s[0].semi_diameter == pytest.approx(0.006)  # CLAP max
        assert s[0].obscuration_semi == pytest.approx(0.0015)  # CLAP min
        assert s[1].semi_diameter == pytest.approx(0.0058)  # FLAP at DIAM
        assert s[2].semi_diameter is None  # DIAM automatic, no aperture

    def test_only_what_matters_is_listed(self):
        res = LF.read_zemax(opticstudio())
        coat = [w for w in res.warnings if "COAT" in w]
        assert coat and "Surface 0" in coat[0]
        unread = [w for w in res.warnings if "not interpreted" in w]
        assert len(unread) == 1  # one line, not one per keyword
        for quiet in ("ENVD", "GFAC", "MNUM", "MOFF", "HIDE", "GCAT"):
            assert quiet not in " ".join(res.warnings)

    def test_real_image_height_fields(self):
        res = LF.read_zemax(opticstudio(ftype=3))
        assert res.lens.field_type == "paraxial_image_height"
        assert any("real image height" in w for w in res.warnings)

    @pytest.mark.parametrize(
        "line, kind, value",
        [
            ("OBNA 0.05 0", "object_na", 0.05),
            ("OBNA 30 1", "object_na", 0.5),  # half angle of the cone, degrees
            ("FNUM 4 0", "image_f_number", 4.0),
            ("FNUM 4 1", "working_f_number", 4.0),
        ],
    )
    def test_f_number_and_na_apertures(self, line, kind, value):
        lens = LF.read_zemax(opticstudio(aperture=line)).lens
        got_kind, got = aperture_of(lens)
        assert got_kind == kind and got == pytest.approx(value, rel=1e-14)

    def test_several_configurations_are_reported(self):
        res = LF.read_zemax(opticstudio(mnum=3))
        assert any("3 configurations" in w for w in res.warnings)

    def test_environment_other_than_20c_1atm_is_reported(self):
        text = opticstudio().replace("ENVD 20 1 0", "ENVD 35 1 0")
        assert any("ENVD" in w for w in LF.read_zemax(text).warnings)

    def test_both_odd_asphere_spellings_read(self):
        for spelling in ("ODDASPHE", "ODDASPH"):
            text = opticstudio().replace(
                '  TYPE STANDARD\n  CURV -0.02 0 0 0 0 ""',
                f'  TYPE {spelling}\n  CURV -0.02 0 0 0 0 ""\n  PARM 3 1e-5',
            )
            s = LF.read_zemax(text).lens.surfaces[1]
            assert s.surface_type == "odd_asphere"

    def test_odd_asphere_is_written_with_the_8_letter_code(self):
        lens = doublet()
        lens.surfaces[2].surface_type = "odd_asphere"
        lens.surfaces[2].odd_coefficients = [2e-3]
        assert "TYPE ODDASPHE\n" in LF.write_zemax(lens)[0]

    def test_written_apertures_clip_in_opticstudio(self):
        """A Kestrova clear aperture is written with a circular aperture
        (OpticStudio does not clip rays at a semi-diameter alone) and reads
        back the same."""
        lens = doublet()
        lens.surfaces[1].semi_diameter = 0.012
        lens.surfaces[1].obscuration_semi = 0.003
        text, warnings = LF.write_zemax(lens)
        assert "DIAM 12 1 0 0 1" in text and "CLAP 3 12 0" in text
        assert not any("obscuration" in w for w in warnings)
        back = LF.read_zemax(text).lens.surfaces[1]
        assert back.semi_diameter == pytest.approx(0.012, rel=1e-14)
        assert back.obscuration_semi == pytest.approx(0.003, rel=1e-14)

    def test_files_from_older_kestrova_keep_their_apertures(self):
        """Kestrova wrote DIAM with one field and no aperture: read as fixed."""
        text = opticstudio().replace('  DIAM 2.5 0 0 0 1 ""', "  DIAM 2.5")
        assert LF.read_zemax(text).lens.surfaces[2].semi_diameter == pytest.approx(0.0025)

    def test_utf16_files_open(self, tmp_path):
        """OpticStudio saves UTF-16 with a byte-order mark."""
        import kestrova

        raw = opticstudio().encode("utf-16")
        assert LF.decode_lens_file(raw).startswith("VERS")
        path = tmp_path / "singlet.zmx"
        path.write_bytes(raw)
        assert len(kestrova.open_lens(path).data.surfaces) == 3


def test_endpoints():
    from fastapi.testclient import TestClient

    from api.main import app

    client = TestClient(app)
    lens = doublet()
    for fmt in ("seq", "zmx"):
        r = client.post("/api/lens/export", json={"lens": lens.model_dump(), "format": fmt})
        assert r.status_code == 200
        body = r.json()
        assert body["filename"] == f"Test_doublet.{fmt}"
        up = client.post("/api/lens/import",
                         files={"file": (body["filename"], body["content"], "text/plain")})
        assert up.status_code == 200
        back = LensData.model_validate(up.json()["lens"])
        assert summary(back) == pytest.approx(summary(lens), rel=1e-12, abs=1e-15)
    bad = client.post("/api/lens/import", files={"file": ("x.seq", "WL 550\n", "text/plain")})
    assert bad.status_code == 400 and "No surfaces" in bad.json()["detail"]
    para = LensData(
        surfaces=[LensSurface(surface_type="paraxial", focal_length=0.1, is_stop=True,
                              semi_diameter=0.005, thickness=0.1)],
        object_distance=None, wavelengths=[D_LINE], analysis_settings={"wavelength": D_LINE})
    r = client.post("/api/lens/export", json={"lens": para.model_dump(), "format": "seq"})
    assert r.status_code == 400


@pytest.mark.parametrize("write", [LF.write_codev, LF.write_zemax])
def test_constraints_and_merit_operands_are_reported_as_lost(write):
    lens = get_reference("geiser-triplet").build()
    lens.constraints, lens.merit.operands = [], []
    assert not [w for w in write(lens)[1] if "not written" in w]
    lens.constraints = [Constraint(kind="efl", target=0.1)]
    lens.merit.operands = [
        Operand(kind="ray_y", surface=1, pupil_y=1.0),
        Operand(kind="mtf_average", frequency=40.0, target=0.5),
    ]
    (lost,) = [w for w in write(lens)[1] if "not written" in w]
    assert lost.startswith("1 constraint and 2 merit operands not written")
