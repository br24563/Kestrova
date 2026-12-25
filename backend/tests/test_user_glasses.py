"""
The user's own glasses: private catalogs in .seq files, imported AGF
catalogs, and the self-contained material names both become.

The AGF formulas are checked against values Optiland 0.7.0 gives for the
same made-up coefficients. Outside CI, the 2,409 glasses of the AGF files
that come with ZemaxGlass were compared with it too (see VALIDATION.md).
"""

import pytest
from fastapi.testclient import TestClient

from ai.lens_engine import canonical_material
from optics import glass_library
from optics.environment import glass_index
from optics.glass_expert import substitute_glasses
from optics.io import project
from optics.io.agf import read_agf
from optics.io.lensfile import read_codev, read_zemax, write_codev, write_zemax
from optics.lens_data import LensData, LensSurface, to_system
from optics.materials import (
    C_LINE,
    D_LINE,
    F_LINE,
    MATERIALS,
    abbe_number,
    agf_dispersion,
    get_material,
    material_label,
    perturbed_glass_name,
    refractive_index,
    table_glass_name,
    user_glass_name,
)
from optics.raytrace import first_order
from optics.thermal.material import index_change

FdC = [C_LINE, D_LINE, F_LINE]
MELT = table_glass_name("MELT7", FdC, [1.61503, 1.618, 1.6248])
SCHOTT_FORM = [2.2718929, -0.010108077, 0.010592509]
SCHOTT_FORM += [0.00020816965, -7.6472538e-6, 4.9240991e-7]

#: AGF formula number: (coefficients, Optiland's n at 0.45, 0.5875618, 1.2 um)
OPTILAND = {
    1: (
        [2.27, -0.0101, 0.0106, 0.000208, -7.6e-06, 4.9e-07],
        [1.5247127543933605, 1.5161835173022178, 1.5042988361648104],
    ),
    2: (
        [1.04, 0.006, 0.232, 0.02, 1.01, 103.6],
        [1.5255170719576456, 1.5169985615934674, 1.5051187920863076],
    ),
    3: (
        [1.5, 0.004, 1e-05, -0.003, -2e-05, 1e-07],
        [1.522642721337227, 1.5116704965883878, 1.498476703477277],
    ),
    4: (
        [0.26, 1.0, 0.1, 0.01, 9.9],
        [1.520475521111707, 1.5131847129084435, 1.5056192929041914],
    ),
    5: (
        [1.49, 0.012, 0.0005],
        [1.5248461562962954, 1.5136391357097028, 1.5002641408938586],
    ),
    6: (
        [1.0, 0.006, 0.2, 0.02, 0.9, 100.0, 0.05, 150.0],
        [1.500186111809124, 1.492230893629868, 1.4810020251545641],
    ),
    7: (
        [2.7359, 0.01878, 0.01822, 0.01354],
        [1.6837661021497097, 1.6699267158121955, 1.6521535021327691],
    ),
    8: (
        [2.0, 0.7, 0.02, 0.01],
        [1.6657392739462928, 1.655171991202336, 1.6417853559249385],
    ),
    9: (
        [1.3, 0.95, 0.012, 1.0, 110.0],
        [1.5192097338411183, 1.51031864065644, 1.4982385120913542],
    ),
    10: (
        [2.27, -0.01, 0.0106, 0.0002, -5e-06, 4e-07, 1e-08, -1e-09],
        [1.5247454194767454, 1.5161919932609593, 1.5043456988899282],
    ),
    11: (
        [1.0, 0.006, 0.2, 0.02, 0.9, 100.0, 0.05, 150.0, 0.01, 200.0],
        [1.500182733803794, 1.4922250998467659, 1.480977540799445],
    ),
    12: (
        [2.27, -0.01, 0.0106, 0.0002, -5e-06, 4e-07, -0.0001, 2e-06],
        [1.5247392055355233, 1.516187612364433, 1.5042787614779807],
    ),
    13: (
        [2.27, -0.01, -0.0001, 0.0106, 0.0002, -5e-06, 4e-07, 1e-08, -1e-09],
        [1.524744074784459, 1.5161880629168185, 1.504276776982423],
    ),
}

#: A made-up catalog: a formula-1 glass with thermal data, a wrapped record
#: (as in Nikon's catalog), an infrared glass and two that cannot be read.
AGF = """CC A made-up catalog
NM MYCROWN 1 517642 1.516800 64.17 0 1 1
GC a comment
ED 7.100000E+000 8.300000E+000 2.510000E+000 -9.000000E-004 0
CD 2.271892900E+000 -1.010807700E-002 1.059250900E-002 2.081696500E-004 -7.647253800E-006 4.924099100E-007
TD 1.860000E-006 1.310000E-008 -1.370000E-011 4.340000E-007 6.270000E-010 1.700000E-001 2.500000E+001
LD 3.340000E-001 2.325400E+000
IT 4.000000E-001 9.900000E-001 1.000000E+001
NM WRAPPED 13 1 1.516188 64.0 0 0 1
CD 2.27 -0.01 -0.0001 0.0106
0.0002 -5e-06 4e-07 1e-08
-1e-09 0.0
LD 0.4
1.5
NM IRGLASS 2 1 1.0 0 0 1
CD 5.0 0.05 1.0 0.2 0.5 900.0
LD 3.0 12.0
NM N-BK7 1 1 1.6 50 0 1
CD 2.56 0 0 0 0 0
LD 0.4 0.7
NM SHORT 1 1 1.5 60 0 1
CD 2.25 0.001 0.01
NM STRANGE 14 1 1.5 60 0 1
CD 2.25 0 0 0 0 0 0 0 0 0
"""


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("KESTROVA_DATA_DIR", str(tmp_path))
    return tmp_path


def singlet(material, **kw):
    return LensData(
        name="user glass",
        entrance_pupil_diameter=0.02,
        wavelengths=FdC,
        surfaces=[
            LensSurface(radius=0.06, thickness=0.006, material=material, is_stop=True),
            LensSurface(radius=-0.05, thickness=0.09),
        ],
        **kw,
    )


class TestMaterialNames:
    @pytest.mark.parametrize("formula", OPTILAND)
    def test_agf_formulas_match_optiland(self, formula):
        c, expected = OPTILAND[formula]
        d = agf_dispersion(formula, c)
        for lam, n in zip((0.45, 0.5875618, 1.2), expected):
            assert d.n(lam) == pytest.approx(n, abs=1e-14)

    def test_table_gives_back_its_own_indices(self):
        assert [refractive_index(MELT, w) for w in FdC] == [1.61503, 1.618, 1.6248]
        assert get_material(MELT).nd == 1.618
        vd = (1.618 - 1) / (1.6248 - 1.61503)
        assert abbe_number(MELT) == pytest.approx(vd, rel=1e-12)

    @pytest.mark.parametrize("glass", ["N-BK7", "N-SF6", "S-LAH79", "N-KZFS4"])
    def test_table_between_its_wavelengths(self, glass):
        """Three lines of a catalog glass give the index between them to a
        few parts in 1e5 (N-SF6), against the glass's own formula."""
        t = table_glass_name("T", FdC, [refractive_index(glass, w) for w in FdC])
        for lam in (500e-9, 520e-9, 546.074e-9, 610e-9, 632.8e-9):
            error = refractive_index(t, lam) - refractive_index(glass, lam)
            assert abs(error) < 4e-5

    def test_infrared_table(self):
        wl = [8e-6, 10e-6, 12e-6]
        t = table_glass_name("GE", wl, [refractive_index("Ge", w) for w in wl])
        assert refractive_index(t, 9e-6) == pytest.approx(
            refractive_index("Ge", 9e-6), abs=2e-4
        )
        assert get_material(t).nd is None and abbe_number(t) is None
        with pytest.raises(ValueError, match="^GE: 587.6 nm is outside"):
            refractive_index(t)

    def test_table_allows_for_rounded_wavelengths_only(self):
        assert refractive_index(MELT, 656.9e-9) == pytest.approx(1.61503, abs=5e-5)
        with pytest.raises(ValueError, match="MELT7: 700.0 nm is outside"):
            refractive_index(MELT, 700e-9)

    def test_single_wavelength(self):
        g = table_glass_name("LASER", [1064e-9], [1.75])
        assert refractive_index(g, 1064e-9) == 1.75
        with pytest.raises(ValueError, match="outside"):
            refractive_index(g, 1.1e-6)

    @pytest.mark.parametrize(
        "bad, message",
        [
            ("GLASS:X", "is written GLASS:"),
            ("GLASS:X:AGF99:1,2:", "unknown AGF dispersion formula 99"),
            ("GLASS:X:AGF1:2.25,0.1:", "needs 6 coefficients, not 2"),
            ("GLASS:X:TABLE:0.5=1.5,0.5=1.6:", "given twice"),
            ("GLASS:X:TABLE:0.5=-1.5:", "must be positive"),
            ("GLASS:X:CUBIC:1:", "unknown form"),
            ("GLASS:X:AGF5:1.5,0,0:2,1", "bad wavelength range"),
            ("GLASS:X:AGF5:1.5,0,0::colour=3", "not a property"),
        ],
    )
    def test_bad_names_say_what_is_wrong(self, bad, message):
        with pytest.raises(ValueError, match=message):
            get_material(bad)

    def test_perturbed_and_labelled(self):
        """An index tolerance works on a user glass, whose name has colons."""
        p = perturbed_glass_name(MELT, 1e-3, 0.0)
        assert refractive_index(p) == pytest.approx(1.619, abs=1e-12)
        assert material_label(p) == "PERTURB:MELT7:0.001:0"
        assert material_label(MELT) == "MELT7"
        assert material_label("N-BK7") == "N-BK7" and material_label(None) == ""


class TestPrivateCatalog:
    SEQ = """LEN NEW
DIM M
EPD 20
WL 656.2725 587.5618 486.1327
REF 2
YAN 0
PRV
  PWL 656.2725 587.5618 486.1327
  'OPT1' 1.514323052 1.516799695 1.522376989
  'OPT2' 1.730223176 &
         1.738379674 1.758595116
  'ODD' SEL 1.0 0.01
END
SO 0 1e+10
S  60 6  'OPT1'
  STO
S  -50 2  %s
S  -200 90
SI 0 0
GO
"""

    def test_reads_a_file_optiland_wrote(self):
        """The layout and numbers of an Optiland 0.7.0 file (its second glass
        continued on a new line); its focal length is Optiland's own."""
        r = read_codev(self.SEQ % "'OPT2'")
        assert r.warnings == []
        g1, g2 = (s.material for s in r.lens.surfaces[:2])
        assert [material_label(g1), material_label(g2)] == ["OPT1", "OPT2"]
        assert refractive_index(g2, F_LINE) == 1.758595116
        fo = first_order(to_system(r.lens))
        assert fo.efl * 1e3 == pytest.approx(126.89668280083542, abs=1e-5)

    def test_unreadable_glass_matters_only_if_used(self):
        assert read_codev(self.SEQ % "OPT2").lens.surfaces[1].material
        with pytest.raises(ValueError, match="'ODD' is not given as indices"):
            read_codev(self.SEQ % "ODD")

    def test_private_glass_wins_over_a_catalog_glass(self):
        text = self.SEQ.replace("OPT1", "NBK7") % "OPT2"
        glass = read_codev(text).lens.surfaces[0].material
        assert refractive_index(glass) == 1.516799695

    def test_table_glass_survives_exactly(self):
        text, warnings = write_codev(singlet(MELT))
        assert "'MELT7' 1.61503 1.618 1.6248" in text and warnings == []
        back = read_codev(text)
        assert back.lens.surfaces[0].material == MELT and back.warnings == []
        assert write_codev(back.lens)[0] == text

    def test_formula_glass_is_written_at_the_lens_wavelengths(self):
        """ray-optics 0.9.12 reads these indices and focal length from the
        written file."""
        long = user_glass_name("LONGNAME-52", 1, SCHOTT_FORM, (0.36, 2.3))
        lens = LensData(
            entrance_pupil_diameter=0.02,
            wavelengths=FdC,
            analysis_settings={"wavelength": D_LINE},
            surfaces=[
                LensSurface(radius=0.06, thickness=0.006, material=long, is_stop=True),
                LensSurface(radius=-0.05, thickness=0.002, material=MELT),
                LensSurface(radius=-0.2, thickness=0.09),
            ],
        )
        text, warnings = write_codev(lens)
        assert "'LONGNAME' 1.51432305173578 1.51679969531792 1.52237698896243" in text
        assert any("lens's wavelengths" in w for w in warnings)
        assert any("LONGNAME-52 is called LONGNAME" in w for w in warnings)
        back = read_codev(text).lens
        for x in (lens, back):
            assert first_order(to_system(x)).efl * 1e3 == pytest.approx(
                103.9763638865998, abs=1e-9
            )

    def test_names_in_the_file_stay_apart(self):
        a = table_glass_name("GLASS-NUMBER-1", FdC, [1.5, 1.51, 1.52])
        b = table_glass_name("GLASS-NUMBER-2", FdC, [1.6, 1.61, 1.62])
        c = table_glass_name("517642", FdC, [1.7, 1.71, 1.72])
        lens = singlet(a)
        lens.surfaces[1].material = b
        lens.surfaces.append(LensSurface(thickness=0.01, material=c))
        lens.surfaces.append(LensSurface(thickness=0.01))
        back = read_codev(write_codev(lens)[0]).lens
        got = [refractive_index(s.material) for s in back.surfaces if s.material]
        assert got == [1.51, 1.61, 1.71]


class TestAgfCatalog:
    def test_reads_glasses(self):
        cat = read_agf(AGF)
        assert list(cat.glasses) == ["MYCROWN", "WRAPPED", "IRGLASS", "N-BK7"]
        crown = get_material(cat.glasses["MYCROWN"])
        assert crown.nd == pytest.approx(1.5168, abs=1e-6)
        assert crown.vd == pytest.approx(64.17, abs=5e-3)
        assert crown.cte == 7.1 and crown.density == 2.51
        assert crown.dispersion.range_um == (0.334, 2.3254)
        assert get_material(cat.glasses["IRGLASS"]).nd is None

    def test_wrapped_lines_are_joined(self):
        """Four of nine coefficients would still give a plausible index."""
        glass = read_agf(AGF).glasses["WRAPPED"]
        assert refractive_index(glass, 1.2e-6) == pytest.approx(
            OPTILAND[13][1][2], abs=1e-14
        )
        assert get_material(glass).dispersion.range_um == (0.4, 1.5)

    def test_says_what_was_left_out(self):
        text = " / ".join(read_agf(AGF).warnings)
        assert "SHORT left out: AGF formula 1 needs 6 coefficients, not 3" in text
        assert "STRANGE left out: unknown AGF dispersion formula 14" in text

    def test_reports_an_index_that_disagrees(self):
        bad = AGF.replace("1.516800 64.17", "1.530000 64.17")
        assert any(
            "MYCROWN (nd 1.516800, stated 1.530000)" in w
            for w in read_agf(bad).warnings
        )

    def test_rejects_other_files(self):
        with pytest.raises(ValueError, match="not an AGF glass catalog"):
            read_agf("LEN NEW\nGO\n")

    def test_dn_dt_is_taken_about_the_catalog_temperature(self):
        """The Schott formula by hand, about the 25 C of the TD line."""
        glass = read_agf(AGF).glasses["MYCROWN"]
        n = refractive_index(glass)
        lam2 = (D_LINE * 1e6) ** 2

        def dn(T):
            dT = T - 25.0
            poly = 1.86e-6 * dT + 1.31e-8 * dT**2 - 1.37e-11 * dT**3
            pole = (4.34e-7 * dT + 6.27e-10 * dT**2) / (lam2 - 0.17**2)
            return (n * n - 1) / (2 * n) * (poly + pole)

        assert index_change(glass, D_LINE, 60.0) == pytest.approx(
            dn(60.0) - dn(20.0), rel=1e-12
        )
        assert glass_index(glass, D_LINE, 60.0, 101325.0) != n
        with pytest.raises(ValueError, match="constants for 'MELT7'"):
            glass_index(MELT, D_LINE, 60.0, 101325.0)


class TestLibrary:
    def test_a_typed_name_becomes_self_contained(self, library):
        name, warnings = glass_library.import_catalog("my cat.AGF", AGF.encode())
        assert name == "MY_CAT" and len(warnings) == 2
        lens = singlet("mycrown")
        assert material_label(lens.surfaces[0].material) == "MYCROWN"
        assert canonical_material("MyCrown") == lens.surfaces[0].material

        saved = project.dumps(lens)
        n = refractive_index(lens.surfaces[0].material)
        assert glass_library.remove_catalog("MY_CAT")
        assert glass_library.catalogs() == {}
        again = project.loads(saved)
        assert refractive_index(again.surfaces[0].material) == n
        assert singlet("MYCROWN").surfaces[0].material == "MYCROWN"  # unknown now

    def test_built_in_glass_wins(self, library):
        glass_library.import_catalog("MINE.agf", AGF.encode("utf-16"))
        assert singlet("N-BK7").surfaces[0].material == "N-BK7"
        mine = singlet("N-BK7_MINE").surfaces[0].material
        assert refractive_index(mine) == pytest.approx(1.6, abs=1e-12)
        # shown so, or it could not be told from the built-in one
        assert material_label(mine) == "N-BK7_MINE"
        assert singlet("N-BK7_MINE").surfaces[0].material == mine
        assert material_label(table_glass_name("N-SF6", FdC, [1, 2, 3])) == (
            "N-SF6_USER"
        )

    def test_the_same_name_in_two_catalogs(self, library):
        other = AGF.replace("2.271892900E+000", "2.300000000E+000")
        glass_library.import_catalog("A.agf", AGF.encode())
        glass_library.import_catalog("B.agf", AGF.encode())
        assert glass_library.find("MYCROWN")  # the same data: no question
        glass_library.import_catalog("B.agf", other.encode())
        with pytest.raises(ValueError, match="in the catalogs A, B: write MYCROWN_A"):
            singlet("MYCROWN")
        assert singlet("MYCROWN_B").surfaces[0].material != glass_library.find(
            "MYCROWN_A"
        )

    def test_a_bad_file_changes_nothing(self, library):
        glass_library.import_catalog("A.agf", AGF.encode())
        with pytest.raises(ValueError):
            glass_library.import_catalog("A.agf", b"not a catalog")
        assert "MYCROWN" in glass_library.catalogs()["A"]

    @pytest.mark.parametrize("name", ["../../evil.agf", "C:\\x\\evil.agf"])
    def test_a_catalog_stays_in_its_folder(self, library, name):
        assert glass_library.import_catalog(name, AGF.encode())[0] == "EVIL"
        assert [p.name for p in library.rglob("*.agf")] == ["EVIL.agf"]
        assert not glass_library.remove_catalog("../glasses/EVIL")

    def test_lens_files_look_in_it(self, library):
        glass_library.import_catalog("A.agf", AGF.encode())
        lens = singlet("MYCROWN")
        text, warnings = write_zemax(lens)
        assert "GLAS MYCROWN 0 0 1.516799" in text
        assert any("needs the catalog it is in" in w for w in warnings)
        assert read_zemax(text).lens.surfaces[0].material == lens.surfaces[0].material
        glass_library.remove_catalog("A")
        with pytest.raises(ValueError, match="'MYCROWN' is not in the material"):
            read_zemax(text)

    def test_api(self, library):
        from api.main import app

        client = TestClient(app)
        assert client.get("/api/glass-catalogs").json() == {"catalogs": []}
        files = {"file": ("mine.agf", AGF.encode())}
        r = client.post("/api/glass-catalogs", files=files).json()
        assert r["name"] == "MINE" and len(r["warnings"]) == 2
        rows = {g["name"]: g for g in r["glasses"]}
        assert rows["N-BK7"]["built_in"] and not rows["MYCROWN"]["built_in"]
        assert rows["IRGLASS"]["nd"] is None
        assert rows["MYCROWN"]["nd"] == pytest.approx(1.5168, abs=1e-6)
        assert len(client.get("/api/glass-catalogs").json()["catalogs"]) == 1
        bad = {"file": ("x.agf", b"nothing")}
        assert client.post("/api/glass-catalogs", files=bad).status_code == 400
        assert client.delete("/api/glass-catalogs/MINE").status_code == 200
        assert client.delete("/api/glass-catalogs/MINE").status_code == 404


def test_glass_substitution_starts_from_a_user_glass():
    lens = singlet(MELT)
    lens.surfaces[1].variables = ["thickness"]
    out = substitute_glasses(lens, candidates=2, passes=1, max_evaluations=20)
    assert out["lens"].surfaces[0].material in set(MATERIALS) | {MELT}
