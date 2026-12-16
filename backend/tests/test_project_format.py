"""
Tests for the versioned project format (optics/io/project.py,
PROJECT_FORMAT.md).

tests/project_files holds one frozen document per format version, written
when that version was current. Each must still open, so a project saved by
any Kestrova keeps opening in later ones.
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from optics.io import project as P
from optics.lens_data import LensData
from optics.reference_lenses import get_reference

FILES = Path(__file__).parent / "project_files"


def geiser() -> LensData:
    return get_reference("geiser-triplet").build()


def test_round_trip():
    lens = geiser()
    text = P.dumps(lens)
    doc = json.loads(text)
    assert doc["format"] == "kestrova-project"
    assert doc["format_version"] == P.FORMAT_VERSION
    assert P.loads(text) == lens


@pytest.mark.parametrize("version", range(P.FORMAT_VERSION + 1))
def test_every_version_still_opens(version):
    """The frozen document of each version reads as the same lens."""
    path = FILES / f"v{version}.json"
    assert path.exists(), (
        f"No frozen example for project format {version}: add {path.name} "
        "(see optics/io/project.py)"
    )
    assert P.loads(path.read_text()) == geiser()


def test_upgrades_cover_every_step():
    assert sorted(P._UPGRADES) == list(range(P.FORMAT_VERSION))


def test_committed_schema_matches_the_lens_model():
    """A change to the lens model must bump the format version (see
    optics/io/project.py), so older Kestrova never reads a newer project
    with parts silently dropped."""
    path = P.schema_path()
    assert path.exists(), f"Missing {path.name}: run python -m optics.io.project"
    committed = json.loads(path.read_text())
    assert committed == P.schema(), (
        "The lens model's schema changed. Bump FORMAT_VERSION, add an upgrade "
        "to _UPGRADES, run python -m optics.io.project to commit the new "
        "schema, and add tests/project_files/v<N>.json"
    )


def test_newer_version_is_refused():
    doc = P.to_document(geiser())
    doc["format_version"] = P.FORMAT_VERSION + 1
    with pytest.raises(ValueError, match="newer Kestrova"):
        P.loads(json.dumps(doc))


@pytest.mark.parametrize(
    "doc, message",
    [
        ({"format": "something-else", "format_version": 1}, "Not a Kestrova project"),
        ({"format": "kestrova-project"}, "invalid format_version"),
        ({"format": "kestrova-project", "format_version": "1"}, "invalid format_version"),
        ([1, 2], "JSON object"),
    ],
)
def test_bad_documents(doc, message):
    with pytest.raises(ValueError, match=message):
        P.loads(json.dumps(doc))


def test_saved_projects_are_versioned(tmp_path, monkeypatch):
    """The API stores the versioned document, returns the lens as before,
    and opens projects stored before versioning."""
    import persistence
    from api import main
    from optics.systems import create_default_system

    db = tmp_path / "projects.db"
    for name in ("save_system", "get_system", "list_systems", "delete_system"):
        original = getattr(persistence, name)
        monkeypatch.setattr(
            main,
            f"db_{name}",
            lambda *a, _f=original, **k: _f(*a, db_path=db, **k),
        )
    client = TestClient(main.app)
    lens = geiser()
    system = create_default_system()

    saved = client.post(
        "/api/systems",
        json={
            "name": "p",
            "system": system.model_dump(mode="json"),
            "lens": lens.model_dump(mode="json"),
        },
    )
    assert saved.status_code == 200
    stored = json.loads(persistence.get_system(saved.json()["id"], db)["lens_json"])
    assert stored["format_version"] == P.FORMAT_VERSION

    loaded = client.get(f"/api/systems/{saved.json()['id']}").json()
    assert LensData.model_validate_json(loaded["lens_json"]) == lens

    # a project stored before versioning: bare lens JSON
    old_id = persistence.save_system(
        "old", system.model_dump_json(), db, lens_json=lens.model_dump_json()
    )
    old = client.get(f"/api/systems/{old_id}").json()
    assert LensData.model_validate_json(old["lens_json"]) == lens
