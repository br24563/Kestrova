"""
Tests for the SQLite persistence module.

These tests verify that optical systems can be saved, listed, loaded,
and deleted correctly. Each test uses a temporary database file so
the real database is never touched.
"""

import json
import pytest
from pathlib import Path

from persistence import (
    save_system, list_systems, get_system, delete_system,
)
from optics.systems import create_default_system


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """Provide a temporary database path for each test."""
    return tmp_path / "test_systems.db"


def test_save_and_get_system(db_path: Path):
    """A saved system should be retrievable by id."""
    system = create_default_system()
    system_json = system.model_dump_json()

    system_id = save_system("test_project", system_json, db_path)
    saved = get_system(system_id, db_path)

    assert saved is not None
    assert saved["name"] == "test_project"
    # The JSON should round-trip back to an equivalent system
    loaded = json.loads(saved["system_json"])
    assert loaded["object"]["height"] == system.object.height
    assert len(loaded["components"]) == len(system.components)


def test_save_updates_existing_name(db_path: Path):
    """Saving with an existing name should update, not duplicate."""
    system = create_default_system()
    system_json = system.model_dump_json()

    id1 = save_system("project", system_json, db_path)
    id2 = save_system("project", system_json, db_path)

    # Same name should reuse the same id
    assert id1 == id2
    systems = list_systems(db_path)
    assert len(systems) == 1


def test_list_systems(db_path: Path):
    """list_systems should return metadata for all saved systems."""
    system = create_default_system()
    system_json = system.model_dump_json()

    save_system("alpha", system_json, db_path)
    save_system("beta", system_json, db_path)

    systems = list_systems(db_path)
    assert len(systems) == 2
    names = {s["name"] for s in systems}
    assert names == {"alpha", "beta"}
    # Metadata should not include the full system_json
    assert "system_json" not in systems[0]


def test_get_nonexistent_system(db_path: Path):
    """get_system should return None for a missing id."""
    assert get_system(999, db_path) is None


def test_delete_system(db_path: Path):
    """delete_system should remove a saved system."""
    system = create_default_system()
    system_json = system.model_dump_json()

    system_id = save_system("to_delete", system_json, db_path)
    assert get_system(system_id, db_path) is not None

    deleted = delete_system(system_id, db_path)
    assert deleted is True
    assert get_system(system_id, db_path) is None


def test_delete_nonexistent_system(db_path: Path):
    """delete_system should return False for a missing id."""
    assert delete_system(999, db_path) is False

# -- the lens saved with a project --------------------------------------------


def _triplet_with_design_state():
    from optics.lens_data import Constraint, Solve
    from optics.reference_lenses import get_reference

    lens = get_reference("geiser-triplet").build()
    lens.surfaces[0].variables = ["radius"]
    lens.surfaces[5].solves = {"thickness": Solve(kind="marginal_height", target=0.0)}
    lens.constraints = [Constraint(kind="efl", target=0.05)]
    return lens


def test_lens_round_trips_with_its_design_state(db_path: Path):
    from optics.lens_data import LensData

    lens = _triplet_with_design_state()
    system_id = save_system(
        "triplet", create_default_system().model_dump_json(), db_path,
        lens_json=lens.model_dump_json(),
    )
    back = LensData.model_validate_json(get_system(system_id, db_path)["lens_json"])
    assert back == lens
    assert back.surfaces[0].variables == ["radius"]
    assert back.surfaces[5].solves["thickness"].kind == "marginal_height"
    assert back.constraints[0].target == 0.05


def test_saving_without_a_lens_clears_the_old_one(db_path: Path):
    system_json = create_default_system().model_dump_json()
    save_system("p", system_json, db_path, lens_json=_triplet_with_design_state().model_dump_json())
    system_id = save_system("p", system_json, db_path)
    assert get_system(system_id, db_path)["lens_json"] is None


def test_an_old_database_gains_the_lens_column(db_path: Path):
    import sqlite3

    # the schema before the lens was stored
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE systems (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, "
        "system_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO systems (name, system_json, created_at, updated_at) VALUES (?, ?, ?, ?)",
        ("old", create_default_system().model_dump_json(), "2025-01-01", "2025-01-01"),
    )
    conn.commit()
    conn.close()

    old = get_system(1, db_path)
    assert old["name"] == "old" and old["lens_json"] is None
    lens_json = _triplet_with_design_state().model_dump_json()
    new_id = save_system("new", old["system_json"], db_path, lens_json=lens_json)
    assert get_system(new_id, db_path)["lens_json"] == lens_json
    assert len(list_systems(db_path)) == 2


def test_projects_endpoint_saves_and_returns_the_lens(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import api.main as main
    import persistence
    from optics.lens_data import LensData

    db = tmp_path / "api.db"
    for name in ("save_system", "get_system", "list_systems", "delete_system"):
        fn = getattr(persistence, name)
        monkeypatch.setattr(
            main, f"db_{name}",
            lambda *a, _fn=fn, **k: _fn(*a, **{**k, "db_path": db}),
        )
    client = TestClient(main.app)
    lens = _triplet_with_design_state()
    system = create_default_system().model_dump(mode="json")

    r = client.post("/api/systems", json={
        "name": "triplet", "system": system, "lens": lens.model_dump(mode="json"),
    })
    assert r.status_code == 200, r.text
    saved = client.get(f"/api/systems/{r.json()['id']}").json()
    assert LensData.model_validate_json(saved["lens_json"]) == lens

    r = client.post("/api/systems", json={"name": "bare", "system": system})
    assert client.get(f"/api/systems/{r.json()['id']}").json()["lens_json"] is None
