# Kestrova project format

A Kestrova project is a lens with its variables, solves, pickups,
constraints and merit function, stored as a versioned JSON document. A
project saved by any Kestrova opens in every later one.

## The document

```json
{
  "format": "kestrova-project",
  "format_version": 2,
  "saved_by": "Kestrova 0.5.0",
  "lens": { "name": "...", "surfaces": [ ... ], ... }
}
```

| Field            | Meaning                                                                                          |
| ---------------- | ------------------------------------------------------------------------------------------------ |
| `format`         | Always `kestrova-project`.                                                                       |
| `format_version` | An integer, raised whenever the lens model changes in any way.                                   |
| `saved_by`       | The Kestrova version that wrote the document. Informational only.                                |
| `lens`           | The lens, as described by the JSON Schema of that format version (below). Lengths are in metres. |

The schema of each version is committed in
`backend/optics/io/schemas/kestrova-project-v<N>.schema.json`.

## Versions

| Version | Introduced        | Change                                                                     |
| ------- | ----------------- | -------------------------------------------------------------------------- |
| 0       | before versioning | The bare `lens` object with no envelope. Read and upgraded; never written. |
| 1       | 0.6.0             | The envelope above, with the lens model of 0.5.0.                          |
| 2       | 0.7.1             | The aperture can be given as an F-number or NA.                            |

## Rules

- **Older documents open.** Reading upgrades a document one version at a
  time to the current one. Each version has a frozen example in
  `backend/tests/project_files/v<N>.json` that the tests open.
- **Newer documents are refused.** A Kestrova that meets a
  `format_version` higher than its own says so and asks for an update.
  It never reads the parts it knows and drops the rest.
- **Any change to the lens model bumps the version.** That includes a
  new optional field: an older Kestrova would otherwise drop it without
  a word. `tests/test_project_format.py` compares the lens model's schema
  with the committed one and fails until the change is complete:
  1. raise `FORMAT_VERSION` in `backend/optics/io/project.py`;
  2. add the upgrade from the previous version to `_UPGRADES` (the
     identity when old documents still validate, for example after an
     added field with a default);
  3. run `python -m optics.io.project` in `backend/` to commit the new
     schema;
  4. add the frozen example `tests/project_files/v<N>.json`;
  5. add a row to the table above.

## Where projects are kept

Projects are saved by name in a local SQLite database (see
`backend/persistence.py` for its location). Each row holds the project
document as text. Rows written before versioning hold format 0 and are
upgraded when opened; nothing in the database is rewritten on reading.
