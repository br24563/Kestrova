# Kestrova project format

A Kestrova project is a lens with its variables, solves, pickups,
constraints and merit function, stored as a versioned JSON document. A
project saved by any Kestrova opens in every later one.

## The document

```json
{
  "format": "kestrova-project",
  "format_version": 3,
  "saved_by": "Kestrova 0.8.0",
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

| Version | Introduced        | Change                                                                      |
| ------- | ----------------- | --------------------------------------------------------------------------- |
| 0       | before versioning | The bare `lens` object with no envelope. Read and upgraded; never written.  |
| 1       | 0.6.0             | The envelope above, with the lens model of 0.5.0.                           |
| 2       | 0.7.1             | The aperture can be given as an F-number or NA; user glasses (`GLASS:...`). |
| 3       | unreleased        | Merit targets for rays at any surface, MTF and Zernike terms, and in Python. Surfaces tilted and decentered by themselves. Fields of 90 degrees and more (`polar_angle`). |

**Format 2 is frozen from Kestrova 0.7.1. Format 3 is not released yet:
until it is, further changes to the lens model share it.**

What format 2 added:

- **Aperture.** `image_f_number`, `working_f_number`, `image_na` and
  `object_na`, beside `entrance_pupil_diameter`. At most one of the five is
  set; with none, the stop's `semi_diameter` is the aperture. The same names
  can be the `parameter` of a zoom row.
- **User glasses.** A `material` can hold a glass's own data:
  `GLASS:<name>:AGF<formula>:<coefficients>:<range>[:<properties>]` or
  `GLASS:<name>:TABLE:<um>=<n>,...:`. The schema sees only a string, so this
  text is part of the format too. [OPTICS.md](OPTICS.md#user-glasses)
  describes it.

What format 3 added to a surface
([OPTICS.md](OPTICS.md#tilted-and-decentered-surfaces) gives the definitions):

- **Tilts and decenters of its own.** `decenter_x`, `decenter_y`,
  `decenter_z`, `tilt_x`, `tilt_y`, `tilt_z` (metres, radians) and
  `break_order` move the surface they stand on. In format 2 they counted on a
  coordinate break only, so the upgrade drops them from every other surface,
  and the lens stays what it was.
- **`axis_after`.** `return` (the default) or, on a mirror, `bend`.

What format 3 added to the fields
([OPTICS.md](OPTICS.md#field-angles-also-of-90-degrees-and-more) gives the
definitions):

- **`field_type` can be `polar_angle`.** A point is √(x² + y²) off the axis,
  towards (x, y), below 180 degrees.
- **Angles of 90 degrees and more.** `field_angle`, and an `angle` point with
  only x or only y, go to below 180 degrees. Kestrova 0.7.1 opened such
  values but could not trace them.

What format 3 added to both the operands of the merit function and the
constraints ([OPTICS.md](OPTICS.md#targets-for-rays-mtf-and-zernike-terms)
gives their definitions):

- **Kinds.** `ray_x`, `ray_y`, `ray_z`, `ray_dir_x`, `ray_dir_y`,
  `ray_dir_z`, `ray_incidence`, `ray_refraction`, `mtf_tangential`,
  `mtf_sagittal`, `mtf_average` and `zernike`.
- **Settings.** `wavelength` (an index into the lens's wavelengths),
  `pupil_x`, `pupil_y`, `frequency` (cycles/mm) and `term` (Noll's index).
  A setting is null where it is not given or does not apply. A ray target
  with a null `surface` is on the image surface.
- **Targets written in Python.** The lens's `python_targets` is a list of
  `{name, code}`: names are unique and at most 60 characters, the code at
  most 20,000. A target of kind `python` names one of them in `function`
  (null for every other kind).

**Code in a project is never permission to run it.** The format has no field
for approval: whether the user has approved this exact code on this computer
is kept outside the project ([OPTICS.md](OPTICS.md#targets-written-in-python)). Another program that
reads the format must ask its user before running the code.

## Rules

- **Older documents open.** Reading upgrades a document one version at a
  time to the current one. Each version has frozen examples in
  `backend/tests/project_files/` that the tests open: `v<N>.json`, and
  `v<N>-<what>.json` for what the version added.
- **A released version never changes.** Its schema and examples stay as they
  were when a release first wrote that version; the tests hold a hash of
  each. Until that release, further changes may share the new version.
- **Newer documents are refused.** A Kestrova that meets a
  `format_version` higher than its own says so and asks for an update.
  It never reads the parts it knows and drops the rest.
- **Any change to the lens model bumps the version.** That includes a
  new optional field, which an older Kestrova would otherwise drop without
  a word, and a new way to write a material. `tests/test_project_format.py` compares the lens model's schema
  with the committed one and fails until the change is complete:
  1. raise `FORMAT_VERSION` in `backend/optics/io/project.py`;
  2. add the upgrade from the previous version to `_UPGRADES` (the
     identity when old documents still validate, for example after an
     added field with a default);
  3. run `python -m optics.io.project` in `backend/` to commit the new
     schema;
  4. add the frozen example `tests/project_files/v<N>.json`, and
     `v<N>-<what>.json` examples that set every new field;
  5. add a row to the table above.

## Where projects are kept

Projects are saved by name in a local SQLite database (see
`backend/persistence.py` for its location). Each row holds the project
document as text. Rows written before versioning hold format 0 and are
upgraded when opened; nothing in the database is rewritten on reading.
