# Scripting

Kestrova has a Python scripting API for automating studies: sweeps,
batch optimisation, custom merit checks and reports. It plays the role
of a macro language. The API is the `kestrova` package in `backend/`.

You can use it in two places:

- **The Script tab** (in the analysis tabs). `lens` is the lens open in
  the Lens Data Editor. When a script changes `lens`, **Send lens to the
  editor** puts the result back in the editor.
- **Any Python session started in `backend/`**, using the same calls:

```python
import kestrova as ks

lens = ks.open_lens("my_design.seq")      # or ks.sample("geiser-triplet")
print(lens.efl * 1e3, "mm, F/", lens.f_number)
```

## Conventions

- Values are SI: metres and radians. Temperatures are in °C, and RMS
  wavefront is in waves.
- Surfaces are numbered from 0, in the order of the Lens Data Editor.
- Methods that change the lens (`set`, `vary`, `optimize`, ...) return
  the lens, so you can chain them. Analysis methods return numbers or
  plain dicts.
- `lens.copy()` gives an independent copy to experiment on.

## Calls

| Call | What it does |
| --- | --- |
| `ks.sample(id)`, `ks.samples()` | Open a bundled reference lens, or list them (Geiser triplet, double Gauss, Petzval, phone lens, Hubble). |
| `ks.open_lens(path)` | Read a Code V `.seq`, Zemax `.zmx` or Kestrova `.json` file. `lens.warnings` lists anything the file held that Kestrova does not. |
| `lens.save(path)` | Write `.seq`, `.zmx` or `.json`. Returns warnings for anything the format cannot hold. |
| `lens[i]`, `lens.surfaces` | Surface rows. They are editable: `lens[2].material = "N-SF5"`. |
| `lens.get(i, name)`, `lens.set(i, name, value)` | Read or change a parameter: radius, curvature, thickness, conic, A4…, decenter_x, tilt_x, … |
| `lens.set_material(i, glass)` | Set the medium after surface `i` (`None` for air). |
| `lens.set_axis(i, axis)` | Where the axis goes after a tilted mirror: `"bend"` follows the reflection, `"return"` goes on as before. A tilt or decenter (`lens.set(i, "tilt_x", 0.1)`, in radians or metres) moves surface `i` alone. |
| `lens.vary(i, name, on=True)`, `lens.variables()` | Make a parameter an optimisation variable, or read the current variables. |
| `lens.first_order()` | EFL, BFL, F-number, working F-number, image position and height, magnification, pupils, NA. |
| `lens.efl`, `lens.bfl`, `lens.f_number` | Shortcuts. |
| `lens.value(kind, field=None, surface=None, **where)` | Any merit or constraint property: efl, bfl, working_f_number, magnification, total_track, center/edge_thickness, distortion, chief_ray_angle, image_height, spot_rms, wavefront_rms, lateral/axial_color, seidel_S1–S5. One ray: ray_x/y/z, ray_dir_x/y/z, ray_incidence, ray_refraction, with `surface` (default the image), `wavelength` (index), `pupil_x`, `pupil_y`. mtf_tangential/sagittal/average with `frequency=` (cycles/mm). zernike with `term=` (Noll). Example: `lens.value("mtf_average", field=0, frequency=50)`. |
| `lens.spot_rms(field)`, `lens.wavefront_rms(field)` | RMS spot radius (m) and RMS wavefront (waves) at a field. With no field: the edge field. |
| `lens.fields()` | Per field: chief ray, distortion, polychromatic spot, vignetting. |
| `lens.mtf(field, frequencies)` | Polychromatic diffraction MTF, tangential and sagittal, in cycles/mm. |
| `lens.huygens_mtf(field, frequencies=None, image_radius_mm=None)` | The MTF from the Huygens sum on the image surface, for tilted or curved image surfaces and fast lenses, with an estimate of its error, warnings, and its difference from `lens.mtf`. |
| `lens.huygens_psf(field, image_size=65, half_width_mm=None, image_radius_mm=None)` | The PSF from the same sum, with encircled energy and Strehl ratios. |
| `lens.line_spread(field, points=None, half_width_mm=None)` | Line and edge spread, tangential and sagittal (mm and 1/mm), with the diffraction limit. |
| `lens.distortion_grid(points=11, reference="paraxial")` | Image of a square grid against the ideal one, with the largest distortion. |
| `lens.footprint(surface, fields=None, wavelengths=None)` | Where the beams meet a surface (m), and where rays are lost. |
| `lens.seidel()` | Third-order aberrations and Seidel sums. |
| `lens.merit()` | The merit function report. |
| `lens.python_target(name, code)` | Add or replace a merit target written in Python, for operands and constraints of kind `"python"`. |
| `ks.approve_python_target(code)` | Let exactly this code run on this computer, with all your rights. Read it first. |
| `lens.optimize(max_iterations=100)` | Damped least squares over the variables and constraints. Updates the lens. |
| `lens.global_search(starts=16)` | Multi-start global search. Returns the distinct solutions as Lens objects. |
| `lens.tolerance(tolerances=None, trials=20000, metric=None)` | Sensitivity and Monte Carlo analysis (uses `lens.default_tolerances()` when none are given). `metric` is what is measured, e.g. `{"kind": "mtf_average", "frequency": 50, "over_fields": "worst", "minimum": 0.3}`; default the RMS wavefront. `configurations="all"` gives all positions of a zoom lens the same errors, with one focus or, with `compensators=[{"per_position": True}]`, a focus at each. `compensators=[{"kind": "back_focus"}, {"kind": "decenter", "surface": 2, "last_surface": 3, "limit": 5e-5}]` also centres an element in every build (`tilt` and `image_tilt` likewise). |
| `lens.monte_carlo(tolerances=None, trials=100, metric=None)` | The metric of random builds, each traced and refocused exactly, and the yield. Takes the same options. |
| `lens.environment(temperatures, pressure, mount_cte)` | Focus, EFL and wavefront at each temperature. |
| `lens.ghosts(field)`, `lens.polarization(field)`, `lens.beam(waist)` | Ghosts, polarization transmittance, Gaussian beam. |
| `lens.configuration(k)` | Configuration `k` of a zoom lens. |
| `lens.report(path=None, ...)` | The HTML design report (see below). |
| `lens.drawings()` | ISO 10110 element drawings. |
| `lens.data` | The lens data itself (`optics.LensData`), which the functions of the `optics` package take (see below). |

The Script tab's **API reference** button lists every call with its
signature, generated from the code.

## The optics package

`optics` exports the engine's calculations as functions: thin-lens
formulas, first-order properties, Seidel and chromatic aberrations, ray
fans, wavefronts, diffraction, illumination, image simulation, radiometry
and refractive indices. Those that analyse a lens take lens data first,
which is `lens.data`:

```python
import optics

print(optics.seidel_analysis(lens.data)["seidel_sums"])
fan = optics.ray_fan(lens.data, num_rays=41, field_fraction=0.7)
```

You can also build lens data yourself, one row per surface:

```python
singlet = optics.LensData(
    surfaces=[
        optics.LensSurface(radius=0.05, thickness=0.004, material="N-BK7",
                           semi_diameter=0.01, is_stop=True),
        optics.LensSurface(radius=-0.08, thickness=0.06, semi_diameter=0.01),
    ],
    wavelengths=[587.6e-9],
)
print(optics.effective_focal_length(singlet))
lens = ks.Lens(singlet)
```

`dir(optics)` lists the names and `help(optics.ray_fan)` describes one. The
names in `optics.__all__` and the `kestrova` package are the public API. Use
the modules inside `optics` with care: what they do with the engine's
component model (`OpticalSystem`) is internal and can change in any release.

## Examples

Sweep an air gap:

```python
for t in np.linspace(0.95, 1.05, 5) * lens.get(1, "thickness"):
    trial = lens.copy().set(1, "thickness", t)
    print(f"{t * 1e3:.3f} mm  spot {trial.spot_rms(0) * 1e6:.2f} um")
```

Optimize every radius, then write the result:

```python
for i, s in enumerate(lens.surfaces):
    if s.radius:
        lens.vary(i, "radius")
lens.optimize()
lens.save("optimized.seq")
```

Compare the samples:

```python
for s in ks.samples():
    L = ks.sample(s["id"])
    print(f"{s['id']:28s} EFL {L.efl * 1e3:9.3f} mm  F/{L.f_number:.2f}")
```

Optimize with a merit target of your own
([OPTICS.md](./OPTICS.md#targets-written-in-python) lists what it can read):

```python
code = """
def target(lens):
    spots = [lens.spot_rms(k) for k in range(lens.num_fields)]
    return max(spots) / min(spots)
"""
ks.approve_python_target(code)
lens.python_target("even spots", code)
data = lens.to_dict()
data["merit"]["operands"].append(
    {"kind": "python", "function": "even spots", "target": 1, "weight": 1e-6}
)
lens = ks.from_dict(data)
lens.optimize()
```

Approve code you wrote or have read, not whatever a file brings: there is no
sandbox, and a script that approves `lens.data.python_targets` unread gives up
the protection.

## The console

- Every run starts fresh in its own process. It has `ks` (the kestrova
  module), `np` (NumPy) and `lens`. Nothing carries over between runs
  except the lens you send to the editor.
- Starting the process takes about 2–3 seconds.
- A run stops after 2 minutes. An endless loop or a crash cannot take
  the engine down.
- Scripts run with your permissions on your computer, like any Python
  program. They can read and write files, which is how `save` and
  `report` work.
- The engine accepts scripts only from its own pages on this computer.
  It checks the loopback client, the Host header and the Origin, so a
  web site open in your browser cannot send it code.
- To turn scripting off, set the environment variable
  `KESTROVA_DISABLE_SCRIPTING=1`. It turns off Python targets too.

## Reports and drawings

`lens.report("design.html")`, or the **Report** tab, builds a
self-contained HTML design report. It has these sections:

- system data;
- first-order properties;
- the prescription;
- field performance;
- polychromatic MTF;
- line spreads, the distortion grid and the beam footprints on the first
  surface, the stop and the last surface;
- Seidel sums;
- the tolerance budget, from the default tolerance set with back-focus
  compensation;
- ISO 10110 element drawings.

The Report tab previews the report. **Save PDF** writes a PDF: the
desktop app saves it directly, and in a browser it opens the print
dialog. **Save HTML** downloads the HTML.

The **Drawings** tab and `lens.drawings()` give one ISO 10110 drawing
per glass. A cemented doublet gives two. Each drawing has a to-scale
section with the centre and edge thickness, the clear aperture and the
outer diameter, plus the data table:

- radii with CX/CC and ⌀e;
- 3/ surface form, in fringes of power and irregularity from the tolerance set;
- 4/ centring, in arc minutes from the surface and element tilts;
- 5/ surface imperfections;
- the coating;
- nd and νd with their tolerances;
- 0/, 1/, 2/ material imperfections;
- the centre thickness tolerance.

The design does not set 5/, 0/, 1/ or 2/, nor the irregularity unless there
is a tolerance for it (DFA, DFS). They print as "—" unless you fill them in (the `notes` argument, or the fields in
the Drawings tab). Past its clear aperture, an element is drawn with a
flat land out to the outer diameter. The outer diameter is the clear
diameter plus the edge margin, 1 mm by default.
