# User Guide

Kestrova is a free, local-first optical design program. This guide walks
through the app. [QUICKSTART.md](./QUICKSTART.md) covers installing it,
[SCRIPTING.md](./SCRIPTING.md) automating it, and [OPTICS.md](./OPTICS.md)
the conventions and methods behind every number.

## The window

| Area | What it holds |
|------|---------------|
| Header | Presets, display units, Save/Load, Undo/Redo, dark mode |
| Left panel | The AI assistant and saved projects |
| Lens Data Editor | The surface-by-surface prescription (it can be collapsed) |
| Analysis tabs | Every analysis of the current lens (listed below) |
| Right panel | First-order data, the spot diagram, diffraction and Seidel |

### Describing a system

The **Lens Data Editor** holds the lens: one row per surface, as in
Code V or Zemax. A **Preset** from the header loads a first-order
layout into it.

**Resolve** applies the lens data: it computes the solves and pickups,
fills automatic apertures and drives the analysis tabs and the right
panel. A lens that has been edited but not resolved is marked as
changed.

**Save/Load** in the header (in this browser) and the **Projects** panel
(in the project database) store the lens with everything in the editor:
variables, solves, pickups, constraints, configurations and the merit
function. Loading resolves it, so the editor and the analyses agree; a
lens that no longer resolves opens as saved, marked as changed. Projects
saved before this kept only the system: they open as before, converted
into the editor.

## The Lens Data Editor

### Rows

Each row is a surface. Its columns are type, radius, thickness, material
(a catalog glass, empty for air, `MIRROR` to reflect), semi-diameter,
conic and the stop flag. Thickness is the distance to the next surface.

- **Insert before / after** and **Delete** edit the rows.
- Click a cell's **f** marker to make it a variable, or to give it a
  solve or a pickup.
- Selecting a row opens its surface details:
  - aspheric, Q, Zernike, XY polynomial and diffractive terms;
  - toroid radii;
  - its position: decentres and tilts of this surface alone. The axis after it
    goes on as before; for a mirror, **Axis after it** can follow the
    reflection instead, which makes a fold mirror one row. To move everything
    after a point, insert a coordinate break;
  - obscurations and rectangular or elliptical apertures;
  - a thin-film coating (layers by material or index, or a quarter-wave
    AR layer).
- Object distance, object height and entrance pupil diameter sit above
  the table. For an object at infinity the field is its half angle to the
  axis, below 180 degrees: a fisheye for 185 degrees has 92.5. From 90 degrees
  distortion is against f·θ instead of f·tan θ, and the plots say so. The
  field table and wavelengths come with the lens or a sample.

### Files

| Button | What it does |
|--------|--------------|
| **Samples** | Published lenses with their sources: the Geiser triplet, a double Gauss (US 2,784,643), Kidger's Petzval, a phone camera lens with aspheres (US 7,535,658) and the Hubble telescope |
| **Open .seq / .zmx** | Reads Code V and Zemax files; anything not carried over is listed |
| **My glass catalogs** | Imports AGF glass catalogs and looks up their glasses; type a glass's name in the Material column to use it |
| **Save .seq / .zmx** | Writes them back, listing anything the format cannot hold |
| **STEP / IGES** | The elements and mirrors as CAD solids (STEP) or surfaces (IGES) in millimetres. Each element has a flat land and a cylindrical edge 0.5 mm outside its clear aperture, and mirrors a substrate D/8 thick. Elements stand where the rays meet them, also behind fold mirrors. Elements whose surfaces are tilted against each other and non-rotationally-symmetric surfaces are left out and listed |

### Undo and redo

The editor's **Undo** and **Redo** step through its edits, resolves,
optimizations, imports and AI assistant edits. The header buttons and
Ctrl+Z / Ctrl+Shift+Z act on whatever was edited last: the lens, or the
system behind the analyses (which presets change). Inside a text field,
Ctrl+Z undoes typing as usual.

### Configurations

**Configurations** turns the lens into a zoom or multi-configuration
lens:

- each configuration overrides chosen values: any surface parameter
  (thicknesses, radii, ...) and the object distance, object height,
  field angle and entrance pupil diameter;
- configurations carry weights in the merit function;
- constraints can apply to a single configuration.

### Optimization

1. Mark the variables: radii, thicknesses, conics, aspheric terms, and
   nd/νd on model glasses.
2. Optionally edit the **Merit function**:
   - the image term is transverse ray error or wavefront variance (from
     the chief ray or the spot centroid);
   - add weighted operands, such as distortion, colour, the MTF at a
     frequency, a Zernike term, or a ray's height or angle at a surface.
3. Add **Constraints** that must hold exactly: EFL, BFL, working
   F-number, magnification, track, centre and edge thickness, distortion,
   chief-ray angle, image height, MTF, ray heights and angles, and others.
   **Check** shows their current values.
4. **Optimize** runs damped least squares. The report shows the merit
   before and after and the convergence.
5. **Global search** starts the optimizer from many points (Sobol
   sampling, in parallel worker processes) and keeps the distinct
   solutions.

Operands and constraints on a ray, the MTF or a Zernike term have settings
under **Measured at**:

- **Ray:** the surface (or the image), field, wavelength, and the point of
  the stop it crosses. Pupil (0, 0) is the chief ray and (0, 1) the upper
  edge ray.
- **MTF:** the field, the frequency, and one wavelength or all of them. To
  keep it above a level, use a constraint _within limits_ with a minimum.
  MTF targets are much slower than the ray merit: improve the lens without
  them first.
- **Zernike:** the field, wavelength and term, numbered as in the wavefront
  analysis.

For anything else, write the target yourself. **Add Python target** makes a
function, `target(lens)`, that returns a number. Click **Approve this code**,
then choose the kind _Python target_ for an operand or constraint. Below the
code is a list of what it can read;
[OPTICS.md](./OPTICS.md#targets-written-in-python) has the details.

**Python targets run with all your rights on this computer. There is no
sandbox:** the code can read, change and delete your files and use the
network. So:

- When a project brings code, Kestrova shows it and asks. Approve it only if
  you understand it or trust where it comes from. After **Do not run it**, the
  lens opens and works; the target shows "not run", and **Optimize** asks you
  to approve or remove it. You can still approve it later with **Read and
  approve…**.
- Any change to the code has to be approved again, and so does the same
  project on another computer.
- **Withdraw approval** stops the code from running again.
- A function that takes more than 30 seconds is stopped.

6. **Substitute glasses** tries nearby catalog glasses on each glass,
   re-optimizing each, and keeps the ones that help.
7. **Desensitize** (in the merit function, with the wavefront merit)
   adds the predicted tolerance degradation, so the optimizer prefers
   designs that are easier to build.

### Tolerancing

**Analyse with default tolerances** gives the lens's tolerance budget:

- **Measure:** what the analysis is of. The RMS wavefront over the whole
  field is the start; choose an MTF and its frequency, or any other property
  a merit operand can be on, at one field, averaged over the fields or at the
  worst one. For fields on both sides of the axis to count when elements tilt
  or decentre, enter both in the field table. With **Centring** they are added
  for you, and a line under the result says so.
- **Passes if:** the least or largest value a build may have. The analysis
  then gives the **Yield**.
- **Default tolerances:** for each element, power in fringes, thickness,
  index, Abbe number, surface tilt, element decentre and element tilt.
  **Load default tolerances** puts them in the table to edit.
- **Irregularity:** how far a surface may be from its shape besides the
  power, in fringes. It is not in the default set: **Add irregularity** puts it
  on every surface, astigmatic or rotationally symmetric. An astigmatic one
  lies along a random direction in every build; the list of sensitivities says
  along which it does most harm.
- **Sensitivity:** how much each tolerance changes what is measured, the
  worst offender first. Every build is refocused for the least RMS wavefront
  over the field (**Refocus limit**), also when an MTF is measured.
- **Centring:** what else is adjusted when the lens is built. **Add** an
  element or mirror that is moved sideways or tilted, or a tilt of the image
  plane. Each is adjusted in x and y, up to the limit you type (empty: free).
  Choose a later last surface to move several elements as a group. The result
  shows how far each one moves in a typical build and at most, and how often it
  is at its limit. If two do the same to your lens it says so: one is enough.
- **Predicted distribution:** over many builds (**Builds**), with what any
  two errors do together. For anything but the RMS wavefront a line says how
  far the estimate is off on 20 builds traced exactly. Where it says the
  estimate is poor, go by the next item.
- **Check with Monte Carlo:** traces and refocuses real random builds, and
  counts the yield. Builds that cannot be measured are listed with the reason
  and do not pass.
- **Inverse sensitivity:** tolerance limits that fit a **Budget**, in the
  units of what is measured.

**Zoom lenses** are toleranced at all positions together (**Positions**), as
one lens with one set of errors:

- **Focus is set** once for all positions: it is adjusted when the lens is
  built and stays as it zooms. Choose **at each position** for a lens that is
  focused again whenever it has zoomed, for example by autofocus.
- A build passes only if it does at every position, so the yield of all
  positions is at most that of the worst one.
- **Measured at** takes what is measured at one position only. The others
  still count for a focus that they share.
- The table under the result lists the lens as a whole and each position.
  Click one to see its sensitivities, distribution and yield. For all
  positions the list of tolerances says at which position each does most
  harm.

Every position takes as long as a run on it alone; choose **Only the one
shown** to try things quickly.

A Python target has to be approved first, as in the merit function. An MTF
takes 2 to 6 times as long as the RMS wavefront: from a minute for a triplet
to several minutes for a long lens or a zoom.

If the lens cannot pass the whole pupil at some fields, a note names them:
their results are for the part of the pupil it passes. An error that names a
tolerance means the lens fails at that limit; use a smaller one.

## Analysis tabs

| Tab | Contents |
|-----|----------|
| Lens Layout | The lens with its true surface shapes and real rays per field. In 2D, the meridional section with the stop marked; in 3D, the elements and the marginal ray ring (drag to turn) |
| Footprint | Where the beams of the fields and wavelengths meet a surface, with its clear aperture. Dots reach the image, circles are lost at a later surface and crosses are blocked by this one; the table counts the lost rays by surface |
| Ray Fan | Transverse ray errors, tangential and sagittal, per field |
| OPD | Optical path difference fans |
| Field Curvature | Tangential and sagittal focus against field |
| MTF | Polychromatic diffraction MTF (Hopkins or FFT, chosen automatically by default), against frequency, through focus and across the field. Method Huygens: see below |
| PSF | Diffraction PSF and encircled energy, by FFT or Huygens |
| Line Spread | Tangential and sagittal line spread against the diffraction limit, with the width at half maximum, and the edge spread |
| Distortion & Colour | Distortion, F-theta distortion, lateral colour and relative illumination against field, and the distortion grid: the image of a square grid (blue) against the ideal one (grey), to scale or exaggerated |
| Polarization | Transmittance, diattenuation and retardance over the pupil, and transmittance per wavelength (Fresnel losses and coatings) |
| Environment | Focus drift, EFL and wavefront from -20 to 60 °C (or any range) and at any pressure, with an optional housing CTE |
| Gaussian Beam | A beam's waist, Rayleigh range and size through the lens (with M²) |
| Image Simulation | A test target imaged through the lens: wavelength-weighted PSF, illumination, distortion and sensor noise |
| Chromatic | Longitudinal and lateral colour |
| Ghosts | Every double reflection traced exactly with coating or Fresnel reflectances, brightest first |
| Report | The design report (prescription, first order, fields, MTF, line spread, distortion grid, footprints, Seidel, tolerance budget, drawings) as PDF or HTML |
| Drawings | ISO 10110 drawings of every glass element, with codes you can fill in (surface imperfections, bubbles, ...) |
| Script | A Python console with the scripting API on the editor's lens (Ctrl+Enter runs; see [SCRIPTING.md](./SCRIPTING.md)) |

**Huygens or not?** The default methods calculate the PSF and MTF from the
pupil. That is fast, and right for most lenses. Choose **Huygens** in the MTF or
PSF tab when the image surface is tilted (a coordinate break before the image),
when it is curved (type its radius in **Image radius**), or when the lens is
faster than about F/2.5 (NA 0.2). It adds up the light on the image surface
itself and takes one to some tens of seconds. Below the plot it says how
accurate it is and how far the other method is off: if that is less than you
care about, use the faster one. If the image is too blurred for it, it says so.

Analyses that need the lens data (Lens Layout, Footprint, Environment, Report,
Drawings, Script) ask for a lens when there is none.

## Presets

| Preset | Description |
|--------|-------------|
| Single Thin Lens | One ideal lens |
| Keplerian Telescope | Two positive lenses, afocal |
| Galilean Telescope | Positive objective, negative eyepiece |
| Compound Microscope (thin lenses) | Objective and eyepiece |
| Beam Expander (Keplerian, 3x) | Expands a collimated beam |
| 4f Relay | Two identical lenses 2f apart |
| Collimator | Collimates a point source |
| Thin-Lens Achromat (N-BK7 / N-SF5) | Cemented achromat from first-order design |
| Thick Biconvex Lens | A real singlet |
| Parabolic Mirror Telescope (prime focus) | A paraboloid without spherical aberration |

Thin lenses are ideal (aberration-free). Use thick lenses, surfaces,
mirrors or the samples to see real aberrations.

## Keyboard shortcuts

| Shortcut | Action |
|----------|--------|
| Ctrl+S / Ctrl+L | Save / load the project in the browser |
| Ctrl+Z | Undo (the lens or the system, whichever was edited last) |
| Ctrl+Shift+Z or Ctrl+Y | Redo |
| Ctrl+D | Dark mode |
| Ctrl+R | Refresh the simulation |
| Ctrl+Enter | Run the script (Script tab) |
| Escape | Clear the error message |

## Conventions

- Light travels left to right along z, and heights are positive above
  the axis.
- A radius is positive when its centre of curvature lies to the right.
- Thicknesses are signed. They turn negative after a mirror, as in
  Code V and Zemax.
- The engine works in SI units (metres, radians). The units menu only
  changes the display. Scripts and the API use metres.

[OPTICS.md](./OPTICS.md) has the full conventions.

## AI assistant

The assistant in the left panel works on the lens in the Lens Data
Editor. It:

- edits surfaces ("set thickness of surface 2 to 5 mm", "set the glass
  of surface 1 to N-SF5", "make surface 3 a mirror", "insert a surface
  after surface 2", "delete surface 4");
- sets system data ("set object at infinity", "set entrance pupil
  diameter to 10 mm", "set field angle to 10 deg", "set wavelengths to
  486, 588 and 656 nm");
- marks variables and optimizes ("vary radius of surface 1", "optimize
  holding focal length 50 mm at f/4");
- analyses, explains and diagnoses the lens ("analyze", "explain",
  "what's wrong"), says how the beams fill a surface ("footprint on
  surface 2") and adds up the light on the image surface ("huygens mtf of
  field 1 at 50 lp/mm");
- designs a starting system ("design a 5x imaging system at 532 nm with
  a 10 mm aperture"), which replaces the lens.

Surfaces are numbered as in the editor (from 0), or named "the stop",
"the last surface" or by their label. A length without a unit is in
millimetres and an angle in degrees.

An edit comes back resolved, as **Resolve** gives it: it goes into the
editor and drives the analyses, and the editor's **Undo** takes it back.
Every number in the replies comes from the engine. The assistant works
offline with a rule-based parser; a local LLM (Ollama) is optional for
prompts the parser does not understand (see
[DEVELOPMENT.md](./DEVELOPMENT.md#environment-variables)).

## Troubleshooting

| Problem | What to do |
|---------|------------|
| "Failed to fetch default system" or nothing loads | The backend must be running on port 8000 (the desktop app starts its own) |
| An analysis says the image space is afocal | Image-plane analyses need a focusing lens. Telescopes in afocal mode have no image |
| No rays reach the image | Check the semi-diameters (fixed apertures can block the beam) and the field size. Light from 90 degrees or more needs a front surface that curves towards it: it never meets a flat one |
| The first analysis after starting is slow | The compiled ray trace compiles once and is then cached |
| Optimization does not improve the merit | Check the variables are free to move (constraints may pin them), or try Global search |
| A file opens with warnings | The warnings list what was not carried over from the Code V or Zemax file |

Bug reports and feature requests go to the repository's Issues page.

## References

- W. T. Welford, *Aberrations of Optical Systems*
- W. J. Smith, *Modern Optical Engineering*
- M. Born and E. Wolf, *Principles of Optics*
- ISO 10110, *Optics and photonics: Preparation of drawings for optical
  elements and systems*
