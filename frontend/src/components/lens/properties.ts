/**
 * System properties shared by constraints and merit operands (mirrors
 * lens_data.ConstraintKind): labels, units and display conversion.
 */
import {
  LENGTH_UNIT_LABELS,
  SURFACE_CONSTRAINTS,
  fromMeters,
  toMeters,
} from "../../types";
import type {
  LengthUnit,
  LensConstraintKind,
  LensData,
  LensTarget,
} from "../../types";

export const PROPERTY_LABELS: Record<LensConstraintKind, string> = {
  efl: "Effective focal length",
  bfl: "Back focal length",
  working_f_number: "Working F-number",
  magnification: "Magnification",
  total_track: "Total track",
  center_thickness: "Centre thickness",
  edge_thickness: "Edge thickness",
  distortion: "Distortion",
  chief_ray_angle: "Chief-ray angle",
  image_height: "Real image height",
  spot_rms: "RMS spot radius",
  wavefront_rms: "RMS wavefront",
  lateral_color: "Lateral colour",
  axial_color: "Axial colour",
  seidel_S1: "Seidel S-I (spherical)",
  seidel_S2: "Seidel S-II (coma)",
  seidel_S3: "Seidel S-III (astigmatism)",
  seidel_S4: "Seidel S-IV (Petzval)",
  seidel_S5: "Seidel S-V (distortion)",
  ray_x: "Ray position x",
  ray_y: "Ray position y",
  ray_z: "Ray position z",
  ray_dir_x: "Ray direction cosine x",
  ray_dir_y: "Ray direction cosine y",
  ray_dir_z: "Ray direction cosine z",
  ray_incidence: "Ray angle of incidence",
  ray_refraction: "Ray angle of refraction",
  mtf_tangential: "MTF, tangential",
  mtf_sagittal: "MTF, sagittal",
  mtf_average: "MTF, average",
  zernike: "Zernike term",
  python: "Python target",
};

type Unit = "length" | "angle" | "fraction" | "waves" | "number";

const UNITS: Record<LensConstraintKind, Unit> = {
  efl: "length",
  bfl: "length",
  working_f_number: "number",
  magnification: "number",
  total_track: "length",
  center_thickness: "length",
  edge_thickness: "length",
  distortion: "fraction",
  chief_ray_angle: "angle",
  image_height: "length",
  spot_rms: "length",
  wavefront_rms: "waves",
  lateral_color: "length",
  axial_color: "length",
  seidel_S1: "length",
  seidel_S2: "length",
  seidel_S3: "length",
  seidel_S4: "length",
  seidel_S5: "length",
  ray_x: "length",
  ray_y: "length",
  ray_z: "length",
  ray_dir_x: "number",
  ray_dir_y: "number",
  ray_dir_z: "number",
  ray_incidence: "angle",
  ray_refraction: "angle",
  mtf_tangential: "number",
  mtf_sagittal: "number",
  mtf_average: "number",
  zernike: "waves",
  python: "number",
};

/** Properties of one real ray at a surface. */
export const RAY_PROPERTIES: LensConstraintKind[] = [
  "ray_x",
  "ray_y",
  "ray_z",
  "ray_dir_x",
  "ray_dir_y",
  "ray_dir_z",
  "ray_incidence",
  "ray_refraction",
];

/** The diffraction MTF at one spatial frequency. */
export const MTF_PROPERTIES: LensConstraintKind[] = [
  "mtf_tangential",
  "mtf_sagittal",
  "mtf_average",
];

/** Properties measured at a wavelength that can be chosen. */
export const WAVELENGTH_PROPERTIES: LensConstraintKind[] = [
  ...RAY_PROPERTIES,
  ...MTF_PROPERTIES,
  "zernike",
];

/** Zernike terms a target can be on: Noll's Z1 to Z37. */
export const ZERNIKE_TERMS = 37;

/** Names of the lower Zernike terms, from Z1. */
export const ZERNIKE_NAMES = [
  "piston",
  "tilt x",
  "tilt y",
  "defocus",
  "astigmatism 45°",
  "astigmatism 0°",
  "coma y",
  "coma x",
  "trefoil y",
  "trefoil x",
  "spherical",
];

/**
 * The properties a target of this lens can be on, as [kind, label]: Python
 * only when the lens has a Python target.
 */
export function propertyOptions(
  lens: LensData,
): [LensConstraintKind, string][] {
  const all = Object.entries(PROPERTY_LABELS) as [LensConstraintKind, string][];
  return lens.python_targets?.length
    ? all
    : all.filter(([kind]) => kind !== "python");
}

/** What tells targets of one property apart: " (surface 2)", " (50 cycles/mm)". */
export function whereMeasured(t: LensTarget): string {
  if (t.function) return ` (${t.function})`;
  if (t.surface !== null && t.surface !== undefined)
    return ` (surface ${t.surface})`;
  if (t.frequency) return ` (${t.frequency} cycles/mm)`;
  return t.term ? ` (Z${t.term})` : "";
}

/** Properties measured at one field (default: the last of the field table). */
export const FIELD_PROPERTIES: LensConstraintKind[] = [
  "distortion",
  "chief_ray_angle",
  "image_height",
  "spot_rms",
  "wavefront_rms",
  "lateral_color",
  ...WAVELENGTH_PROPERTIES,
];

/**
 * The settings of a target changed to another property: those the new one
 * takes are kept or get a default, the others are cleared (the backend
 * rejects a setting that does not apply).
 */
export function settingsFor(
  kind: LensConstraintKind,
  from: LensTarget,
  lens: LensData,
): Omit<LensTarget, "configuration"> {
  const isRay = RAY_PROPERTIES.includes(kind);
  const wasRay = RAY_PROPERTIES.includes(from.kind);
  // a thickness starts at the first element's front, a ray at the image
  const firstGlass = lens.surfaces.findIndex(
    (s) => s.material !== null && s.material !== "MIRROR",
  );
  let surface: number | null = null;
  if (SURFACE_CONSTRAINTS.includes(kind))
    surface = from.surface ?? Math.max(firstGlass, 0);
  else if (isRay && wasRay) surface = from.surface ?? null;
  return {
    kind,
    surface,
    field: FIELD_PROPERTIES.includes(kind) ? (from.field ?? null) : null,
    wavelength: WAVELENGTH_PROPERTIES.includes(kind)
      ? (from.wavelength ?? null)
      : null,
    pupil_x: isRay ? (from.pupil_x ?? null) : null,
    pupil_y: isRay ? (from.pupil_y ?? null) : null,
    frequency: MTF_PROPERTIES.includes(kind) ? (from.frequency ?? 50) : null,
    term: kind === "zernike" ? (from.term ?? 4) : null,
    function:
      kind === "python"
        ? (from.function ?? lens.python_targets?.[0]?.name ?? null)
        : null,
  };
}

export function isLengthProperty(kind: LensConstraintKind): boolean {
  return UNITS[kind] === "length";
}

/** A property value (SI: m, rad, fraction, waves) in display units. */
export function toDisplayValue(
  kind: LensConstraintKind,
  v: number,
  unit: LengthUnit,
): number {
  switch (UNITS[kind]) {
    case "length":
      return fromMeters(v, unit);
    case "angle":
      return (v * 180) / Math.PI;
    case "fraction":
      return v * 100;
    default:
      return v;
  }
}

/** The SI value of a property shown in display units. */
export function fromDisplayValue(
  kind: LensConstraintKind,
  v: number,
  unit: LengthUnit,
): number {
  switch (UNITS[kind]) {
    case "length":
      return toMeters(v, unit);
    case "angle":
      return (v * Math.PI) / 180;
    case "fraction":
      return v / 100;
    default:
      return v;
  }
}

/** The unit label of a property in display units ("" for pure numbers). */
export function unitLabel(kind: LensConstraintKind, unit: LengthUnit): string {
  switch (UNITS[kind]) {
    case "length":
      return LENGTH_UNIT_LABELS[unit];
    case "angle":
      return "°";
    case "fraction":
      return "%";
    case "waves":
      return "waves";
    default:
      return "";
  }
}

/** A value for display, 8 significant figures. */
export function showValue(
  kind: LensConstraintKind,
  v: number | null | undefined,
  unit: LengthUnit,
): string {
  if (v === null || v === undefined) return "";
  return String(Number(toDisplayValue(kind, v, unit).toPrecision(8)));
}
