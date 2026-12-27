/**
 * Pure edits on a LensData prescription (no backend calls), used by the
 * lens data editor: inserting and deleting rows with pickup sources kept
 * pointing at the same surfaces, constraints and merit operands too, and the variable / solve / pickup flag
 * of a single parameter.
 */

import type {
  LensData,
  LensSurface,
  LensTarget,
  Pickup,
  Solve,
  SurfaceType,
} from "../../types";

/** Why a field angle (degrees) cannot be used, or null. */
export const fieldAngleError = (degrees: number): string | null =>
  Math.abs(degrees) < 180
    ? null
    : `A field angle must be below 180 degrees, not ${degrees}`;

/** How a parameter's value is determined. */
export type Modifier =
  | { kind: "fixed" }
  | { kind: "variable" }
  | { kind: "solve"; solve: Solve }
  | { kind: "pickup"; pickup: Pickup };

/** Tilts and decenters: of a coordinate break those of the axis, of any other
 * surface its own. */
export const PLACEMENT_PARAMETERS = [
  "decenter_x",
  "decenter_y",
  "decenter_z",
  "tilt_x",
  "tilt_y",
  "tilt_z",
] as const;

const OWN_PARAMETERS: Record<SurfaceType, string[]> = {
  standard: ["radius", "thickness", "conic", "semi_diameter"],
  even_asphere: ["radius", "thickness", "conic", "semi_diameter"],
  odd_asphere: ["radius", "thickness", "conic", "semi_diameter"],
  q_asphere: ["radius", "thickness", "conic", "semi_diameter"],
  toroid: ["radius", "thickness", "conic", "semi_diameter"],
  zernike: ["radius", "thickness", "conic", "semi_diameter"],
  xy_polynomial: ["radius", "thickness", "conic", "semi_diameter"],
  diffractive: ["radius", "thickness", "conic", "semi_diameter"],
  paraxial: ["focal_length", "thickness", "semi_diameter"],
  coordinate_break: ["thickness"],
  component: ["thickness"],
};

/** Parameters each surface type has (mirrors lens_data.PARAMETERS, minus aspheric terms). */
export const SURFACE_PARAMETERS = Object.fromEntries(
  Object.entries(OWN_PARAMETERS).map(([type, own]) => [
    type,
    [...own, ...PLACEMENT_PARAMETERS],
  ]),
) as Record<SurfaceType, string[]>;

/** Surface types with a base conic, glass after them and a clear aperture. */
export const SHAPED_TYPES: SurfaceType[] = [
  "standard",
  "even_asphere",
  "odd_asphere",
  "q_asphere",
  "toroid",
  "zernike",
  "xy_polynomial",
  "diffractive",
];

/** Types whose polynomial terms are normalised to norm_radius. */
export const NORMALISED_TYPES: SurfaceType[] = [
  "q_asphere",
  "zernike",
  "xy_polynomial",
];

/** Model-glass parameters (a surface whose material is "MODEL:<nd>:<vd>"). */
export const GLASS_PARAMETERS = ["glass_nd", "glass_vd"];

/** (nd, Vd) of a model glass name, or null for any other material. */
export function parseModelGlass(
  material: string | null | undefined,
): [number, number] | null {
  const m = /^MODEL:([^:]+):([^:]+)$/i.exec((material ?? "").trim());
  if (!m) return null;
  const nd = Number(m[1]);
  const vd = Number(m[2]);
  return Number.isFinite(nd) && Number.isFinite(vd) ? [nd, vd] : null;
}

/** The material name of a model glass (as optics.materials.model_glass_name). */
export function modelGlassName(nd: number, vd: number): string {
  return `MODEL:${Number(nd.toPrecision(12))}:${Number(vd.toPrecision(12))}`;
}

/**
 * A material's name to show: a user glass ("GLASS:<name>:<data>...", as
 * optics.materials.user_glass_name) without its data.
 */
export function materialLabel(material: string | null | undefined): string {
  const m = /^GLASS:([^:]*)/i.exec(material ?? "");
  return m ? m[1] : (material ?? "");
}

export function hasParameter(surface: LensSurface, param: string): boolean {
  if (GLASS_PARAMETERS.includes(param)) {
    return (
      SHAPED_TYPES.includes(surface.surface_type) &&
      parseModelGlass(surface.material) !== null
    );
  }
  return SURFACE_PARAMETERS[surface.surface_type].includes(param);
}

/** Whether a surface is tilted or decentered by itself. */
export function isMoved(surface: LensSurface): boolean {
  return (
    surface.surface_type !== "coordinate_break" &&
    PLACEMENT_PARAMETERS.some((p) => surface[p])
  );
}

/**
 * The surface as another type. Flags on parameters the new type does not have
 * go, and the tilts and decenters where a coordinate break becomes a surface
 * or a surface a break: they would mean something else.
 */
export function setSurfaceType(
  surface: LensSurface,
  type: SurfaceType,
): LensSurface {
  let next: LensSurface = { ...surface, surface_type: type };
  const kept = new Set(SURFACE_PARAMETERS[type]);
  const wasBreak = surface.surface_type === "coordinate_break";
  if (wasBreak !== (type === "coordinate_break")) {
    for (const p of PLACEMENT_PARAMETERS) {
      kept.delete(p);
      next[p] = 0;
    }
    next.break_order = "decenter_then_tilt";
    next.axis_after = "return";
  }
  for (const p of new Set([
    ...surface.variables,
    ...Object.keys(surface.solves),
    ...Object.keys(surface.pickups),
  ])) {
    if (!kept.has(p)) next = setModifier(next, p, { kind: "fixed" });
  }
  return next;
}

/**
 * The surface with a new material; nd / Vd flags are dropped when the new
 * material is not a model glass (the backend rejects them otherwise), and
 * the axis only follows the reflection of a mirror.
 */
export function setMaterial(
  surface: LensSurface,
  material: string | null,
): LensSurface {
  let next: LensSurface = { ...surface, material };
  if (parseModelGlass(material) === null) {
    for (const p of GLASS_PARAMETERS)
      next = setModifier(next, p, { kind: "fixed" });
  }
  if (material !== "MIRROR" && next.axis_after === "bend")
    next.axis_after = "return";
  return next;
}

export function newSurface(): LensSurface {
  return {
    label: "",
    element: null,
    surface_type: "standard",
    radius: 0,
    conic: 0,
    aspheric_coefficients: [],
    thickness: 0,
    material: null,
    semi_diameter: null,
    is_stop: false,
    variables: [],
    solves: {},
    pickups: {},
    semi_diameter_auto: false,
  };
}

function mapPickups(
  surface: LensSurface,
  remap: (source: number) => number | null,
): LensSurface {
  const pickups: Record<string, Pickup> = {};
  for (const [param, p] of Object.entries(surface.pickups)) {
    const source = remap(p.source);
    if (source !== null) pickups[param] = { ...p, source };
  }
  return { ...surface, pickups };
}

/** The lens's constraints and merit operands on their surfaces' new numbers;
 * one whose surface is gone goes with it. */
function renumberTargets(
  lens: LensData,
  remap: (surface: number) => number | null,
): Partial<LensData> {
  const moved = <T extends LensTarget>(targets: T[]): T[] =>
    targets.flatMap((t) => {
      if (t.surface === null || t.surface === undefined) return [t];
      const surface = remap(t.surface);
      return surface === null ? [] : [{ ...t, surface }];
    });
  return {
    ...(lens.constraints && { constraints: moved(lens.constraints) }),
    ...(lens.merit && {
      merit: { ...lens.merit, operands: moved(lens.merit.operands) },
    }),
  };
}

/** Insert a new surface so that it becomes surface `index`. */
export function insertSurface(
  lens: LensData,
  index: number,
  surface: LensSurface = newSurface(),
): LensData {
  const i = Math.max(0, Math.min(index, lens.surfaces.length));
  const remap = (k: number) => (k >= i ? k + 1 : k);
  const shifted = lens.surfaces.map((s) => mapPickups(s, remap));
  return {
    ...lens,
    ...renumberTargets(lens, remap),
    surfaces: [...shifted.slice(0, i), surface, ...shifted.slice(i)],
  };
}

/**
 * Delete surface `index`. Pickups from it are dropped (the picked-up value
 * stays as a fixed value), and so are constraints and operands on it; the
 * stop cannot be deleted.
 */
export function deleteSurface(lens: LensData, index: number): LensData {
  if (index < 0 || index >= lens.surfaces.length) return lens;
  if (lens.surfaces[index].is_stop) {
    throw new Error(
      "The aperture stop cannot be deleted; move the stop to another surface first",
    );
  }
  if (lens.surfaces.length <= 1)
    throw new Error("A lens needs at least one surface");
  const remap = (k: number) => (k === index ? null : k > index ? k - 1 : k);
  const surfaces = lens.surfaces
    .filter((_, k) => k !== index)
    .map((s) => mapPickups(s, remap));
  return { ...lens, ...renumberTargets(lens, remap), surfaces };
}

/** Make surface `index` the (only) aperture stop. */
export function setStop(lens: LensData, index: number): LensData {
  return {
    ...lens,
    surfaces: lens.surfaces.map((s, k) =>
      s.is_stop === (k === index) ? s : { ...s, is_stop: k === index },
    ),
  };
}

export function getModifier(surface: LensSurface, param: string): Modifier {
  if (surface.variables.includes(param)) return { kind: "variable" };
  const solve = surface.solves[param];
  if (solve) return { kind: "solve", solve };
  const pickup = surface.pickups[param];
  if (pickup) return { kind: "pickup", pickup };
  return { kind: "fixed" };
}

/** The surface with `param` made fixed, variable, solved or picked up (exclusive). */
export function setModifier(
  surface: LensSurface,
  param: string,
  modifier: Modifier,
): LensSurface {
  const variables = surface.variables.filter((v) => v !== param);
  const solves = { ...surface.solves };
  const pickups = { ...surface.pickups };
  delete solves[param];
  delete pickups[param];
  if (modifier.kind === "variable") variables.push(param);
  if (modifier.kind === "solve") solves[param] = modifier.solve;
  if (modifier.kind === "pickup") pickups[param] = modifier.pickup;
  return { ...surface, variables, solves, pickups };
}

/** Number of parameters flagged as variables. */
export function countVariables(lens: LensData): number {
  return lens.surfaces.reduce((n, s) => n + s.variables.length, 0);
}
