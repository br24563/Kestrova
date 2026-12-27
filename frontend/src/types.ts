/**
 * TypeScript type definitions for the optical design engine.
 *
 * These types mirror the Python Pydantic models in the backend.
 * All length values are in meters (SI base unit).
 * All angle values are in radians (SI base unit).
 */

// ---------------------------------------------------------------------------
// Optical Components
// ---------------------------------------------------------------------------

export type ComponentType =
  "thin_lens" | "spherical_surface" | "thick_lens" | "aperture" | "mirror";

export interface OpticalComponentBase {
  id: string;
  position: number; // meters along optical axis
}

export interface ThinLens extends OpticalComponentBase {
  type: "thin_lens";
  focal_length: number; // meters
  aperture_diameter: number; // meters
  material: string;
}

export interface SphericalSurface extends OpticalComponentBase {
  type: "spherical_surface";
  radius: number; // meters
  thickness: number; // meters
  material: string;
}

export interface ThickLens extends OpticalComponentBase {
  type: "thick_lens";
  radius1: number; // meters
  radius2: number; // meters
  thickness: number; // meters
  aperture_diameter: number; // meters
  material: string;
}

export interface ApertureStop extends OpticalComponentBase {
  type: "aperture";
  diameter: number; // meters
}

export interface Mirror extends OpticalComponentBase {
  type: "mirror";
  width: number; // meters
  radius?: number; // meters, 0 = flat (backend default 0)
  conic?: number; // conic constant, 0 sphere, -1 paraboloid (default 0)
  aperture_diameter?: number | null; // meters (defaults to width)
}

export type OpticalComponent =
  ThinLens | SphericalSurface | ThickLens | ApertureStop | Mirror;

// ---------------------------------------------------------------------------
// Object and Image Plane
// ---------------------------------------------------------------------------

export interface OpticalObject {
  position: number; // meters
  height: number; // meters
  orientation: number; // radians
}

export interface ImagePlane {
  position: number; // meters
}

// ---------------------------------------------------------------------------
// Analysis Settings
// ---------------------------------------------------------------------------

export interface AnalysisSettings {
  num_rays: number;
  ray_types: string[];
  aperture_fraction: number;
  wavelength: number; // meters
}

// ---------------------------------------------------------------------------
// Optical System
// ---------------------------------------------------------------------------

/** One field point (Code V field table); units follow `field_type`. */
export interface FieldPoint {
  x: number;
  y: number;
  weight?: number;
  vux?: number; // Code V vignetting factors, each in [0, 1)
  vlx?: number;
  vuy?: number;
  vly?: number;
}

/** `angle`: x and y as direction tangents; `polar_angle`: hypot(x, y) off
 * the axis, towards (x, y). Both in radians, below 180 degrees. */
export type FieldType =
  "object_height" | "angle" | "polar_angle" | "paraxial_image_height";

export interface OpticalSystem {
  components: OpticalComponent[];
  wavelengths: number[];
  object: OpticalObject;
  image_plane: ImagePlane;
  analysis_settings: AnalysisSettings;
  /** Field table; null/absent = 0, 0.7 and 1 of the object height. */
  fields?: FieldPoint[] | null;
  /** Units of the field points; null = angle at infinity, else object height. */
  field_type?: FieldType | null;
  /** One weight per wavelength; null = equal. */
  wavelength_weights?: number[] | null;
}

// ---------------------------------------------------------------------------
// Ray Tracing Models
// ---------------------------------------------------------------------------

export interface Ray {
  y: number; // meters
  theta: number; // radians
  z: number; // meters
  wavelength: number; // meters
  ray_type: string;
}

export interface RayPath {
  points: [number, number][]; // [z, y] points in meters
  ray_type: string;
  wavelength: number;
  initial_y: number;
  initial_theta: number;
  final_y: number;
  final_theta: number;
}

export interface RayTraceResult {
  ray_paths: RayPath[];
  image_position: number;
  image_height: number;
  paraxial_image_height: number;
}

// ---------------------------------------------------------------------------
// Analysis Result
// ---------------------------------------------------------------------------

// The backend sends null for infinite values (JSON has no infinity), e.g.
// the focal length of an afocal system or an image at infinity.
export interface AnalysisResult {
  effective_focal_length: number | null;
  magnification: number | null;
  image_distance: number | null;
  object_distance: number | null;
  f_number: number | null;
  numerical_aperture: number;
  aperture_diameter: number;
  working_distance: number | null;
  rms_spot_radius: number;
  /** Real-ray [x, y] image-plane intercepts relative to the centroid (m). */
  spot_points: [number, number][];
  is_image_real: boolean;
  is_image_inverted: boolean;
}

// ---------------------------------------------------------------------------
// API Response Types
// ---------------------------------------------------------------------------

export interface SystemResponse {
  system: OpticalSystem;
  warnings: string[];
}

export interface TraceRequest {
  system: OpticalSystem;
  num_rays?: number;
  aperture_fraction?: number;
}

export interface AnalyzeRequest {
  system: OpticalSystem;
  num_rays?: number;
  aperture_fraction?: number;
}

export interface ChromaticAberrationResult {
  wavelengths: number[];
  image_positions: number[];
  image_heights: number[];
  lca: number;
  tca: number;
}

// ---------------------------------------------------------------------------
// Diffraction Analysis Types
// ---------------------------------------------------------------------------

export interface PSFData {
  r: number[]; // radial distances (meters)
  intensity: number[]; // normalized intensity
}

export interface EncircledEnergyData {
  r: number[]; // radial distances (meters)
  energy: number[]; // fraction of total energy
}

export interface MTFData {
  frequency: number[]; // spatial frequency (cycles/meter)
  mtf: number[]; // system MTF (tangential) from the FFT of the pupil function
  tangential?: number[];
  sagittal?: number[];
  diffraction_limit?: number[]; // aberration-free MTF for the same NA
  cutoff: number; // cutoff frequency 2 NA / lambda (cycles/meter)
}

export interface DiffractionLimitedCheck {
  airy_disk_radius: number; // meters
  rms_spot_radius: number; // meters (geometric, for reference)
  strehl_ratio: number;
  rms_wavefront: number; // meters
  rms_wavefront_waves: number;
  criterion: string; // "Strehl >= 0.8 (Marechal)"
  is_diffraction_limited: boolean;
  margin: number | null; // Airy radius / RMS spot (null = infinite)
}

export interface DiffractionResult {
  psf: PSFData;
  encircled_energy: EncircledEnergyData;
  mtf: MTFData;
  airy_disk_radius: number;
  strehl_ratio: number;
  rms_wavefront: number;
  na_image: number;
  working_f_number: number;
  diffraction_limited: DiffractionLimitedCheck;
}

// ---------------------------------------------------------------------------
// Seidel Aberration Types
// ---------------------------------------------------------------------------

export interface SphericalAberrationData {
  longitudinal: number; // meters
  transverse: number; // meters
}

export interface SeidelResult {
  spherical_aberration: SphericalAberrationData;
  coma: number; // meters
  astigmatism: number; // meters
  field_curvature: number; // meters
  distortion: number; // dimensionless fraction
  paraxial_image_position: number; // meters
  paraxial_image_height: number; // meters
  tangential_focus: number; // meters, relative to the paraxial image
  sagittal_focus: number; // meters, relative to the paraxial image
  petzval_field_curvature: number; // meters
  longitudinal_color: number; // meters
  lateral_color: number; // meters
}

// ---------------------------------------------------------------------------
// Tolerance Analysis Types
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// System Comparison Types
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Unit Conversion Helpers
// ---------------------------------------------------------------------------

export const MM_TO_M = 0.001;
export const M_TO_MM = 1000;
export const NM_TO_M = 1e-9;
export const M_TO_NM = 1e9;

// Supported display units for length. Each maps to its factor TO meters.
export type LengthUnit = "nm" | "um" | "mm" | "cm" | "m";

export const LENGTH_UNIT_FACTORS: Record<LengthUnit, number> = {
  nm: 1e-9,
  um: 1e-6,
  mm: 1e-3,
  cm: 1e-2,
  m: 1.0,
};

export const LENGTH_UNIT_LABELS: Record<LengthUnit, string> = {
  nm: "nm",
  um: "μm",
  mm: "mm",
  cm: "cm",
  m: "m",
};

export const DEFAULT_LENGTH_UNIT: LengthUnit = "mm";

/**
 * Convert a value in meters to the given display unit.
 */
export function fromMeters(meters: number, unit: LengthUnit): number {
  return meters / LENGTH_UNIT_FACTORS[unit];
}

/** Format a number that may be null (infinite in the backend) as "∞". */
export function fmtNum(
  value: number | null | undefined,
  digits: number,
): string {
  if (value === null || value === undefined || !Number.isFinite(value))
    return "∞";
  return value.toFixed(digits);
}

/** Format a length in meters (null = infinite) in the given display unit. */
export function fmtLen(
  meters: number | null | undefined,
  unit: LengthUnit,
  digits: number,
): string {
  if (meters === null || meters === undefined || !Number.isFinite(meters))
    return "∞";
  return fromMeters(meters, unit).toFixed(digits);
}

/**
 * Convert a value in the given display unit to meters.
 */
export function toMeters(value: number, unit: LengthUnit): number {
  return value * LENGTH_UNIT_FACTORS[unit];
}

export function toMM(meters: number): number {
  return meters * M_TO_MM;
}

export function toM(mm: number): number {
  return mm * MM_TO_M;
}

export function toNm(meters: number): number {
  return meters * M_TO_NM;
}

export function formatValue(value: number, decimals: number = 3): string {
  return value.toFixed(decimals);
}

// ---------------------------------------------------------------------------
// Lens Data (surface-by-surface prescription, mirrors optics/lens_data.py)
// ---------------------------------------------------------------------------

export type SurfaceType =
  | "standard"
  | "even_asphere"
  | "odd_asphere"
  | "q_asphere"
  | "toroid"
  | "zernike"
  | "xy_polynomial"
  | "diffractive"
  | "paraxial"
  | "coordinate_break"
  | "component";

export type SolveKind =
  | "marginal_height"
  | "chief_height"
  | "marginal_angle"
  | "chief_angle"
  | "f_number";

export const THICKNESS_SOLVES: SolveKind[] = [
  "marginal_height",
  "chief_height",
];
export const RADIUS_SOLVES: SolveKind[] = [
  "marginal_angle",
  "chief_angle",
  "f_number",
];

/** A parameter computed from a paraxial ray (target: m, slope, or F-number). */
export interface Solve {
  kind: SolveKind;
  target: number;
}

/** parameter = scale * (surface `source`'s `parameter`) + offset. */
export interface Pickup {
  source: number; // 0-based surface index
  parameter?: string | null; // default: the same parameter
  scale: number;
  offset: number;
}

/** One row of the lens data editor. Lengths in meters, angles in radians. */
export interface LensSurface {
  label: string;
  element?: string | null;
  surface_type: SurfaceType;
  radius: number; // 0 = flat
  conic: number;
  aspheric_coefficients: number[];
  odd_coefficients?: number[]; // odd_asphere only: r^3, r^5, ...
  radius_x?: number; // toroid: x-z radius (0 = flat, a cylinder)
  norm_radius?: number | null; // Q, Zernike, XY polynomial terms
  q_type?: "qbfs" | "qcon";
  q_coefficients?: number[]; // q_0, q_1, ... (m)
  zernike_coefficients?: number[]; // Noll Z1, Z2, ... (m)
  xy_coefficients?: Record<string, number>; // "x<i>y<j>": C_ij (m)
  phase_coefficients?: number[]; // rad, of r^2, r^4, ... (r in m)
  diffraction_order?: number;
  obscuration_semi?: number | null; // central obscuration radius (m)
  aperture_shape?: "circular" | "rectangular" | "elliptical";
  aperture_half_x?: number | null;
  aperture_half_y?: number | null;
  /** Thin-film coating (absent or null = a bare Fresnel surface). */
  coating?: CoatingSpec | null;
  thickness: number; // to the next surface
  material: string | null; // medium after; null = air, "MIRROR" reflects
  semi_diameter: number | null; // null = automatic
  is_stop: boolean;
  focal_length?: number | null;
  ideal_lens_glass?: string;
  decenter_x?: number;
  decenter_y?: number;
  decenter_z?: number;
  tilt_x?: number;
  tilt_y?: number;
  tilt_z?: number;
  break_order?: "decenter_then_tilt" | "tilt_then_decenter";
  /** The axis after a tilted or decentered surface: as it was before, or,
   * for a mirror, along the reflected axis. */
  axis_after?: "return" | "bend";
  component?: Record<string, unknown> | null;
  variables: string[];
  solves: Record<string, Solve>;
  pickups: Record<string, Pickup>;
  semi_diameter_auto: boolean;
}

/** One thin-film layer: a database material or an explicit index n - ik. */
export interface CoatingLayer {
  material?: string | null;
  n?: number | null;
  k?: number;
  thickness: number; // m
}

/** A thin-film stack, layers in the order light meets them. */
export interface CoatingSpec {
  name?: string;
  layers: CoatingLayer[];
}

export interface LensData {
  name: string;
  surfaces: LensSurface[];
  object_distance: number | null; // null = object at infinity
  object_height: number;
  field_angle: number; // rad, below pi, for an object at infinity
  /** The aperture: at most one of these; none = the stop's semi-diameter. */
  entrance_pupil_diameter: number | null;
  image_f_number?: number | null; // focal length / entrance pupil diameter
  working_f_number?: number | null; // of the image cone, 1 / (2 n' tan U')
  image_na?: number | null;
  object_na?: number | null;
  wavelengths: number[];
  fields?: FieldPoint[] | null;
  field_type?: FieldType | null;
  first_surface_position: number;
  analysis_settings: AnalysisSettings;
  /** Held exactly by the optimizer (absent = none). */
  constraints?: LensConstraint[];
  /** Names of the configurations (absent or empty = one configuration). */
  configuration_names?: string[];
  /** Parameters that differ between configurations. */
  zoom?: ZoomRow[];
  configuration_weights?: number[] | null;
  /** What the optimizer minimises (absent = transverse, 3 rings, chief ray). */
  merit?: MeritSpec;
  /** Targets in Python; the engine runs only code the user has approved. */
  python_targets?: PythonTarget[];
}

/** A merit target in Python: `code` defines target(lens). */
export interface PythonTarget {
  name: string;
  code: string;
}

/** What the engine says about a Python target's code on this computer. */
export interface PythonTargetStatus {
  name: string;
  approved: boolean;
  /** Why it cannot be approved, e.g. a character that does not show. */
  problem: string | null;
}

/** A weighted target in the merit: weight * (value - target), SI units. */
export interface Operand extends LensTarget {
  target: number;
  weight: number;
}

/** The merit function (mirrors lens_data.MeritSpec). */
export interface MeritSpec {
  kind: "transverse" | "wavefront";
  rings: number;
  reference: "chief" | "centroid";
  image_weight: number;
  operands: Operand[];
  /** Desensitizing term (wavefront merit only); tolerances [] = the default set. */
  desensitize?: {
    weight: number;
    tolerances: Record<string, unknown>[];
    rings: number;
  } | null;
}

/** The merit term by term in one configuration. */
export interface MeritConfigurationReport {
  configuration: number;
  image_kind: "transverse" | "wavefront";
  image_rms: number | null; // m (transverse) or waves (wavefront)
  image_contribution: number;
  operands: (Operand & {
    value: number | null; // null when a Python target was not run
    contribution: number | null;
    /** Why a Python target was not run. */
    not_run?: string;
    index: number;
  })[];
  desensitize?: {
    weight: number;
    tolerances: { tolerance: string; rms_increase: number }[];
    predicted_rms_increase: number;
    contribution: number;
  } | null;
  merit: number;
}

export interface MeritReport {
  configurations: MeritConfigurationReport[];
  merit: number | null; // null when a Python target was not run
}

/** The ways to give the aperture (mirrors lens_data.APERTURE_KINDS). */
export const APERTURE_KINDS = [
  "entrance_pupil_diameter",
  "image_f_number",
  "working_f_number",
  "image_na",
  "object_na",
] as const;

export type ApertureKind = (typeof APERTURE_KINDS)[number];

/** System parameters a zoom row can vary (mirrors lens_data.SYSTEM_ZOOM_PARAMS). */
export const SYSTEM_ZOOM_PARAMETERS = [
  "object_distance",
  "object_height",
  "field_angle",
  ...APERTURE_KINDS,
] as const;

/**
 * One row of the configuration (zoom) table: a parameter and its value in
 * each configuration (meters / radians). surface null = a system parameter;
 * an object distance of null is at infinity.
 */
export interface ZoomRow {
  surface: number | null;
  parameter: string;
  values: (number | null)[];
  variable?: boolean;
}

/** Properties the optimizer can hold (mirrors lens_data.ConstraintKind). */
export type LensConstraintKind =
  | "efl"
  | "bfl"
  | "working_f_number"
  | "magnification"
  | "total_track"
  | "center_thickness"
  | "edge_thickness"
  | "distortion"
  | "chief_ray_angle"
  | "image_height"
  | "spot_rms"
  | "wavefront_rms"
  | "lateral_color"
  | "axial_color"
  | "seidel_S1"
  | "seidel_S2"
  | "seidel_S3"
  | "seidel_S4"
  | "seidel_S5"
  | "ray_x"
  | "ray_y"
  | "ray_z"
  | "ray_dir_x"
  | "ray_dir_y"
  | "ray_dir_z"
  | "ray_incidence"
  | "ray_refraction"
  | "mtf_tangential"
  | "mtf_sagittal"
  | "mtf_average"
  | "zernike"
  | "python";

/** Constraints that refer to one surface (its thickness to the next). */
export const SURFACE_CONSTRAINTS: LensConstraintKind[] = [
  "center_thickness",
  "edge_thickness",
];

/** A property and where it is measured (mirrors lens_data.Target). */
export interface LensTarget {
  kind: LensConstraintKind;
  /** Surface of a thickness, or of a ray (null = the image surface). */
  surface?: number | null;
  /** Field-table entry of a field property (null = the last). */
  field?: number | null;
  /** Configuration it applies to (null = every configuration). */
  configuration?: number | null;
  /**
   * Entry of the lens's wavelengths, for a ray, an MTF or a Zernike term
   * (null = the reference wavelength; for an MTF all of them, weighted).
   */
  wavelength?: number | null;
  /** Where a ray crosses the stop, as fractions of its radius (null = 0). */
  pupil_x?: number | null;
  pupil_y?: number | null;
  /** Spatial frequency of an MTF (cycles/mm). */
  frequency?: number | null;
  /** Noll index of a Zernike term. */
  term?: number | null;
  /** Name of one of the lens's Python targets. */
  function?: string | null;
}

/** A target or limits on a system property (lengths in meters). */
export interface LensConstraint extends LensTarget {
  target?: number | null;
  minimum?: number | null;
  maximum?: number | null;
}

/** A constraint with its current value. */
export interface LensConstraintStatus extends LensConstraint {
  value: number | null; // null when a Python target was not run
  satisfied: boolean;
  /** Why a Python target was not run. */
  not_run?: string;
  /** Index of the constraint in lens.constraints. */
  index?: number;
}

/** One optimizer cycle. */
export interface LensOptimizeHistory {
  merit: number; // sum of squared residuals (m^2 for the default merit)
  violation: number;
  damping: number;
}

export interface LensFirstOrder {
  efl: number | null;
  bfl: number | null;
  f_number: number | null;
  working_f_number: number | null;
  image_z: number | null;
  image_height: number | null;
  magnification: number | null;
  entrance_pupil_diameter: number;
  image_na?: number | null;
  object_na?: number | null; // null for an object at infinity
  exit_pupil_z: number | null;
}

export interface LensResolveResult {
  lens: LensData;
  system: OpticalSystem;
  first_order: LensFirstOrder;
  configuration?: number;
}

/** First-order data of one configuration. */
export interface LensConfigurationSummary {
  configuration: number;
  name: string;
  first_order: LensFirstOrder;
}

export interface LensOptimizeResult extends LensResolveResult {
  variables: Record<string, number>;
  merit_before: number;
  merit_after: number;
  rms_spot_before: number | null; // m, or waves for a wavefront merit
  rms_spot_after: number | null;
  image_kind?: "transverse" | "wavefront";
  merit_report?: MeritReport;
  merit_report_before?: MeritReport;
  evaluations: number;
  iterations?: number;
  constraints?: LensConstraintStatus[];
  history?: LensOptimizeHistory[];
  success: boolean;
  message: string;
}

/** A model-glass replacement chosen by glass snapping. */
export interface GlassSubstitution {
  surface: number;
  model: string;
  glass: string;
}

// Fast tolerancing (mirrors optics/tolerancing.py)

export type ToleranceKind =
  | "DLF"
  | "DLR"
  | "DLT"
  | "DLN"
  | "DLV"
  | "DSX"
  | "DSY"
  | "TRX"
  | "TRY"
  | "DLX"
  | "DLY"
  | "BTX"
  | "BTY"
  | "DFA"
  | "DFS";

/** Tolerances that move a group of surfaces (an element). */
export const ELEMENT_TOLERANCES: ToleranceKind[] = ["DLX", "DLY", "BTX", "BTY"];

export type ToleranceDistribution = "uniform" | "gaussian" | "end_point";

/** One tolerance: the parameter may be in error by up to +-limit. */
export interface LensTolerance {
  kind: ToleranceKind;
  surface: number;
  last_surface?: number | null;
  /** fringes (DLF, DFA, DFS), m (DLR, DLT, decenters), rad (tilts), index,
   * Abbe */
  limit: number;
  distribution?: ToleranceDistribution;
  test_wavelength?: number;
  test_diameter?: number | null;
  /** Of a DFA (rad): the direction, from x toward y, where the surface is
   * highest. Without one it is random. */
  orientation?: number | null;
}

export interface LensCompensator {
  kind: "back_focus" | "thickness" | "decenter" | "tilt" | "image_tilt";
  surface?: number | null;
  /** decenter, tilt: the last surface that moves with the first. */
  last_surface?: number | null;
  /** decenter, tilt, image_tilt: along or about one axis (default: both). */
  axis?: "x" | "y" | null;
  limit?: number | null; // m, or rad for tilts
  /** Set anew at each zoom position toleranced, not once for all. */
  per_position?: boolean;
}

/**
 * What tolerancing measures (mirrors optics/tolerance_metric.py): a target at
 * one field, or its average or worst value over the field table, and the
 * limits (SI units) a build must keep to pass. With `configuration` only that
 * one of the zoom positions toleranced together is measured.
 */
export interface ToleranceMetric extends LensTarget {
  over_fields?: "average" | "worst" | null;
  minimum?: number | null;
  maximum?: number | null;
}

/** Without a direction ("nominal") every departure from the nominal value
 * is a loss. */
export type BetterDirection = "larger" | "smaller" | "nominal";

/** Why builds have no value. */
export interface BuildFailure {
  reason: string;
  builds: number;
}

export interface ToleranceSensitivity {
  tolerance: string;
  kind: ToleranceKind;
  surface: number;
  last_surface: number | null;
  limit: number;
  plus: number; // the metric at +limit
  minus: number;
  change_plus: number;
  change_minus: number;
  /** How much worse the metric gets at the worse limit (< 0: better). */
  loss: number;
  /** Of a DFA: the direction the row is of (rad, from x toward y). It is the
   * one that harms most, unless the tolerance has its own. */
  orientation?: number;
  /** Compensators that are at their limit at one of these two. */
  at_limit?: string[];
  /** Of several zoom positions: the one it harms most, whose numbers these are. */
  configuration?: number;
}

/** What a share of the builds reaches, keyed "50.0", "84.13", "97.72",
 * "99.87": a value they do at least as well as, or without a direction their
 * largest departure from the nominal value. */
export type TolerancePercentiles = Record<string, number>;

/**
 * One zoom position, or the lens as a whole over several (`positions`): as
 * good as its worst position, and passing only where all do. Without a
 * direction its value is the largest departure from nominal of any position.
 */
export interface LensToleranceResult {
  metric: ToleranceMetric;
  better: BetterDirection;
  /** SI unit of the metric's values; "" for a number. */
  units: string;
  nominal: number;
  /** Entries of the field table measured (from 0), and the values there (of
   * one position, as predicted_fields and vignetting). */
  fields?: number[];
  nominal_fields?: number[];
  /** Zoom positions toleranced together (from 0), and the result of each one
   * that is measured. */
  configurations?: number[];
  positions?: LensToleranceResult[];
  /** Which position this is, as one of `positions`. */
  configuration?: number;
  name?: string;
  sensitivities: ToleranceSensitivity[];
  rss_increase: number;
  predicted: {
    mean: number;
    std: number;
    percentiles: TolerancePercentiles;
    /** Values that a share of the builds reaches: from the best one, or
     * without a direction from the smallest. */
    cumulative: { probability: number[]; values: number[] };
    /** Share of builds within the metric's limits (null: it has none). */
    yield: number | null;
  };
  /** The estimate against builds traced exactly (null: not compared). */
  check: {
    builds: number;
    failed: number;
    failures: BuildFailure[];
    mean_difference: number | null;
    rms_difference: number | null;
    /** The RMS difference as a share of the spread of the builds. */
    relative_difference: number | null;
    poor: boolean;
  } | null;
  predicted_fields?: TolerancePercentiles[];
  compensators: {
    compensator: string;
    /** Of several zoom positions: where it is set (null: once for all). */
    configuration?: number | null;
    nominal?: number; // the nominal lens's own refocus (m)
    mean: number;
    std: number;
    max_abs: number;
    max_change?: number; // largest change from nominal over the builds
    /** "m", or "rad" for a tilt; left out by an older engine (m). */
    units?: string;
    limit?: number | null;
    typical_change?: number; // RMS change from nominal over the builds
    /** Share of the builds in which it reaches its limit. */
    at_limit?: number;
    /** Others that do the same to this lens: they share what there is to do. */
    same_as?: string[];
    /** It does nothing to this lens, and stays where it is. */
    idle?: boolean;
  }[];
  trials: number;
  /** Vignetting factors [vux, vlx, vuy, vly] of the pupil used, per field. */
  vignetting?: [number, number, number, number][];
  /** Fields (from 1) analysed on the part of the pupil the lens passes. */
  reduced_fields?: number[];
  /** Fields added on the other sides of the axis: their numbers (from 0) after
   * those listed, and of which listed one each is an image. */
  added_fields?: { field: number; x: number; y: number; of: number }[];
  /** Tolerances whose joint effect with the others is not in the estimate. */
  without_cross_terms?: string[];
  inverse_limits?: {
    tolerance: string;
    limit: number;
    analysed_limit: number;
    extrapolated: boolean;
    configuration?: number;
  }[];
}

export interface LensMonteCarloResult {
  /** Builds with a value, and without: those do not pass. */
  trials: number;
  failed_trials: number;
  failures: BuildFailure[];
  values: number[];
  /** Of all builds, with its 95 % confidence interval. */
  yield: number | null;
  yield_range: [number, number] | null;
  mean: number;
  std: number;
  percentiles: TolerancePercentiles;
  /** Of several zoom positions: the same builds at each. */
  positions?: LensMonteCarloResult[];
  configuration?: number;
  name?: string;
}
