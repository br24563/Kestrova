/**
 * API client for the Kestrova backend.
 *
 * This module provides functions to communicate with the FastAPI backend.
 * The backend runs on http://localhost:8000 by default.
 * The Vite dev server proxies /api requests to the backend.
 */

import type {
  OpticalSystem,
  RayTraceResult,
  AnalysisResult,
  SystemResponse,
  TraceRequest,
  AnalyzeRequest,
  ChromaticAberrationResult,
  DiffractionResult,
  SeidelResult,
  LensData,
  LensResolveResult,
  LensConfigurationSummary,
  LensFirstOrder,
  MeritReport,
  PythonTarget,
  PythonTargetStatus,
  LensOptimizeResult,
  LensConstraintStatus,
  GlassSubstitution,
  LensTolerance,
  LensCompensator,
  LensToleranceResult,
  LensMonteCarloResult,
  ToleranceMetric,
} from "./types";

// Persistence types
export interface SystemMetadata {
  id: number;
  name: string;
  created_at: string;
  updated_at: string;
}

export interface SavedSystemResponse {
  id: number;
  name: string;
  system_json: string;
  /** The saved lens (null for a project saved without one). */
  lens_json?: string | null;
  created_at: string;
  updated_at: string;
}

// AI assistant commands on the lens (backend/ai/lens_commands.py).
// Surfaces are numbered from 0; lengths in metres, angles in radians.
export type AICommand =
  | {
      action: "set_parameter";
      surface: number;
      parameter: string;
      value: number;
    }
  | { action: "set_material"; surface: number; material: string | null }
  | { action: "set_axis"; surface: number; axis: "return" | "bend" }
  | {
      action: "insert_surface";
      index: number;
      radius?: number;
      thickness?: number;
      material?: string | null;
    }
  | { action: "delete_surface"; surface: number }
  | { action: "vary"; surface: number; parameter: string; on?: boolean }
  | {
      action: "set_system";
      object_distance?: number | null;
      object_at_infinity?: boolean;
      object_height?: number | null;
      field_angle?: number | null;
      entrance_pupil_diameter?: number | null;
      image_f_number?: number | null;
      working_f_number?: number | null;
      image_na?: number | null;
      object_na?: number | null;
      wavelengths?: number[] | null;
    }
  | { action: "analyze" }
  | { action: "footprint"; surface: number }
  | {
      action: "optimize";
      variables?: { surface: number; parameter: string }[];
      constraints?: { kind: string; target: number }[];
      max_iterations?: number;
    }
  | { action: "explain" }
  | { action: "diagnose" }
  | {
      action: "design";
      magnification?: number | null;
      wavelength?: number | null;
      aperture_diameter?: number | null;
    };

export interface AIInterpretResponse {
  commands: AICommand[];
  message: string;
}

/** The lens after a command, resolved, with its component system. */
export interface AICommandResponse {
  lens: LensData;
  system: OpticalSystem;
  changed: boolean;
  warnings: string[];
  result: Record<string, unknown> | null;
  message: string;
}

export interface AIProviderInfo {
  use_ollama: boolean;
  model: string;
  ollama_url: string;
}

const API_BASE = "/api";

/**
 * The reason a request failed: the backend's `detail` message when it sent
 * one (e.g. "Image space is afocal ..."), otherwise the HTTP status text.
 */
async function errorDetail(response: Response): Promise<string> {
  try {
    const body = await response.clone().json();
    if (body && typeof body.detail === "string") {
      return Array.isArray(body.errors) && body.errors.length
        ? `${body.detail}: ${body.errors.join("; ")}`
        : body.detail;
    }
  } catch {
    // not JSON; fall through
  }
  return response.statusText;
}

/**
 * Fetch the default two-lens optical system from the backend.
 */
export async function getDefaultSystem(): Promise<SystemResponse> {
  const response = await fetch(`${API_BASE}/system/default`);
  if (!response.ok) {
    throw new Error(
      `Failed to fetch default system: ${await errorDetail(response)}`,
    );
  }
  return response.json();
}

/**
 * Trace rays through an optical system.
 *
 * @param system - The optical system to trace
 * @param numRays - Number of rays to trace (optional)
 * @param apertureFraction - Fraction of aperture to use (optional)
 * @returns Ray trace results including ray paths and image information
 */
export async function traceRays(
  system: OpticalSystem,
  numRays?: number,
  apertureFraction?: number,
): Promise<RayTraceResult> {
  const request: TraceRequest = { system };
  if (numRays !== undefined) request.num_rays = numRays;
  if (apertureFraction !== undefined)
    request.aperture_fraction = apertureFraction;

  const response = await fetch(`${API_BASE}/trace`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    throw new Error(`Failed to trace rays: ${await errorDetail(response)}`);
  }
  return response.json();
}

/**
 * Analyze an optical system.
 *
 * @param system - The optical system to analyze
 * @param numRays - Number of rays to trace for spot diagram (optional)
 * @param apertureFraction - Fraction of aperture to use (optional)
 * @returns Analysis results including focal length, magnification, etc.
 */
export async function analyzeSystem(
  system: OpticalSystem,
  numRays?: number,
  apertureFraction?: number,
): Promise<AnalysisResult> {
  const request: AnalyzeRequest = { system };
  if (numRays !== undefined) request.num_rays = numRays;
  if (apertureFraction !== undefined)
    request.aperture_fraction = apertureFraction;

  const response = await fetch(`${API_BASE}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    throw new Error(`Failed to analyze system: ${await errorDetail(response)}`);
  }
  return response.json();
}

/**
 * Validate an optical system.
 *
 * @param system - The optical system to validate
 * @returns The system and a list of validation warnings
 */
export async function validateSystem(
  system: OpticalSystem,
): Promise<SystemResponse> {
  const response = await fetch(`${API_BASE}/validate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(system),
  });

  if (!response.ok) {
    throw new Error(
      `Failed to validate system: ${await errorDetail(response)}`,
    );
  }
  return response.json();
}

/**
 * List all saved optical system projects.
 */
export async function listSystems(): Promise<SystemMetadata[]> {
  const response = await fetch(`${API_BASE}/systems`);
  if (!response.ok) {
    throw new Error(`Failed to list systems: ${await errorDetail(response)}`);
  }
  return response.json();
}

/**
 * Save a project to the database: the system the analyses run on and the
 * lens in the editor (with its variables, solves, pickups, constraints and
 * merit function), when there is one.
 */
export async function saveSystem(
  name: string,
  system: OpticalSystem,
  lens: LensData | null = null,
): Promise<SystemMetadata> {
  const response = await fetch(`${API_BASE}/systems`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(lens ? { name, system, lens } : { name, system }),
  });
  if (!response.ok) {
    throw new Error(`Failed to save system: ${await errorDetail(response)}`);
  }
  return response.json();
}

/**
 * Load a saved optical system project by id.
 */
export async function loadSystem(id: number): Promise<SavedSystemResponse> {
  const response = await fetch(`${API_BASE}/systems/${id}`);
  if (!response.ok) {
    throw new Error(`Failed to load system: ${await errorDetail(response)}`);
  }
  return response.json();
}

/**
 * Delete a saved optical system project by id.
 */
export async function deleteSystem(id: number): Promise<void> {
  const response = await fetch(`${API_BASE}/systems/${id}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error(`Failed to delete system: ${await errorDetail(response)}`);
  }
}

/**
 * Analyze chromatic aberration of an optical system.
 *
 * @param system - The optical system to analyze
 * @param wavelengths - Optional list of wavelengths in meters
 * @returns Chromatic aberration result (LCA, TCA, per-wavelength positions/heights)
 */
export async function analyzeAberration(
  system: OpticalSystem,
  wavelengths?: number[],
): Promise<ChromaticAberrationResult> {
  const response = await fetch(`${API_BASE}/analyze/aberration`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ system, wavelengths }),
  });
  if (!response.ok) {
    throw new Error(
      `Failed to analyze aberration: ${await errorDetail(response)}`,
    );
  }
  return response.json();
}

/**
 * Get the current AI interpreter provider configuration.
 *
 * @returns Whether Ollama is enabled, the model, and the Ollama URL
 */
export async function getAIProvider(): Promise<AIProviderInfo> {
  const response = await fetch(`${API_BASE}/ai/provider`);
  if (!response.ok) {
    throw new Error(
      `Failed to get AI provider: ${await errorDetail(response)}`,
    );
  }
  return response.json();
}

/**
 * Interpret a natural-language prompt into commands on the lens.
 *
 * @param lens - The lens in the editor (for surface numbers and labels)
 * @param prompt - The user's natural-language request
 * @returns The interpreted commands and a message
 */
export async function interpretPrompt(
  lens: LensData,
  prompt: string,
): Promise<AIInterpretResponse> {
  const response = await fetch(`${API_BASE}/ai/interpret`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lens, prompt }),
  });
  if (!response.ok) {
    throw new Error(
      `Failed to interpret prompt: ${await errorDetail(response)}`,
    );
  }
  return response.json();
}

/**
 * Execute an AI assistant command on the lens.
 *
 * @param lens - The lens to apply the command to
 * @param command - The structured command
 * @returns The resolved lens, its system, warnings and any result
 */
export async function executeAICommand(
  lens: LensData,
  command: AICommand,
): Promise<AICommandResponse> {
  const response = await fetch(`${API_BASE}/ai/command`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lens, command }),
  });
  if (!response.ok) {
    throw new Error(
      `Failed to execute AI command: ${await errorDetail(response)}`,
    );
  }
  return response.json();
}

/**
 * Run diffraction analysis (PSF, MTF, OTF, Airy disk) on an optical system.
 *
 * @param system - The optical system to analyze
 * @returns Diffraction analysis results
 */
export async function analyzeDiffraction(
  system: OpticalSystem,
): Promise<DiffractionResult> {
  const request: AnalyzeRequest = { system };
  const response = await fetch(`${API_BASE}/analyze/diffraction`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  if (!response.ok) {
    throw new Error(
      `Failed to analyze diffraction: ${await errorDetail(response)}`,
    );
  }
  return response.json();
}

/**
 * Run Seidel (third-order) monochromatic aberration analysis.
 *
 * @param system - The optical system to analyze
 * @returns Seidel aberration results
 */
export async function analyzeSeidel(
  system: OpticalSystem,
): Promise<SeidelResult> {
  const request: AnalyzeRequest = { system };
  const response = await fetch(`${API_BASE}/analyze/seidel`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  if (!response.ok) {
    throw new Error(
      `Failed to analyze Seidel aberrations: ${await errorDetail(response)}`,
    );
  }
  return response.json();
}

export interface PresetInfo {
  id: string;
  name: string;
  description: string;
  category: string;
}

export interface PresetResponse {
  id: string;
  name: string;
  description: string;
  category: string;
  system: OpticalSystem;
  warnings: string[];
}

/**
 * Get a list of available preset optical systems.
 *
 * @returns List of preset metadata (id, name, description, category)
 */
export async function getPresets(): Promise<PresetInfo[]> {
  const response = await fetch(`${API_BASE}/presets`);
  if (!response.ok) {
    throw new Error(`Failed to get presets: ${await errorDetail(response)}`);
  }
  return response.json();
}

/**
 * Get a specific preset optical system by ID.
 *
 * @param presetId - The ID of the preset to load
 * @returns The preset with full system data
 */
export async function getPreset(presetId: string): Promise<PresetResponse> {
  const response = await fetch(`${API_BASE}/presets/${presetId}`);
  if (!response.ok) {
    throw new Error(`Failed to get preset: ${await errorDetail(response)}`);
  }
  return response.json();
}

/**
 * Health check - verify the backend is running.
 *
 * @returns Health status and available features
 */
export async function healthCheck(): Promise<{
  status: string;
  version: string;
  features: Record<string, boolean>;
}> {
  const response = await fetch(`${API_BASE}/health`);
  if (!response.ok) {
    throw new Error(`Health check failed: ${await errorDetail(response)}`);
  }
  return response.json();
}

/** POST JSON to the backend, surfacing FastAPI's error detail on failure. */
async function postJson<T>(
  path: string,
  body: unknown,
  what: string,
): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    throw new Error(`Failed to ${what}: ${await errorDetail(response)}`);
  }
  return response.json();
}

/** The full field that field fractions refer to. */
export interface FieldExtent {
  field_max: number; // degrees for an object at infinity, else meters
  field_unit: "deg" | "m";
}

/** What distortion is measured against: from a largest field of 90 degrees
 * f tan(theta) has no value, and f theta takes its place. */
export type DistortionReference = "paraxial" | "f_theta";

/** Real-ray transverse ray fans (meters, null = vignetted). */
export interface RayFanResult extends FieldExtent {
  pupil_x: number[];
  transverse_t: (number | null)[];
  transverse_s: (number | null)[];
  transverse_s_y: (number | null)[];
  chief_ray_height: number;
  paraxial_image_height: number;
  field_fraction: number;
}

export async function analyzeRayFan(
  system: OpticalSystem,
  fieldFraction: number,
  numRays: number = 21,
): Promise<RayFanResult> {
  return postJson(
    "/analyze/ray-fan",
    { system, field_fraction: fieldFraction, num_rays: numRays },
    "compute ray fan",
  );
}

/** OPD cuts along the pupil axes (meters, null = vignetted). */
export interface OPDFanResult extends FieldExtent {
  pupil: number[];
  opd_t: (number | null)[];
  opd_s: (number | null)[];
  opd_rms: number;
  opd_peak_to_valley: number;
  strehl_ratio: number;
  wavelength: number;
  field_fraction: number;
}

export async function analyzeOPDFan(
  system: OpticalSystem,
  fieldFraction: number,
  numRays: number = 41,
): Promise<OPDFanResult> {
  return postJson(
    "/analyze/opd-fan",
    { system, field_fraction: fieldFraction, num_rays: numRays },
    "compute OPD",
  );
}

/** Real-ray field curves; foci relative to the paraxial image (meters). */
export interface FieldCurvesResult extends FieldExtent {
  field_fractions: number[];
  tangential_focus: number[];
  sagittal_focus: number[];
  astigmatism: number[];
  medial_focus: number[];
  petzval: (number | null)[];
  distortion: number[]; // fraction of the ideal image height
  distortion_reference: DistortionReference;
}

export async function analyzeFieldCurves(
  system: OpticalSystem,
  numFields: number = 11,
): Promise<FieldCurvesResult> {
  return postJson(
    "/analyze/field-curves",
    { system, num_fields: numFields },
    "compute field curves",
  );
}

/** Chromatic aberration at the given wavelengths (meters), with backend errors. */
export async function analyzeChromatic(
  system: OpticalSystem,
  wavelengths: number[],
): Promise<ChromaticAberrationResult> {
  return postJson(
    "/analyze/aberration",
    { system, wavelengths },
    "analyze chromatic aberration",
  );
}

// ---------------------------------------------------------------------------
// Lens data (surface-by-surface prescription)
// ---------------------------------------------------------------------------

/** The surface-by-surface prescription of a component-based system. */
export async function lensFromSystem(
  system: OpticalSystem,
): Promise<{ lens: LensData }> {
  return postJson(
    "/lens/from-system",
    { system },
    "convert system to lens data",
  );
}

/**
 * Apply pickups and solves and fill automatic semi-diameters; returns the
 * resolved lens, its component-based system and first-order properties.
 */
export async function resolveLens(
  lens: LensData,
  configuration: number = 0,
): Promise<LensResolveResult> {
  return postJson(
    "/lens/resolve",
    { lens, configuration },
    "resolve lens data",
  );
}

/** The merit function term by term in every configuration. */
export async function lensMerit(lens: LensData): Promise<MeritReport> {
  return postJson("/lens/merit", { lens }, "evaluate the merit function");
}

/** Whether the user has approved each Python target's code on this computer. */
export async function pythonTargetStatus(
  targets: PythonTarget[],
): Promise<{ targets: PythonTargetStatus[] }> {
  return postJson(
    "/python-targets/status",
    { targets },
    "check the Python targets",
  );
}

/** Let exactly this code run. Only for the user's click beside the code. */
export async function approvePythonTarget(
  target: PythonTarget,
): Promise<PythonTargetStatus> {
  return postJson(
    "/python-targets/approve",
    target,
    `approve "${target.name}"`,
  );
}

/** Take back the approval of this code. */
export async function withdrawPythonTarget(
  target: PythonTarget,
): Promise<PythonTargetStatus> {
  return postJson(
    "/python-targets/withdraw",
    target,
    `withdraw the approval of "${target.name}"`,
  );
}

/** First-order data of every configuration of the lens. */
export async function lensConfigurations(
  lens: LensData,
): Promise<{ configurations: LensConfigurationSummary[] }> {
  return postJson(
    "/lens/configurations",
    { lens },
    "compare the configurations",
  );
}

/**
 * Damped least squares over the lens variables. Bounds are keyed
 * "<surface index>.<parameter>" (meters).
 */
export async function optimizeLens(
  lens: LensData,
  bounds: Record<string, [number, number]> = {},
  maxEvaluations: number = 300,
  configuration: number = 0,
): Promise<LensOptimizeResult> {
  return postJson(
    "/lens/optimize",
    { lens, bounds, max_evaluations: maxEvaluations, configuration },
    "optimize lens data",
  );
}

/** Each constraint of the lens with its current value. */
export async function evaluateLensConstraints(
  lens: LensData,
): Promise<{ constraints: LensConstraintStatus[] }> {
  return postJson("/lens/constraints", { lens }, "evaluate lens constraints");
}

/** Replace every model glass by the nearest catalog glass. */
export async function snapLensGlasses(
  lens: LensData,
  vendors: string[] | null = null,
): Promise<{ lens: LensData; substitutions: GlassSubstitution[] }> {
  return postJson(
    "/lens/snap-glasses",
    { lens, vendors },
    "snap model glasses to catalog glasses",
  );
}

/** A starting tolerance set for every element (edit before use), with
 * irregularities (fringes) only where asked for. */
export async function lensToleranceDefaults(
  lens: LensData,
  configuration: number = 0,
  figure: { irregularity?: number; symmetric_irregularity?: number } = {},
): Promise<{ tolerances: LensTolerance[] }> {
  return postJson(
    "/lens/tolerance/defaults",
    { lens, configuration, ...figure },
    "build default tolerances",
  );
}

/** Fast tolerancing: sensitivities and the predicted distribution of a metric
 * (default: the RMS wavefront error over the field). */
export async function toleranceLens(
  lens: LensData,
  tolerances: LensTolerance[] | null,
  compensators: LensCompensator[] | null,
  options: {
    trials?: number;
    rssBudget?: number | null;
    configuration?: number;
    /** Zoom positions with the same errors (null = `configuration` alone). */
    configurations?: "all" | number[] | null;
    metric?: ToleranceMetric | null;
  } = {},
): Promise<LensToleranceResult> {
  return postJson(
    "/lens/tolerance",
    {
      lens,
      tolerances,
      compensators,
      trials: options.trials ?? 20000,
      rss_budget: options.rssBudget ?? null,
      configuration: options.configuration ?? 0,
      configurations: options.configurations ?? null,
      metric: options.metric ?? null,
    },
    "run tolerance analysis",
  );
}

/** Exact Monte Carlo (each trial traced and refocused) to check the prediction. */
export async function monteCarloLens(
  lens: LensData,
  tolerances: LensTolerance[] | null,
  compensators: LensCompensator[] | null,
  trials: number = 50,
  configuration: number = 0,
  metric: ToleranceMetric | null = null,
  configurations: "all" | number[] | null = null,
): Promise<LensMonteCarloResult> {
  return postJson(
    "/lens/tolerance/monte-carlo",
    {
      lens,
      tolerances,
      compensators,
      trials,
      configuration,
      configurations,
      metric,
    },
    "run Monte Carlo tolerance check",
  );
}

// ---------------------------------------------------------------------------
// Diffraction MTF (wavelength-weighted, over the field table)
// ---------------------------------------------------------------------------

/**
 * FFT autocorrelation of the sampled pupil, Hopkins direct integration, or
 * whichever suits the field. Results name the one that ran.
 */
export type MtfMethod = "auto" | "fft" | "hopkins";

export interface MtfCurves {
  field: number;
  method: MtfMethod;
  frequency_cyc_per_mm: number[];
  tangential: number[];
  sagittal: number[];
  diffraction_limit: number[];
  cutoff_cyc_per_mm: number;
  /** False: the wavefront is too steep for the method to be accurate. */
  resolved?: boolean;
}

export interface ThroughFocusMtf {
  field: number;
  method: MtfMethod;
  frequency_cyc_per_mm: number;
  defocus_mm: number[];
  tangential: number[];
  sagittal: number[];
  best_focus_mm: { tangential: number; sagittal: number; mean: number };
  half_peak_range_mm: number;
  /** The peak is at an end of the scan: it may lie beyond. */
  peak_at_scan_edge?: boolean;
}

export interface MtfVsField {
  method: MtfMethod;
  field_fraction: number[];
  frequencies_cyc_per_mm: number[];
  tangential: number[][]; // one row per frequency
  sagittal: number[][];
}

export async function analyzeMtf(
  system: OpticalSystem,
  field: number,
  method: MtfMethod,
): Promise<MtfCurves> {
  return postJson("/analyze/mtf", { system, field, method }, "compute the MTF");
}

export async function analyzeThroughFocusMtf(
  system: OpticalSystem,
  frequencyMm: number,
  field: number,
  method: MtfMethod,
): Promise<ThroughFocusMtf> {
  return postJson(
    "/analyze/through-focus-mtf",
    { system, frequency_mm: frequencyMm, field, method },
    "compute the through-focus MTF",
  );
}

export async function analyzeMtfVsField(
  system: OpticalSystem,
  frequenciesMm: number[],
  method: MtfMethod,
): Promise<MtfVsField> {
  return postJson(
    "/analyze/mtf-vs-field",
    { system, frequencies_mm: frequenciesMm, method },
    "compute the MTF across the field",
  );
}

/** What every Huygens result says about its accuracy. */
export interface HuygensQuality {
  /** Estimate of the largest error (of the MTF, or of the PSF over its peak). */
  error: number;
  resolved: boolean;
  /** In words: what limits the result. */
  warnings: string[];
  rays: number;
  /** Angle of the chief ray to the image surface's normal. */
  incidence_deg: number;
}

export interface HuygensMtf
  extends Omit<MtfCurves, "method" | "resolved">, HuygensQuality {
  method: "huygens";
  /** How far the MTF calculated from the pupil lies from this one. */
  pupil_method: {
    method: MtfMethod;
    resolved: boolean;
    largest_difference: number;
  } | null;
}

/** ``imageRadiusMm``: radius of a curved image surface, null for a flat one. */
export async function analyzeHuygensMtf(
  system: OpticalSystem,
  field: number,
  imageRadiusMm: number | null,
): Promise<HuygensMtf> {
  return postJson(
    "/analyze/huygens-mtf",
    { system, field, image_radius_mm: imageRadiusMm },
    "compute the Huygens MTF",
  );
}

// ---------------------------------------------------------------------------
// PSF, encircled energy and field plots
// ---------------------------------------------------------------------------

export interface FieldPsf {
  field: number;
  axis_mm: number[];
  psf: number[][]; // peak = 1
  centroid_mm: [number, number];
  radius_mm: number[];
  encircled: number[];
  ensquared: number[];
  diffraction_limited_encircled: number[];
  radius_80_mm: number | null;
  airy_radius_mm: number;
  /** Null where the wavelength's chief ray cannot be traced. */
  strehl: { wavelength: number; strehl: number | null }[];
  energy_total?: number;
  window_mm?: number;
  /** The PSF is wider than the diffraction calculation's window. */
  exceeds_window?: boolean;
}

export interface FieldPlots {
  field_fractions: number[];
  field_angle_deg: number[] | null;
  distortion: number[];
  distortion_reference: DistortionReference;
  ftheta_distortion: number[] | null;
  reference_wavelength: number;
  lateral_colour_mm: { wavelength: number; offset_mm: number[] }[];
  relative_illumination: number[];
  cos4: number[];
}

export async function analyzePsf(
  system: OpticalSystem,
  field: number,
): Promise<FieldPsf> {
  return postJson("/analyze/psf", { system, field }, "compute the PSF");
}

export interface HuygensPsf extends FieldPsf, HuygensQuality {
  /** Highest value in the view against that of the same rays in step. */
  peak_strehl: number;
}

export async function analyzeHuygensPsf(
  system: OpticalSystem,
  field: number,
  imageRadiusMm: number | null,
): Promise<HuygensPsf> {
  return postJson(
    "/analyze/huygens-psf",
    { system, field, image_radius_mm: imageRadiusMm },
    "compute the Huygens PSF",
  );
}

type Directions<T> = { tangential: T; sagittal: T };

/** Line and edge spread of one field (positions from the chief ray). */
export interface LineSpread {
  field: number;
  method: "hopkins" | "fft" | "geometric";
  position_mm: number[];
  tangential: number[]; // 1/mm, unit area
  sagittal: number[];
  diffraction_limit: number[];
  edge: Directions<number[]>;
  fwhm_mm: Directions<number | null>;
  peak_ratio: Directions<number>;
  cutoff_cyc_per_mm: number;
  /** False: too aberrated for diffraction, so the spreads are those of rays. */
  resolved: boolean;
}

export async function analyzeLineSpread(
  system: OpticalSystem,
  field: number,
): Promise<LineSpread> {
  return postJson(
    "/analyze/line-spread",
    { system, field },
    "compute the line spread",
  );
}

/** The ideal image: h' = f tan(theta) (or m h), or radially h' = f theta. */
export type GridReference = "paraxial" | "f_theta";

/** Image of a square grid of field points, row by row from the lower left. */
export interface DistortionGridResult {
  points: number;
  reference: GridReference;
  wavelength: number;
  ideal_mm: [number, number][];
  real_mm: ([number, number] | null)[]; // null: cannot be traced
  distortion: (number | null)[];
  blocked: boolean[];
  max_distortion: number | null;
  max_distortion_at_mm: [number, number] | null;
  max_relative_displacement: number | null;
  max_displacement_mm: number | null;
  failed_count: number;
  blocked_count: number;
}

export async function analyzeDistortionGrid(
  system: OpticalSystem,
  reference: GridReference = "paraxial",
  points: number = 11,
): Promise<DistortionGridResult> {
  return postJson(
    "/analyze/distortion-grid",
    { system, reference, points },
    "compute the distortion grid",
  );
}

export type RayFate =
  | "passed"
  | "blocked_here"
  | "blocked_before"
  | "blocked_after"
  | "failed_before"
  | "failed_after";

/** One field and wavelength on a surface (m, in the surface's coordinates). */
export interface FootprintBeam {
  field: number;
  wavelength: number;
  rays: number;
  x: (number | null)[];
  y: (number | null)[];
  status: RayFate[];
  outline: ([number, number] | null)[];
  chief: [number, number] | null;
  chief_status: RayFate;
  max_radius: number | null;
  pupil_fraction: number;
  arrived_fraction: number;
  passed_fraction: number;
  lost: {
    surface: number | null;
    reason: "aperture" | "fails";
    rays: number;
  }[];
}

export interface Footprint {
  surface: number;
  surface_name: string;
  configuration: number;
  clear_aperture: {
    shape: "circular" | "rectangular" | "elliptical";
    semi_diameter: number | null;
    half_x: number | null;
    half_y: number | null;
    obscuration: number | null;
    automatic: boolean;
  } | null;
  max_radius: number | null;
  beams: FootprintBeam[];
}

/** Where the beams meet a surface; number `surfaces.length` is the image. */
export async function lensFootprint(
  lens: LensData,
  surface: number,
  options: {
    configuration?: number;
    wavelengths?: number[] | null;
    rings?: number;
  } = {},
): Promise<Footprint> {
  return postJson(
    "/lens/footprint",
    {
      lens,
      surface,
      configuration: options.configuration ?? 0,
      wavelengths: options.wavelengths ?? null,
      rings: options.rings ?? 6,
    },
    "compute the footprints",
  );
}

export async function analyzeFieldPlots(
  system: OpticalSystem,
  points: number = 11,
): Promise<FieldPlots> {
  return postJson(
    "/analyze/field-plots",
    { system, points },
    "compute the field plots",
  );
}

// ---------------------------------------------------------------------------
// Lens files (Code V .seq, Zemax .zmx)
// ---------------------------------------------------------------------------

export type LensFileFormat = "seq" | "zmx" | "step" | "igs";

/** Read a Code V or Zemax lens file; warnings list what was not carried over. */
export async function importLensFile(
  file: File,
): Promise<{ lens: LensData; warnings: string[] }> {
  const form = new FormData();
  form.append("file", file);
  const response = await fetch(`${API_BASE}/lens/import`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    throw new Error(
      `Failed to open the lens file: ${await errorDetail(response)}`,
    );
  }
  return response.json();
}

/** One of the user's imported glass catalogs. */
export interface GlassCatalog {
  name: string;
  glasses: {
    name: string;
    /** The self-contained material name a lens stores. */
    material: string;
    nd: number | null;
    vd: number | null;
    range_um: [number, number] | null;
    /** Kestrova has a glass of this name, which the bare name means. */
    built_in: boolean;
  }[];
}

export async function getGlassCatalogs(): Promise<GlassCatalog[]> {
  const response = await fetch(`${API_BASE}/glass-catalogs`);
  if (!response.ok) {
    throw new Error(
      `Failed to list the glass catalogs: ${await errorDetail(response)}`,
    );
  }
  return (await response.json()).catalogs;
}

/** Import an AGF catalog; warnings list the glasses that were left out. */
export async function importGlassCatalog(
  file: File,
): Promise<GlassCatalog & { warnings: string[] }> {
  const form = new FormData();
  form.append("file", file);
  const response = await fetch(`${API_BASE}/glass-catalogs`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    throw new Error(
      `Failed to import the glass catalog: ${await errorDetail(response)}`,
    );
  }
  return response.json();
}

export async function removeGlassCatalog(name: string): Promise<void> {
  const response = await fetch(
    `${API_BASE}/glass-catalogs/${encodeURIComponent(name)}`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    throw new Error(
      `Failed to remove the glass catalog: ${await errorDetail(response)}`,
    );
  }
}

/** A Code V or Zemax lens file, or the elements as STEP / IGES CAD. */
export async function exportLensFile(
  lens: LensData,
  format: LensFileFormat,
): Promise<{ filename: string; content: string; warnings: string[] }> {
  return postJson(
    "/lens/export",
    { lens, format },
    {
      seq: "write the Code V file",
      zmx: "write the Zemax file",
      step: "write the STEP file",
      igs: "write the IGES file",
    }[format],
  );
}

/** A published reference lens offered as a sample (no prescription). */
export interface LensSample {
  id: string;
  name: string;
  description: string;
  citation: string;
  url: string;
  notes: string;
}

/** The reference lenses the engine is validated against. */
export async function listLensSamples(): Promise<LensSample[]> {
  const response = await fetch(`${API_BASE}/lens/samples`);
  if (!response.ok) {
    throw new Error(
      `Failed to list the sample lenses: ${await errorDetail(response)}`,
    );
  }
  return response.json();
}

/** One reference lens with its prescription. */
export async function getLensSample(
  id: string,
): Promise<LensSample & { lens: LensData }> {
  const response = await fetch(
    `${API_BASE}/lens/samples/${encodeURIComponent(id)}`,
  );
  if (!response.ok) {
    throw new Error(
      `Failed to open the sample lens: ${await errorDetail(response)}`,
    );
  }
  return response.json();
}

/** One design found by the global search. */
export interface GlobalSolution {
  lens: LensData;
  merit: number;
  variables: Record<string, number>;
  start: number; // 0 = the lens as given
  first_order: LensFirstOrder;
}

export interface GlobalSearchResult {
  solutions: GlobalSolution[];
  starts: number;
  feasible: number;
  distinct: number;
  evaluations: number;
}

/** Local optimizations from many starts; the distinct feasible designs, best first. */
export async function globalOptimizeLens(
  lens: LensData,
  options: {
    starts?: number;
    maxEvaluations?: number;
    workers?: number;
    keep?: number;
  } = {},
): Promise<GlobalSearchResult> {
  return postJson(
    "/lens/global-optimize",
    {
      lens,
      starts: options.starts ?? 16,
      max_evaluations: options.maxEvaluations ?? 200,
      workers: options.workers ?? 1,
      keep: options.keep ?? 5,
    },
    "run the global search",
  );
}

export interface GlassSubstitutionResult extends LensResolveResult {
  merit_before: number;
  merit_after: number;
  substitutions: { surface: number; from: string; to: string; merit: number }[];
  evaluations: number;
}

/** Glass expert: nearest catalogue glasses tried on each glass, re-optimized. */
export async function substituteLensGlasses(
  lens: LensData,
  options: {
    candidates?: number;
    vendors?: string[] | null;
    maxEvaluations?: number;
  } = {},
): Promise<GlassSubstitutionResult> {
  return postJson(
    "/lens/substitute-glasses",
    {
      lens,
      candidates: options.candidates ?? 8,
      vendors: options.vendors ?? null,
      max_evaluations: options.maxEvaluations ?? 150,
    },
    "substitute glasses",
  );
}

/** Polarization ray trace of one field (null outside the pupil). */
export interface PolarizationResult {
  pupil: number[];
  field: number;
  wavelength: number;
  transmittance: (number | null)[][];
  diattenuation: (number | null)[][];
  retardance: (number | null)[][]; // rad
  summary: {
    field: number;
    wavelengths: number[];
    per_wavelength: number[];
    transmittance: number;
  };
}

export async function analyzePolarization(
  system: OpticalSystem,
  field: number = 0,
  grid: number = 21,
): Promise<PolarizationResult> {
  return postJson(
    "/analyze/polarization",
    { system, field, grid },
    "trace polarization",
  );
}

/** One temperature of the environment analysis (SI units). */
export interface EnvironmentRow {
  temperature: number;
  pressure: number;
  efl: number | null;
  bfl: number | null;
  focus_shift: number;
  rms_wavefront: number; // waves
  depth_of_focus: number;
}

export async function lensEnvironment(
  lens: LensData,
  options: {
    temperatures: number[];
    pressure?: number;
    mountCte?: number | null;
    configuration?: number;
  },
): Promise<{ rows: EnvironmentRow[] }> {
  return postJson(
    "/lens/environment",
    {
      lens,
      temperatures: options.temperatures,
      pressure: options.pressure ?? 101325,
      mount_cte: options.mountCte ?? null,
      configuration: options.configuration ?? 0,
    },
    "analyse temperature and pressure",
  );
}

/** One double-reflection ghost of the prescription. */
export interface GhostTraceEntry {
  surfaces: [number, number];
  labels: [string, string];
  fraction: number;
  power: number;
  rms_radius: number | null;
  centroid: [number, number] | null;
  focus_shift: number | null;
  relative_irradiance: number;
}

export async function ghostTrace(
  system: OpticalSystem,
  field: number = 0,
  top: number = 15,
): Promise<{
  field: number;
  wavelength: number;
  image_rms_radius: number;
  ghosts: GhostTraceEntry[];
}> {
  return postJson(
    "/analyze/ghost-trace",
    { system, field, top },
    "trace the ghosts",
  );
}

export interface GaussianBeamResult {
  wavelength: number;
  m2: number;
  matrix: [number, number, number, number];
  waist_radius: number;
  waist_position: number;
  rayleigh_range: number;
  divergence: number;
  beam_radius_at_image: number;
  wavefront_radius_at_image: number | null;
  z: number[];
  beam_radius: number[];
}

export async function gaussianBeam(
  system: OpticalSystem,
  waistRadius: number,
  waistDistance: number,
  m2: number = 1,
  wavelength: number | null = null,
): Promise<GaussianBeamResult> {
  return postJson(
    "/analyze/gaussian-beam",
    {
      system,
      waist_radius: waistRadius,
      waist_distance: waistDistance,
      m2,
      wavelength,
    },
    "propagate the beam",
  );
}

export interface ImageSimulationResult {
  metadata: Record<string, unknown>;
  quality: Record<string, number>;
  png_base64?: string;
}

export async function simulateImage(
  system: OpticalSystem,
  options: {
    targetKind?: string;
    fullField?: boolean;
    polychromatic?: boolean;
    noise?: boolean;
    resolution?: number;
    pixelPitch?: number;
  } = {},
): Promise<ImageSimulationResult> {
  return postJson(
    "/analyze/imaging",
    {
      system,
      target_kind: options.targetKind ?? "bars",
      full_field: options.fullField ?? false,
      polychromatic: options.polychromatic ?? true,
      with_noise: options.noise ?? false,
      resolution: options.resolution ?? 128,
      pixel_pitch: options.pixelPitch ?? 5e-6,
      include_image: true,
    },
    "simulate the image",
  );
}

/** Options of the design report (see /api/lens/report). */
export interface LensReportOptions {
  title?: string | null;
  author?: string;
  mtf?: boolean;
  tolerances?: boolean;
  trials?: number;
  drawings?: boolean;
  /** Line spreads, distortion grid and beam footprints. */
  plots?: boolean;
  configuration?: number;
}

/** Design report of the prescription: one self-contained HTML page. */
export async function lensReport(
  lens: LensData,
  options: LensReportOptions = {},
): Promise<{ html: string }> {
  return postJson(
    "/lens/report",
    {
      lens,
      title: options.title || null,
      author: options.author ?? "",
      mtf: options.mtf ?? true,
      tolerances: options.tolerances ?? true,
      trials: options.trials ?? 2000,
      drawings: options.drawings ?? true,
      plots: options.plots ?? true,
      configuration: options.configuration ?? 0,
    },
    "generate the report",
  );
}

/** One ISO 10110 element drawing: (label, value) rows and the SVG. */
export interface ElementDrawing {
  name: string;
  surfaces: [number, number];
  glass: string;
  center_thickness: number;
  edge_thickness: number;
  clear_diameter: number;
  outer_diameter: number;
  left: [string, string][];
  material: [string, string][];
  right: [string, string][];
  svg: string;
  html: string;
}

/** ISO 10110 drawings of every glass element. */
export async function lensDrawings(
  lens: LensData,
  options: { notes?: Record<string, string>; edgeMargin?: number } = {},
): Promise<{ drawings: ElementDrawing[] }> {
  return postJson(
    "/lens/drawings",
    {
      lens,
      notes: options.notes ?? {},
      edge_margin: options.edgeMargin ?? 1e-3,
    },
    "draw the elements",
  );
}

/** Result of a console script. */
export interface ScriptResult {
  output: string;
  error: string | null;
  lens: LensData | null;
  duration: number;
  timed_out: boolean;
}

/** Run a script with the kestrova API (`lens` is the editor's lens). */
export async function runScript(
  code: string,
  lens: LensData | null,
  timeout = 120,
): Promise<ScriptResult> {
  return postJson("/script/run", { code, lens, timeout }, "run the script");
}

/** One call of the scripting API. */
export interface ScriptReferenceEntry {
  name: string;
  signature: string;
  doc: string;
}

/** The scripting API reference for the console's help. */
export async function scriptReference(): Promise<{
  reference: ScriptReferenceEntry[];
}> {
  const response = await fetch(`${API_BASE}/script/reference`);
  if (!response.ok) {
    throw new Error(
      `Failed to load the script reference: ${await errorDetail(response)}`,
    );
  }
  return response.json();
}

/** Element outlines and traced rays of the lens (metres). */
/** Where something stands: its point p is at origin + rotation p. */
export interface LayoutFrame {
  origin: [number, number, number];
  rotation: number[][];
}

export interface LensLayout {
  /** Outlines are (z, r) from the element's own axis, which is the z axis
   * without a frame. */
  elements: {
    name: string;
    outline: [number, number][];
    frame?: LayoutFrame;
  }[];
  rays: {
    field: number;
    pupil: [number, number];
    points: [number, number, number][];
  }[];
  fields: number;
  stop: { z: number; semi_diameter: number; frame?: LayoutFrame };
  image: { z: number; half_height: number; frame?: LayoutFrame };
  warnings: string[];
}

/** Layout of the lens for the 2D section ("fan") or 3D view ("ring"). */
export async function lensLayout(
  lens: LensData,
  options: {
    pupil?: "fan" | "ring";
    rays?: number;
    configuration?: number;
  } = {},
): Promise<LensLayout> {
  return postJson(
    "/lens/layout",
    {
      lens,
      pupil: options.pupil ?? "fan",
      rays: options.rays ?? 7,
      configuration: options.configuration ?? 0,
    },
    "lay out the lens",
  );
}
