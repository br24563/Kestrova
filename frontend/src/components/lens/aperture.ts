/** The ways to give a lens's aperture (mirrors lens_data.APERTURE_KINDS). */
import {
  APERTURE_KINDS,
  ApertureKind,
  LensData,
  LensFirstOrder,
} from "../../types";

export const APERTURE_LABELS: Record<ApertureKind, string> = {
  entrance_pupil_diameter: "Entrance pupil diameter",
  image_f_number: "Image F-number",
  working_f_number: "Working F-number",
  image_na: "Image NA",
  object_na: "Object NA",
};

export const APERTURE_HINTS: Record<ApertureKind, string> = {
  entrance_pupil_diameter: "The beam's diameter at the entrance pupil",
  image_f_number:
    "Focal length / entrance pupil diameter, whatever the object distance",
  working_f_number:
    "The F-number of the cone at the image, at the lens's own object distance",
  image_na: "Index times the sine of the cone's half angle at the image",
  object_na: "Index times the sine of the cone's half angle at the object",
};

/** How the lens's aperture is given; null = the stop's semi-diameter. */
export function apertureKind(lens: LensData): ApertureKind | null {
  return APERTURE_KINDS.find((k) => lens[k] != null) ?? null;
}

/** The lens with this aperture in place of any other. With kind null the
 * stop keeps the size it has now and sets the aperture. */
export function withAperture(
  lens: LensData,
  kind: ApertureKind | null,
  value: number | null,
): LensData {
  const next: LensData = { ...lens };
  for (const k of APERTURE_KINDS) next[k] = k === kind ? value : null;
  if (kind === null || value === null)
    next.surfaces = lens.surfaces.map((s) =>
      s.is_stop && s.semi_diameter ? { ...s, semi_diameter_auto: false } : s,
    );
  return next;
}

/** The value of this kind that keeps the aperture the lens has now. */
export function equivalentAperture(
  kind: ApertureKind,
  firstOrder: LensFirstOrder | null,
): number | null {
  const v = firstOrder?.[kind === "image_f_number" ? "f_number" : kind];
  return v != null && Number.isFinite(v) && v > 0
    ? Number(v.toPrecision(10))
    : null;
}
