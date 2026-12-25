import { describe, expect, it } from "vitest";
import type { LensData, LensFirstOrder } from "../../types";
import { apertureKind, equivalentAperture, withAperture } from "./aperture";

const lens = {
  surfaces: [
    { is_stop: false, semi_diameter: 0.006, semi_diameter_auto: true },
    { is_stop: true, semi_diameter: 0.005, semi_diameter_auto: true },
  ],
  entrance_pupil_diameter: 0.01,
} as unknown as LensData;

describe("aperture", () => {
  it("replaces the aperture rather than adding to it", () => {
    const next = withAperture(lens, "working_f_number", 5.6);
    expect(apertureKind(next)).toBe("working_f_number");
    expect(next.entrance_pupil_diameter).toBeNull();
    expect(next.surfaces).toBe(lens.surfaces);
  });

  it("keeps the stop's size when the stop takes over", () => {
    const next = withAperture(lens, null, null);
    expect(apertureKind(next)).toBeNull();
    expect(next.surfaces[1].semi_diameter_auto).toBe(false);
    expect(next.surfaces[0].semi_diameter_auto).toBe(true);
  });

  it("finds the equivalent of another kind, or none", () => {
    const fo = { f_number: 4, object_na: null, image_na: 0.1 };
    const first = fo as unknown as LensFirstOrder;
    expect(equivalentAperture("object_na", first)).toBeNull();
    expect(equivalentAperture("image_na", first)).toBe(0.1);
    expect(equivalentAperture("image_f_number", first)).toBe(4);
    expect(equivalentAperture("image_na", null)).toBeNull();
  });
});
