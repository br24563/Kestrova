import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import {
  render,
  screen,
  fireEvent,
  waitFor,
  cleanup,
} from "@testing-library/react";
import { ConfigurationsPanel } from "../lens/ConfigurationsPanel";
import { LensDataEditor } from "../lens/LensDataEditor";
import { newSurface } from "../lens/lensEdit";
import { FieldCurvaturePlot } from "./FieldCurvaturePlot";
import { FieldPlotsPanel } from "./FieldPlotsPanel";
import { shortened } from "./LensLayoutPanel";
import { describeField, fieldAt } from "./useAnalysis";
import type { LensData, OpticalSystem } from "../../types";

/** Fields of 90 degrees and more: entered, and labelled in the plots. */

const system: OpticalSystem = {
  components: [],
  wavelengths: [550e-9],
  object: { position: 0, height: 0, orientation: 0 },
  image_plane: { position: 0.1 },
  analysis_settings: {
    num_rays: 11,
    ray_types: ["chief"],
    aperture_fraction: 1,
    wavelength: 550e-9,
  },
};

const lens: LensData = {
  name: "",
  surfaces: [
    { ...newSurface(), is_stop: true, semi_diameter: 0.005, thickness: 0.1 },
  ],
  object_distance: null,
  object_height: 0,
  field_angle: 0.5,
  entrance_pupil_diameter: null,
  wavelengths: [550e-9],
  first_surface_position: 0,
  analysis_settings: system.analysis_settings,
};

function answerWith(reply: (url: string) => object) {
  const fetch = vi.fn(async (input: RequestInfo | URL) => {
    return { ok: true, json: async () => reply(String(input)) } as Response;
  });
  vi.stubGlobal("fetch", fetch);
  return fetch;
}

beforeEach(() => {
  vi.restoreAllMocks();
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("fieldAt", () => {
  it("takes a fraction of the tangent below 90 degrees", () => {
    const at = { field_max: 60, field_unit: "deg" as const };
    const half = (Math.atan(0.5 * Math.sqrt(3)) * 180) / Math.PI;
    expect(fieldAt(at, 0.5)).toBeCloseTo(half, 12);
    expect(fieldAt(at, 1)).toBe(60);
    expect(describeField(at, 0.5, "mm")).toBe(`${half.toFixed(2)}°`);
  });

  it("takes a fraction of the angle from 90 degrees", () => {
    for (const full of [90, 92.5, 150])
      expect(fieldAt({ field_max: full, field_unit: "deg" }, 0.7)).toBeCloseTo(
        0.7 * full,
        12,
      );
  });

  it("takes a fraction of an object height", () => {
    expect(fieldAt({ field_max: 0.02, field_unit: "m" }, 0.5)).toBe(0.01);
  });
});

describe("entering a field angle", () => {
  function editor() {
    const onChange = vi.fn();
    render(
      <LensDataEditor
        lens={lens}
        system={system}
        displayUnit="mm"
        dirty={false}
        onChange={onChange}
        onResolved={vi.fn()}
        onImported={vi.fn()}
      />,
    );
    const field = screen.getByLabelText("Field") as HTMLInputElement;
    const type = (text: string) => {
      fireEvent.focus(field);
      fireEvent.change(field, { target: { value: text } });
      fireEvent.blur(field);
    };
    return { onChange, type };
  }

  it("takes one above 90 degrees", () => {
    const { onChange, type } = editor();
    type("92.5");
    const next = onChange.mock.calls[0][0] as LensData;
    expect(next.field_angle).toBeCloseTo((92.5 * Math.PI) / 180, 12);
  });

  it("refuses 180 degrees and says why", () => {
    const { onChange, type } = editor();
    type("180");
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByText(/must be below 180 degrees/)).toBeTruthy();
  });

  it("holds a zoomed field to the same limit", () => {
    const onChange = vi.fn();
    render(
      <ConfigurationsPanel
        lens={{
          ...lens,
          configuration_names: ["narrow", "wide"],
          zoom: [{ surface: null, parameter: "field_angle", values: [0.5, 1] }],
        }}
        displayUnit="mm"
        active={0}
        busy={false}
        onChange={onChange}
        onActivate={vi.fn()}
      />,
    );
    const cell = screen
      .getAllByRole("textbox")
      .find((c) => (c as HTMLInputElement).value.startsWith("57.29"))!;
    const type = (text: string) => {
      fireEvent.change(cell, { target: { value: text } });
      fireEvent.blur(cell);
    };
    type("200");
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByText(/must be below 180 degrees/)).toBeTruthy();
    type("92.5");
    const next = onChange.mock.calls[0][0] as LensData;
    expect(next.zoom![0].values[1]).toBeCloseTo((92.5 * Math.PI) / 180, 12);
  });
});

describe("plots of a field of 90 degrees or more", () => {
  it("name f-theta as the ideal image of the field curves", async () => {
    const zeros = [0, 0, 0];
    answerWith(() => ({
      field_fractions: [0, 0.5, 1],
      field_max: 92.5,
      field_unit: "deg",
      tangential_focus: zeros,
      sagittal_focus: zeros,
      astigmatism: zeros,
      medial_focus: zeros,
      petzval: zeros,
      distortion: [0, 0.002, -0.005],
      distortion_reference: "f_theta",
    }));
    render(<FieldCurvaturePlot system={system} displayUnit="mm" />);
    await waitFor(() => screen.getByText(/Max F-θ distortion: 0.500%/));
    expect(screen.getByText("F-θ distortion (%)")).toBeTruthy();
  });

  it("show one distortion curve and offer no paraxial grid", async () => {
    const fetch = answerWith((url) =>
      url.includes("distortion-grid")
        ? {
            points: 1,
            reference: "f_theta",
            wavelength: 587.56e-9,
            ideal_mm: [[0, 0]],
            real_mm: [[0, 0]],
            distortion: [0],
            blocked: [false],
            max_distortion: 0,
            max_distortion_at_mm: [0, 0],
            max_relative_displacement: 0,
            max_displacement_mm: 0,
            failed_count: 0,
            blocked_count: 0,
          }
        : {
            field_fractions: [0, 1],
            field_angle_deg: [0, 92.5],
            distortion: [0, -0.005],
            distortion_reference: "f_theta",
            ftheta_distortion: [0, -0.005],
            reference_wavelength: 587.56e-9,
            lateral_colour_mm: [],
            relative_illumination: [1, 0.76],
            cos4: [1, 0],
          },
    );
    render(<FieldPlotsPanel system={system} displayUnit="mm" />);
    await waitFor(() => screen.getByText("Distortion (F-θ)"));
    expect(screen.queryByText(/dashed: F-θ/)).toBeNull();
    const ideal = screen.getByLabelText("Ideal image") as HTMLSelectElement;
    expect([...ideal.options].map((o) => o.value)).toEqual(["f_theta"]);
    await waitFor(() => {
      const bodies = fetch.mock.calls.map((c) =>
        String((c as unknown as [string, RequestInit?])[1]?.body),
      );
      expect(bodies.some((b) => b.includes('"f_theta"'))).toBe(true);
    });
  });
});

describe("the layout's rays from infinity", () => {
  it("start no further away than the lens is large", () => {
    const [steep, axial] = shortened([
      [
        [0, -170, 0],
        [0, 0, 0],
        [0, 0, 50],
      ],
      [
        [0, 0, -5],
        [0, 0, 0],
        [0, 0, 50],
      ],
    ]);
    expect(steep[0][1]).toBeCloseTo(-50, 12);
    expect(steep.slice(1)).toEqual([
      [0, 0, 0],
      [0, 0, 50],
    ]);
    expect(axial[0]).toEqual([0, 0, -5]);
  });
});
