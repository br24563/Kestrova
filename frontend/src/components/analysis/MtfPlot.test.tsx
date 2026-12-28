import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import {
  render,
  screen,
  waitFor,
  cleanup,
  fireEvent,
} from "@testing-library/react";
import { MtfPlot, fieldCount, parseFrequencies } from "./MtfPlot";
import type { OpticalSystem } from "../../types";

const system: OpticalSystem = {
  components: [],
  wavelengths: [550e-9],
  object: { position: 0, height: 0.01, orientation: 0 },
  image_plane: { position: 0.1 },
  analysis_settings: {
    num_rays: 11,
    ray_types: ["chief"],
    aperture_fraction: 1,
    wavelength: 550e-9,
  },
};

beforeEach(() => {
  vi.restoreAllMocks();
});
afterEach(cleanup);

describe("MtfPlot helpers", () => {
  it("counts the field points the backend analyses", () => {
    expect(fieldCount(system)).toBe(3); // default 0, 0.7, 1
    expect(
      fieldCount({ ...system, object: { ...system.object, height: 0 } }),
    ).toBe(1);
    expect(
      fieldCount({
        ...system,
        fields: [
          { x: 0, y: 0, weight: 1, vux: 0, vlx: 0, vuy: 0, vly: 0 },
          { x: 0, y: 1, weight: 1, vux: 0, vlx: 0, vuy: 0, vly: 0 },
        ],
      }),
    ).toBe(2);
  });

  it("parses a frequency list", () => {
    expect(parseFrequencies("10, 30 50")).toEqual([10, 30, 50]);
    expect(parseFrequencies("abc, -5, 0, 20")).toEqual([20]);
  });
});

describe("MtfPlot by the Huygens sum", () => {
  it("asks for one field's curves and says how good they are", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input) => {
        const url = String(input);
        if (!url.includes("huygens"))
          return new Response("{}", { status: 500 });
        const body = {
          field: 0,
          method: "huygens",
          resolved: false,
          error: 0.0123,
          warnings: ["The MTF is only good to about 0.012"],
          rays: 5000,
          incidence_deg: 24.26,
          frequency_cyc_per_mm: [0, 100],
          tangential: [1, 0.3],
          sagittal: [1, 0.35],
          diffraction_limit: [1, 0.4],
          cutoff_cyc_per_mm: 250,
          pupil_method: {
            method: "fft",
            resolved: true,
            largest_difference: 0.0471,
          },
        };
        return { ok: true, status: 200, json: async () => body } as Response;
      });
    render(<MtfPlot system={system} displayUnit="mm" />);
    fireEvent.change(screen.getByLabelText("MTF method"), {
      target: { value: "huygens" },
    });
    await waitFor(() => screen.getByTestId("huygens-notes"));
    expect(screen.getByTestId("mtf-method").textContent).toContain("Huygens");
    const notes = screen.getByTestId("huygens-notes").textContent;
    expect(notes).toContain("only good to about 0.012");
    expect(notes).toContain("Estimated error 0.01");
    expect(notes).toContain("24.3°");
    expect(notes).toContain("FFT MTF differs by up to 0.047");
    const sent = () =>
      fetchMock.mock.calls
        .filter((c) => String(c[0]).endsWith("/analyze/huygens-mtf"))
        .map((c) => JSON.parse(String(c[1]?.body)).image_radius_mm);
    expect(sent()).toEqual([null]);
    // a curved image surface: sent when Enter is pressed, and only a number
    const radius = screen.getByLabelText("Image surface radius");
    fireEvent.change(radius, { target: { value: "-45x" } });
    fireEvent.keyDown(radius, { key: "Enter" });
    expect(radius.getAttribute("aria-invalid")).toBe("true");
    fireEvent.change(radius, { target: { value: "-45" } });
    fireEvent.keyDown(radius, { key: "Enter" });
    await waitFor(() => expect(sent()).toEqual([null, -45]));
    // the other two plots stay with the pupil's method
    const others = fetchMock.mock.calls.filter(
      (c) => !String(c[0]).includes("huygens"),
    );
    for (const [, init] of others)
      expect(JSON.parse(String(init?.body)).method).toBe("auto");
  });
});

describe("MtfPlot", () => {
  it("requests the three analyses and shows the plots", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input) => {
        const url = String(input);
        const body = url.includes("through-focus")
          ? {
              field: 0,
              method: "fft",
              frequency_cyc_per_mm: 50,
              defocus_mm: [-0.1, 0, 0.1],
              tangential: [0.2, 0.5, 0.2],
              sagittal: [0.2, 0.5, 0.2],
              best_focus_mm: { tangential: 0, sagittal: 0, mean: 0 },
              half_peak_range_mm: 0.1,
              peak_at_scan_edge: true,
            }
          : url.includes("mtf-vs-field")
            ? {
                method: "fft",
                field_fraction: [0, 1],
                frequencies_cyc_per_mm: [30],
                tangential: [[0.8, 0.4]],
                sagittal: [[0.8, 0.5]],
              }
            : {
                field: 0,
                method: "fft",
                resolved: false,
                frequency_cyc_per_mm: [0, 100],
                tangential: [1, 0.3],
                sagittal: [1, 0.35],
                diffraction_limit: [1, 0.4],
                cutoff_cyc_per_mm: 250,
              };
        return { ok: true, status: 200, json: async () => body } as Response;
      });
    render(<MtfPlot system={system} displayUnit="mm" />);
    await waitFor(() => {
      expect(document.getElementById("mtf-curves")).toBeTruthy();
      expect(document.getElementById("mtf-focus")).toBeTruthy();
      expect(document.getElementById("mtf-field")).toBeTruthy();
    });
    const urls = fetchMock.mock.calls.map((c) => String(c[0]));
    expect(urls.some((u) => u.endsWith("/analyze/mtf"))).toBe(true);
    expect(urls.some((u) => u.includes("/analyze/through-focus-mtf"))).toBe(
      true,
    );
    expect(urls.some((u) => u.includes("/analyze/mtf-vs-field"))).toBe(true);
    for (const [, init] of fetchMock.mock.calls)
      expect(JSON.parse(String(init?.body)).method).toBe("auto");
    // the method that ran, and a warning when it could not resolve the wavefront
    expect(screen.getByTestId("mtf-method").textContent).toContain("FFT");
    expect(screen.getByTestId("mtf-method").textContent).toContain("too steep");
    expect(screen.getByText(/cutoff 250 cycles\/mm/)).toBeTruthy();
    expect(screen.getByTestId("best-focus").textContent).toContain(
      "edge of the scan",
    );
  });
});
