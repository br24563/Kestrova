import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import {
  render,
  screen,
  waitFor,
  cleanup,
  fireEvent,
} from "@testing-library/react";
import { FootprintPanel, describeLoss } from "./FootprintPanel";
import { LineSpreadPanel } from "./LineSpreadPanel";
import { DistortionGrid, exaggerate, gridPath } from "./DistortionGrid";
import type { Footprint, FootprintBeam } from "../../api";
import type { LensData, OpticalSystem } from "../../types";

const system = {
  components: [],
  wavelengths: [550e-9],
  object: { position: 0, height: 0.01, orientation: 0 },
  image_plane: { position: 0.1 },
} as unknown as OpticalSystem;

const surface = (extra: object = {}) => ({
  label: "",
  surface_type: "standard",
  is_stop: false,
  ...extra,
});
const lens = {
  name: "L",
  surfaces: [
    surface({ label: "front" }),
    surface({ is_stop: true }),
    surface({ surface_type: "coordinate_break" }),
  ],
  wavelengths: [486e-9, 588e-9],
  analysis_settings: { wavelength: 588e-9 },
  configuration_names: ["Wide", "Tele"],
} as unknown as LensData;

function mockFetch(body: unknown) {
  return vi.spyOn(globalThis, "fetch").mockResolvedValue({
    ok: true,
    status: 200,
    json: async () => body,
  } as Response);
}
const lastBody = (mock: ReturnType<typeof mockFetch>) =>
  JSON.parse(String(mock.mock.calls[mock.mock.calls.length - 1][1]!.body));

beforeEach(() => {
  vi.restoreAllMocks();
});
afterEach(cleanup);

const beam = (field: number, extra: Partial<FootprintBeam>): FootprintBeam => ({
  field,
  wavelength: 588e-9,
  rays: 4,
  x: [0, 0.001, 0.002, null],
  y: [0, 0, 0, null],
  status: ["passed", "blocked_here", "blocked_after", "failed_before"],
  outline: [[0.002, 0], null, [0, 0.002]],
  chief: [0, 0],
  chief_status: "passed",
  max_radius: 0.002,
  pupil_fraction: 1,
  arrived_fraction: 0.75,
  passed_fraction: 0.25,
  lost: [
    { surface: 0, reason: "fails", rays: 1 },
    { surface: 1, reason: "aperture", rays: 1 },
    { surface: 3, reason: "aperture", rays: 1 },
  ],
  ...extra,
});
const footprint: Footprint = {
  surface: 1,
  surface_name: "Surface 1 (Stop)",
  configuration: 0,
  clear_aperture: {
    shape: "circular",
    semi_diameter: 0.0015,
    half_x: null,
    half_y: null,
    obscuration: null,
    automatic: false,
  },
  max_radius: 0.002,
  beams: [
    beam(0, {}),
    beam(1, {
      status: ["passed", "passed", "passed", "passed"],
      x: [0, 0, 0, 0],
      y: [0, 0, 0, 0],
      passed_fraction: 1,
      arrived_fraction: 1,
      lost: [],
    }),
  ],
};

describe("FootprintPanel", () => {
  it("marks lost rays by where they stop and counts every one", async () => {
    const mock = mockFetch(footprint);
    render(<FootprintPanel lens={lens} displayUnit="mm" />);
    await waitFor(() => screen.getByTestId("footprint-table"));
    expect(String(mock.mock.calls[0][0])).toContain("/lens/footprint");
    expect(lastBody(mock)).toMatchObject({
      surface: 1, // the stop
      configuration: 0,
      wavelengths: null,
    });
    const marks = (s: string) =>
      document.querySelectorAll(`#footprint-plot [data-status="${s}"]`).length;
    expect(marks("passed")).toBe(5);
    expect(marks("blocked_here")).toBe(1);
    expect(marks("blocked_after")).toBe(1);
    expect(screen.getByTestId("clear-aperture")).toBeTruthy();
    // the reference wavelength is the solid outline
    expect(
      document
        .querySelector("#footprint-plot path")!
        .getAttribute("stroke-dasharray"),
    ).toBeNull();
    expect(screen.getByText("F1, F2")).toBeTruthy(); // the chief rays coincide
    const table = screen.getByTestId("footprint-table").textContent;
    expect(table).toContain("cannot be traced at surface 0 (1)");
    expect(table).toContain("blocked at the image (1) of 4");
    expect(table).toContain("25.0 %");
    expect(table).toContain("none");
    expect(screen.getByTestId("footprint-aperture").textContent).toContain(
      "clear semi-diameter 1.500 mm",
    );
  });

  it("asks for the chosen surface, wavelengths and configuration", async () => {
    const mock = mockFetch(footprint);
    render(<FootprintPanel lens={lens} displayUnit="mm" />);
    await waitFor(() => screen.getByTestId("footprint-table"));
    const pick = (name: string, value: string) =>
      fireEvent.change(screen.getByLabelText(name), { target: { value } });
    const options = [
      ...(screen.getByLabelText("Footprint surface") as HTMLSelectElement)
        .options,
    ].map((o) => o.text);
    expect(options).toEqual(["0 front", "1 (stop)", "Image"]); // no break
    pick("Footprint surface", "3");
    pick("Footprint wavelength", "all");
    pick("Footprint configuration", "1");
    await waitFor(() =>
      expect(lastBody(mock)).toMatchObject({
        surface: 3,
        configuration: 1,
        wavelengths: [486e-9, 588e-9],
      }),
    );
    pick("Footprint field", "1");
    expect(screen.getByTestId("footprint-table").textContent).not.toContain(
      "F1,",
    );
  });

  it("words a loss before the first surface", () => {
    const b = beam(0, { lost: [{ surface: null, reason: "fails", rays: 2 }] });
    expect(describeLoss(b, 3)).toBe(
      "cannot be traced before the first surface (2)",
    );
  });
});

const spread = {
  field: 0,
  method: "hopkins",
  position_mm: [-0.001, 0, 0.001],
  tangential: [50, 160, 50],
  sagittal: [40, 180, 40],
  diffraction_limit: [30, 200, 30],
  edge: { tangential: [0.1, 0.5, 0.9], sagittal: [0.1, 0.5, 0.9] },
  fwhm_mm: { tangential: 0.00123, sagittal: null },
  peak_ratio: { tangential: 0.8, sagittal: 0.9 },
  cutoff_cyc_per_mm: 363.6,
  resolved: true,
};

describe("LineSpreadPanel", () => {
  it("plots both directions against the limit", async () => {
    const mock = mockFetch(spread);
    render(<LineSpreadPanel system={system} />);
    await waitFor(() => screen.getByTestId("line-spread-stats"));
    expect(String(mock.mock.calls[0][0])).toContain("/analyze/line-spread");
    const stats = screen.getByTestId("line-spread-stats").textContent;
    expect(stats).toContain("1.23 µm");
    expect(stats).toContain("—");
    expect(stats).toContain("0.800");
    expect(screen.getByText("Diffraction limit")).toBeTruthy();
    expect(document.getElementById("edge-spread")).toBeTruthy();
    expect(screen.queryByTestId("line-spread-rays")).toBeNull();
  });

  it("says when the spreads are those of rays", async () => {
    mockFetch({
      ...spread,
      method: "geometric",
      resolved: false,
      peak_ratio: { tangential: 0.01, sagittal: 0.02 },
    });
    render(<LineSpreadPanel system={system} />);
    await waitFor(() => screen.getByTestId("line-spread-rays"));
    expect(screen.queryByText("Diffraction limit")).toBeNull();
  });
});

describe("DistortionGrid", () => {
  it("magnifies displacements and breaks lines at missing points", () => {
    expect(exaggerate([[1, 2]], [[1.1, 1.9]], 10)[0]![0]).toBeCloseTo(2);
    expect(exaggerate([[1, 2]], [null], 10)).toEqual([null]);
    const path = gridPath([[0, 0], null, [0, 1], [1, 1]], 2, (p) => p);
    // rows: a lone point, then a line; columns: a line, then a lone point
    expect(path).toBe("M0.0,0.0M0.0,0.0L0.0,1.0M0.0,1.0L1.0,1.0M1.0,1.0");
  });

  it("states the maximum, the lost rays and the ideal image", async () => {
    const mock = mockFetch({
      points: 2,
      reference: "paraxial",
      wavelength: 588e-9,
      ideal_mm: [
        [-1, -1],
        [1, -1],
        [-1, 1],
        [1, 1],
      ],
      real_mm: [[-0.98, -0.98], null, [-0.98, 0.98], [0.98, 0.98]],
      distortion: [-0.02, null, -0.02, -0.02],
      blocked: [true, false, false, false],
      max_distortion: -0.02,
      max_distortion_at_mm: [-1, -1],
      max_relative_displacement: 0.02,
      max_displacement_mm: 0.0283,
      failed_count: 1,
      blocked_count: 1,
    });
    render(<DistortionGrid system={system} angular />);
    await waitFor(() => screen.getByTestId("distortion-grid-maximum"));
    expect(screen.getByTestId("distortion-grid-maximum").textContent).toContain(
      "-2.000 % at an ideal image point (-1.000, -1.000) mm",
    );
    const lost = screen.getByTestId("distortion-grid-lost").textContent;
    expect(lost).toContain("cannot be traced: 1");
    expect(lost).toContain("blocked by an aperture (circles): 1");
    fireEvent.change(screen.getByLabelText("Ideal image"), {
      target: { value: "f_theta" },
    });
    await waitFor(() =>
      expect(lastBody(mock)).toMatchObject({ reference: "f_theta" }),
    );
    fireEvent.change(screen.getByLabelText("Distortion exaggeration"), {
      target: { value: "10" },
    });
    expect(screen.getByText(/displacements 10× too large/)).toBeTruthy();
  });
});
