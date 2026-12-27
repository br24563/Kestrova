import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { ARCMIN, centringCompensators, movable } from "./CentringSettings";
import { LensTolerancePanel } from "./LensTolerancePanel";
import { newSurface } from "./lensEdit";
import type { LensData, LensToleranceResult } from "../../types";

const lens = (...materials: (string | null)[]): LensData => ({
  name: "",
  surfaces: materials.map((material) => ({
    ...newSurface(),
    thickness: 0.005,
    material,
  })),
  object_distance: null,
  object_height: 0,
  field_angle: 0,
  entrance_pupil_diameter: 0.01,
  wavelengths: [550e-9],
  first_surface_position: 0,
  analysis_settings: {
    num_rays: 11,
    ray_types: ["chief"],
    aperture_fraction: 1,
    wavelength: 550e-9,
  },
});

/** Two elements, 0-1 and 2-3. */
const two = () => lens("N-BK7", null, "N-SF5", null);

const moved = (more: object) => ({
  compensator: "decenter y S2..S3",
  mean: 0,
  std: 2e-6,
  max_abs: 6e-6,
  max_change: 6e-6,
  units: "m",
  nominal: 0,
  at_limit: 0,
  same_as: [],
  idle: false,
  ...more,
});

const result = (compensators: object[]): LensToleranceResult => ({
  metric: { kind: "wavefront_rms", over_fields: "average" },
  better: "smaller",
  units: "waves",
  nominal: 0.08,
  fields: [0, 1],
  nominal_fields: [0.07, 0.09],
  sensitivities: [
    {
      tolerance: "DLY S0..S1",
      kind: "DLY",
      surface: 0,
      last_surface: 1,
      limit: 5e-5,
      plus: 0.09,
      minus: 0.09,
      change_plus: 0.01,
      change_minus: 0.01,
      loss: 0.01,
      at_limit: ["decenter y S2..S3"],
    },
  ],
  rss_increase: 0.01,
  predicted: {
    mean: 0.083,
    std: 0.003,
    percentiles: { "50.0": 0.082, "84.13": 0.087 },
    cumulative: { probability: [0, 0.5, 1], values: [0.079, 0.082, 0.1] },
    yield: null,
  },
  check: null,
  predicted_fields: [],
  compensators: compensators as LensToleranceResult["compensators"],
  trials: 20000,
  added_fields: [{ field: 2, x: 0, y: -0.1, of: 1 }],
});

const mockFetch = (body: unknown) =>
  vi.spyOn(globalThis, "fetch").mockResolvedValue({
    ok: true,
    status: 200,
    json: async () => body,
  } as Response);

describe("centring adjustments", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });
  afterEach(cleanup);

  it("finds elements, cemented ones as one, and mirrors", () => {
    expect(movable(two())).toEqual([
      [0, 1],
      [2, 3],
    ]);
    expect(movable(lens(null, "N-BK7", "N-SF5", null))).toEqual([[1, 3]]);
    expect(movable(lens("MIRROR", null, "MIRROR"))).toEqual([
      [0, 0],
      [2, 2],
    ]);
    expect(movable(lens(null, null))).toEqual([]);
  });

  it("sends lengths in m and tilts in rad", () => {
    const row = { surface: 2, last_surface: 3 };
    expect(
      centringCompensators(
        [
          { ...row, kind: "decenter", limit: "0.05" },
          { ...row, kind: "tilt", limit: "3" },
          { kind: "image_tilt", surface: null, last_surface: null, limit: "" },
        ],
        "mm",
      ),
    ).toEqual([
      { kind: "decenter", ...row, limit: 5e-5 },
      { kind: "tilt", ...row, limit: 3 * ARCMIN },
      { kind: "image_tilt", limit: null },
    ]);
    for (const limit of ["0", "-1", "x"]) {
      const rows = [{ ...row, kind: "tilt" as const, limit }];
      expect(centringCompensators(rows, "mm")).toBeNull();
    }
  });

  it("are added, limited and removed, and go with the focus", async () => {
    const fetchMock = mockFetch(
      result([moved({ limit: 5e-6, at_limit: 0.2 })]),
    );
    render(<LensTolerancePanel lens={two()} displayUnit="mm" />);
    fireEvent.change(screen.getByLabelText("What is centred"), {
      target: { value: "2-3" },
    });
    fireEvent.click(screen.getByText("Add"));
    fireEvent.click(screen.getByText("Add")); // the same once more: ignored
    fireEvent.change(screen.getByLabelText("What is centred"), {
      target: { value: "image" },
    });
    fireEvent.click(screen.getByText("Add"));
    expect(screen.getAllByTestId("centring")).toHaveLength(2);
    fireEvent.change(screen.getByLabelText("Decenter 2–3 limit"), {
      target: { value: "0.005" },
    });
    fireEvent.click(screen.getByLabelText("Remove Tilt of the image plane"));
    fireEvent.click(screen.getByText("Analyse with default tolerances"));
    await waitFor(() => screen.getByTestId("tolerance-result"));
    const body = JSON.parse(String(fetchMock.mock.calls[0][1]?.body));
    expect(body.compensators).toEqual([
      { kind: "back_focus", limit: null },
      { kind: "decenter", surface: 2, last_surface: 3, limit: 5e-6 },
    ]);
    const text = screen.getByTestId("refocus").textContent;
    expect(text).toContain("Centring (decenter y S2..S3)");
    expect(text).toContain("up to 0.00600 mm");
    expect(text).toContain("at its limit in 20.0 % of the builds");
    expect(screen.getByTestId("added-fields")).toBeTruthy();
    expect(screen.getByLabelText("Sensitivities").textContent).toContain(
      "adjustment at its limit",
    );
  });

  it("does not run with a limit that is not one", () => {
    const fetchMock = mockFetch(result([]));
    render(<LensTolerancePanel lens={two()} displayUnit="mm" />);
    fireEvent.click(screen.getByText("Add"));
    fireEvent.change(screen.getByLabelText("Decenter 0–1 limit"), {
      target: { value: "0" },
    });
    fireEvent.click(screen.getByText("Analyse with default tolerances"));
    expect(screen.getByRole("alert").textContent).toContain("more than 0");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("says when one does nothing, or the same as another", async () => {
    const tilt = { compensator: "tilt x S2..S3", units: "rad" };
    mockFetch(
      result([
        moved({ same_as: ["tilt x S2..S3"] }),
        moved({ ...tilt, max_change: 2 * ARCMIN }),
        moved({ compensator: "image tilt x", units: "rad", idle: true }),
      ]),
    );
    render(<LensTolerancePanel lens={two()} displayUnit="mm" />);
    fireEvent.click(screen.getByText("Analyse with default tolerances"));
    await waitFor(() => screen.getByTestId("tolerance-result"));
    const [a, b, c] = screen
      .getAllByTestId("refocus")
      .map((e) => e.textContent);
    expect(a).toContain("does the same as tilt x S2..S3");
    expect(b).toContain("up to 2.00 arcmin");
    expect(c).toContain("does nothing to this lens");
  });
});
