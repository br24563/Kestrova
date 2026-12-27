import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import {
  render,
  screen,
  fireEvent,
  waitFor,
  cleanup,
} from "@testing-library/react";
import { LensDataEditor } from "./LensDataEditor";
import { ConstraintsEditor } from "./ConstraintsEditor";
import { OptimizeReport } from "./OptimizeReport";
import {
  LensTolerancePanel,
  limitFromDisplay,
  limitToDisplay,
} from "./LensTolerancePanel";
import {
  hasParameter,
  modelGlassName,
  newSurface,
  parseModelGlass,
  setMaterial,
  setModifier,
} from "./lensEdit";
import type {
  LensData,
  LensOptimizeResult,
  LensToleranceResult,
  OpticalSystem,
} from "../../types";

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

function makeLens(material = "N-BK7"): LensData {
  return {
    name: "",
    surfaces: [
      {
        ...newSurface(),
        label: "STO",
        is_stop: true,
        semi_diameter: 0.005,
        thickness: 0.001,
      },
      {
        ...newSurface(),
        element: "L1",
        radius: 0.05,
        thickness: 0.005,
        material,
      },
      { ...newSurface(), element: "L1", radius: -0.05, thickness: 0.09 },
    ],
    object_distance: null,
    object_height: 0,
    field_angle: 0,
    entrance_pupil_diameter: null,
    wavelengths: [550e-9],
    first_surface_position: 0,
    analysis_settings: system.analysis_settings,
  };
}

function mockFetch(body: unknown) {
  return vi.spyOn(globalThis, "fetch").mockResolvedValue({
    ok: true,
    status: 200,
    json: async () => body,
  } as Response);
}

beforeEach(() => {
  vi.restoreAllMocks();
});
afterEach(cleanup);

describe("model glasses", () => {
  it("parses and writes model glass names", () => {
    expect(parseModelGlass("MODEL:1.62:36.3")).toEqual([1.62, 36.3]);
    expect(parseModelGlass("model:1.5:64")).toEqual([1.5, 64]);
    expect(parseModelGlass("N-BK7")).toBeNull();
    expect(parseModelGlass(null)).toBeNull();
    expect(modelGlassName(1.62, 36.3)).toBe("MODEL:1.62:36.3");
  });

  it("has nd / Vd parameters only on a model glass surface", () => {
    const lens = makeLens("MODEL:1.6:40");
    expect(hasParameter(lens.surfaces[1], "glass_nd")).toBe(true);
    expect(hasParameter(lens.surfaces[0], "glass_nd")).toBe(false);
    expect(hasParameter(makeLens().surfaces[1], "glass_vd")).toBe(false);
  });

  it("drops glass flags when the material stops being a model glass", () => {
    let s = makeLens("MODEL:1.6:40").surfaces[1];
    s = setModifier(s, "glass_nd", { kind: "variable" });
    s = setModifier(s, "radius", { kind: "variable" });
    expect(setMaterial(s, "MODEL:1.7:30").variables).toContain("glass_nd");
    expect(setMaterial(s, "N-SF5").variables).toEqual(["radius"]);
  });

  it("shows nd / Vd flags in the editor for a model glass", () => {
    render(
      <LensDataEditor
        lens={makeLens("MODEL:1.6:40")}
        system={system}
        displayUnit="mm"
        dirty={false}
        onChange={vi.fn()}
        onResolved={vi.fn()}
        onImported={vi.fn()}
      />,
    );
    expect(screen.getByLabelText("Glass nd flag, surface 1")).toBeTruthy();
    expect(screen.getByLabelText("Glass Vd flag, surface 1")).toBeTruthy();
    expect(screen.queryByLabelText("Glass nd flag, surface 0")).toBeNull();
    expect(screen.getByText("Snap model glasses to catalog")).toBeTruthy();
  });

  it("snaps model glasses through the backend and lists the substitutions", async () => {
    const snapped = makeLens("N-BAF10");
    const fetchMock = mockFetch({
      lens: snapped,
      substitutions: [{ surface: 1, model: "MODEL:1.6:40", glass: "N-BAF10" }],
    });
    const onChange = vi.fn();
    render(
      <LensDataEditor
        lens={makeLens("MODEL:1.6:40")}
        system={system}
        displayUnit="mm"
        dirty={false}
        onChange={onChange}
        onResolved={vi.fn()}
        onImported={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByText("Snap model glasses to catalog"));
    await waitFor(() => expect(onChange).toHaveBeenCalledWith(snapped));
    expect(String(fetchMock.mock.calls[0][0])).toContain("/lens/snap-glasses");
    expect(screen.getByTestId("substitutions").textContent).toContain(
      "N-BAF10",
    );
  });
});

describe("ConstraintsEditor", () => {
  it("adds an EFL target and shows it in display units", () => {
    const onChange = vi.fn();
    const lens = makeLens();
    const { rerender } = render(
      <ConstraintsEditor
        lens={lens}
        displayUnit="mm"
        statuses={null}
        busy={false}
        onChange={onChange}
        onCheck={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByText("Add constraint"));
    const added = onChange.mock.calls[0][0];
    expect(added).toEqual([{ kind: "efl", target: 0.1, surface: null }]);
    rerender(
      <ConstraintsEditor
        lens={{ ...lens, constraints: added }}
        displayUnit="mm"
        statuses={[{ ...added[0], value: 0.1, satisfied: true }]}
        busy={false}
        onChange={onChange}
        onCheck={vi.fn()}
      />,
    );
    expect(
      (screen.getByLabelText("Constraint 1 target") as HTMLInputElement).value,
    ).toBe("100");
    expect(screen.getByTestId("constraint-0-value").textContent).toContain(
      "100 mm ✓",
    );
  });

  it("gives edge thickness a surface and converts limits to meters", () => {
    const onChange = vi.fn();
    const lens: LensData = {
      ...makeLens(),
      constraints: [{ kind: "efl", target: 0.1, surface: null }],
    };
    render(
      <ConstraintsEditor
        lens={lens}
        displayUnit="mm"
        statuses={null}
        busy={false}
        onChange={onChange}
        onCheck={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByLabelText("Constraint 1 property"), {
      target: { value: "edge_thickness" },
    });
    expect(onChange.mock.calls[0][0][0]).toMatchObject({
      kind: "edge_thickness",
      surface: 1, // the first surface with glass after it
    });
    fireEvent.change(screen.getByLabelText("Constraint 1 mode"), {
      target: { value: "limits" },
    });
    const limits = onChange.mock.calls[1][0][0];
    expect(limits.target).toBeNull();
    expect(limits.minimum).toBeCloseTo(0.1);
  });
});

describe("OptimizeReport", () => {
  it("shows success, constraint values and the convergence chart", () => {
    const result: LensOptimizeResult = {
      lens: makeLens(),
      system,
      first_order: {
        efl: 0.1,
        bfl: null,
        f_number: null,
        working_f_number: null,
        image_z: null,
        image_height: null,
        magnification: null,
        entrance_pupil_diameter: 0.01,
        exit_pupil_z: null,
      },
      variables: {},
      merit_before: 1e-8,
      merit_after: 1e-10,
      rms_spot_before: 1e-4,
      rms_spot_after: 1e-5,
      evaluations: 40,
      iterations: 6,
      constraints: [
        {
          kind: "efl",
          target: 0.1,
          surface: null,
          value: 0.1,
          satisfied: true,
        },
      ],
      history: [
        { merit: 1e-8, violation: 1e-3, damping: 1e-3 },
        { merit: 1e-10, violation: 0, damping: 1e-4 },
      ],
      success: true,
      message: "converged",
    };
    render(<OptimizeReport result={result} displayUnit="mm" />);
    const report = screen.getByTestId("optimize-report");
    expect(report.textContent).toContain("Constraints met");
    expect(report.textContent).toContain("6 cycles, 40 evaluations");
    expect(report.textContent).toContain("= 100 mm");
    expect(report.querySelector("svg")).toBeTruthy();
  });
});

describe("LensTolerancePanel", () => {
  it("converts limits between stored and display units", () => {
    expect(limitToDisplay("DLT", 5e-5, "mm")).toBeCloseTo(0.05);
    expect(limitToDisplay("BTX", Math.PI / (180 * 60), "mm")).toBeCloseTo(1);
    expect(limitToDisplay("DLF", 3, "mm")).toBe(3);
    expect(limitFromDisplay("DLX", 0.025, "mm")).toBeCloseTo(2.5e-5);
    expect(limitFromDisplay("TRY", 2, "mm")).toBeCloseTo(
      (2 * Math.PI) / (180 * 60),
    );
  });

  it("runs the analysis and shows the prediction and sensitivities", async () => {
    const result: LensToleranceResult = {
      metric: { kind: "wavefront_rms", over_fields: "average" },
      better: "smaller",
      units: "waves",
      nominal: 0.08,
      fields: [0, 1, 2],
      nominal_fields: [0.07, 0.08, 0.09],
      sensitivities: [
        {
          tolerance: "DLT S1",
          kind: "DLT",
          surface: 1,
          last_surface: null,
          limit: 5e-5,
          plus: 0.081,
          minus: 0.0805,
          change_plus: 0.001,
          change_minus: 0.0005,
          loss: 0.001,
        },
        {
          tolerance: "DLN S1",
          kind: "DLN",
          surface: 1,
          last_surface: null,
          limit: 5e-4,
          plus: 0.09,
          minus: 0.085,
          change_plus: 0.01,
          change_minus: 0.005,
          loss: 0.01,
        },
      ],
      rss_increase: 0.01,
      predicted: {
        mean: 0.083,
        std: 0.003,
        percentiles: {
          "50.0": 0.082,
          "84.13": 0.087,
          "97.72": 0.093,
          "99.87": 0.098,
        },
        cumulative: { probability: [0, 0.5, 1], values: [0.079, 0.082, 0.1] },
        yield: null,
      },
      check: null,
      predicted_fields: [],
      compensators: [
        { compensator: "back_focus", mean: 0, std: 1e-4, max_abs: 4e-4 },
      ],
      trials: 20000,
      reduced_fields: [2, 3],
    };
    const fetchMock = mockFetch(result);
    render(<LensTolerancePanel lens={makeLens()} displayUnit="mm" />);
    fireEvent.click(screen.getByText("Analyse with default tolerances"));
    await waitFor(() => screen.getByTestId("tolerance-result"));
    const body = JSON.parse(String(fetchMock.mock.calls[0][1]?.body));
    expect(body.tolerances).toBeNull(); // the backend's default set
    expect(body.compensators).toEqual([{ kind: "back_focus", limit: null }]);
    expect(body.metric).toEqual({
      kind: "wavefront_rms",
      over_fields: "average",
    });
    expect(screen.getByTestId("metric-name").textContent).toBe(
      "RMS wavefront, whole field (waves)",
    );
    expect(screen.getByTestId("tolerance-result").textContent).toContain(
      "84 % of builds ≤",
    );
    expect(screen.queryByTestId("yield")).toBeNull();
    expect(screen.queryByTestId("estimate-check")).toBeNull();
    expect(screen.getByTestId("pct-84.13").textContent).toBe("0.0870");
    expect(screen.getByRole("note").textContent).toContain("fields 2, 3:");
    // ranked by impact: the index tolerance first
    const rows = screen
      .getByLabelText("Sensitivities")
      .querySelectorAll("tbody tr");
    expect(rows[0].textContent).toContain("DLN S1");

    mockFetch({
      trials: 50,
      failed_trials: 0,
      failures: [],
      values: [0.08, 0.09],
      yield: null,
      yield_range: null,
      mean: 0.0832,
      std: 0.003,
      percentiles: { "50.0": 0.082, "84.13": 0.0868 },
    });
    fireEvent.click(screen.getByText("Check with Monte Carlo"));
    await waitFor(() => screen.getByTestId("monte-carlo-result"));
    expect(screen.getByTestId("monte-carlo-result").textContent).toContain(
      "0.0832",
    );
  });

  /** An analysis of the worst field's MTF, of which more is better. */
  const mtfResult = (): LensToleranceResult => ({
    metric: {
      kind: "mtf_average",
      frequency: 40,
      over_fields: "worst",
      minimum: 0.3,
    },
    better: "larger",
    units: "",
    nominal: 0.45,
    fields: [0, 1, 2],
    nominal_fields: [0.6, 0.5, 0.45],
    sensitivities: [
      // the index error changes it more, but for the better
      ["DLN S1", "DLN", 0.08, 0.05, -0.05],
      ["DLT S1", "DLT", -0.02, -0.03, 0.03],
    ].map(([tolerance, kind, plus, minus, loss]) => ({
      tolerance: tolerance as string,
      kind: kind as "DLN",
      surface: 1,
      last_surface: null,
      limit: 5e-5,
      plus: 0.45 + (plus as number),
      minus: 0.45 + (minus as number),
      change_plus: plus as number,
      change_minus: minus as number,
      loss: loss as number,
    })),
    rss_increase: 0.09,
    predicted: {
      mean: 0.41,
      std: 0.04,
      percentiles: { "50.0": 0.42, "84.13": 0.37 },
      cumulative: { probability: [0, 0.5, 1], values: [0.5, 0.42, 0.2] },
      yield: 0.912,
    },
    predicted_fields: [],
    check: {
      builds: 20,
      failed: 0,
      failures: [],
      mean_difference: 0.001,
      rms_difference: 0.0021,
      relative_difference: 0.052,
      poor: false,
    },
    compensators: [],
    trials: 20000,
  });

  it("measures an MTF at the worst field, with a yield", async () => {
    const fetchMock = mockFetch(mtfResult());
    render(<LensTolerancePanel lens={makeLens()} displayUnit="mm" />);
    fireEvent.change(screen.getByLabelText("Metric property"), {
      target: { value: "mtf_average" },
    });
    // more is better: only a least value makes sense
    expect(screen.queryByLabelText("Metric maximum")).toBeNull();
    const frequency = screen.getByLabelText("Metric frequency");
    fireEvent.change(frequency, { target: { value: "40" } });
    fireEvent.blur(frequency);
    fireEvent.change(screen.getByLabelText("Metric field"), {
      target: { value: "worst" },
    });
    const minimum = screen.getByLabelText("Metric minimum");
    fireEvent.change(minimum, { target: { value: "0.3" } });
    fireEvent.blur(minimum);
    fireEvent.click(screen.getByText("Analyse with default tolerances"));
    await waitFor(() => screen.getByTestId("tolerance-result"));
    const body = JSON.parse(String(fetchMock.mock.calls[0][1]?.body));
    expect(body.metric).toMatchObject({
      kind: "mtf_average",
      frequency: 40,
      field: null,
      over_fields: "worst",
      minimum: 0.3,
    });

    const shown = screen.getByTestId("tolerance-result").textContent;
    expect(shown).toContain("MTF, average (40 cycles/mm), worst field");
    expect(shown).toContain("84 % of builds ≥");
    expect(shown).toContain("Yield (≥ 0.3000)");
    expect(shown).toContain("Builds at or above (%)");
    expect(screen.getByTestId("yield").textContent).toBe("91.2 %");
    const check = screen.getByTestId("estimate-check").textContent;
    expect(check).toContain("20 builds traced exactly it is off by 0.0021");
    expect(check).toContain("5 % of the spread");
    expect(check).not.toContain("poor");
    // ranked by what is lost, not by the size of the change
    const rows = screen
      .getByLabelText("Sensitivities")
      .querySelectorAll("tbody tr");
    expect(rows[0].textContent).toContain("DLT S1");
    expect(rows[0].textContent).toContain("-0.0300");
    expect(rows[1].textContent).toContain("+0.0800");
  });

  it("goes back to one field, and clears limits of another property", () => {
    render(<LensTolerancePanel lens={makeLens()} displayUnit="mm" />);
    const field = () =>
      screen.getByLabelText("Metric field") as HTMLSelectElement;
    expect(field().value).toBe("average");
    fireEvent.change(field(), { target: { value: "1" } });
    expect(field().value).toBe("1");
    const maximum = () =>
      screen.getByLabelText("Metric maximum") as HTMLInputElement;
    fireEvent.change(maximum(), { target: { value: "0.1" } });
    fireEvent.blur(maximum());
    expect(maximum().value).toBe("0.1");
    fireEvent.change(screen.getByLabelText("Metric property"), {
      target: { value: "efl" },
    });
    expect(screen.queryByLabelText("Metric field")).toBeNull();
    expect(maximum().value).toBe("");
  });

  it("sends limits and budget of a length in metres", async () => {
    const fetchMock = mockFetch(mtfResult());
    render(<LensTolerancePanel lens={makeLens()} displayUnit="mm" />);
    fireEvent.change(screen.getByLabelText("Metric property"), {
      target: { value: "spot_rms" },
    });
    const maximum = screen.getByLabelText("Metric maximum");
    fireEvent.change(maximum, { target: { value: "0.02" } });
    fireEvent.blur(maximum);
    fireEvent.change(screen.getByLabelText("Budget (mm)"), {
      target: { value: "0.005" },
    });
    fireEvent.click(screen.getByText("Analyse with default tolerances"));
    await waitFor(() => screen.getByTestId("tolerance-result"));
    const body = JSON.parse(String(fetchMock.mock.calls[0][1]?.body));
    expect(body.metric.maximum).toBeCloseTo(2e-5, 12);
    expect(body.rss_budget).toBeCloseTo(5e-6, 12);
  });

  it("says when the estimate is poor and which builds failed", async () => {
    const failures = [{ reason: "The ray misses surface 2", builds: 3 }];
    const result = mtfResult();
    result.check = {
      ...result.check!,
      failed: 3,
      failures,
      relative_difference: 0.6,
      poor: true,
    };
    mockFetch(result);
    render(<LensTolerancePanel lens={makeLens()} displayUnit="mm" />);
    fireEvent.click(screen.getByText("Analyse with default tolerances"));
    await waitFor(() => screen.getByTestId("tolerance-result"));
    const check = screen.getByTestId("estimate-check").textContent;
    expect(check).toContain("This estimate is poor.");
    expect(check).toContain("On 17 builds");
    expect(check).toContain("3 of 20 builds could not be measured");
    expect(check).toContain("3 × The ray misses surface 2");

    const fetchMock = mockFetch({
      trials: 47,
      failed_trials: 3,
      failures,
      values: [0.4, 0.35],
      mean: 0.38,
      std: 0.04,
      percentiles: { "50.0": 0.39, "84.13": 0.35 },
      yield: 0.88,
      yield_range: [0.762, 0.944],
    });
    fireEvent.click(screen.getByText("Check with Monte Carlo"));
    await waitFor(() => screen.getByTestId("monte-carlo-result"));
    // of the metric that was analysed
    const body = JSON.parse(String(fetchMock.mock.calls[0][1]?.body));
    expect(body.metric).toEqual(result.metric);
    const traced = screen.getByTestId("monte-carlo-result").textContent;
    expect(traced).toContain("Check (50 traced builds)");
    expect(traced).toContain("88.0 %");
    expect(traced).toContain("76.2 % to 94.4 %");
    expect(screen.getByTestId("failed-builds").textContent).toContain(
      "3 of 50 traced builds could not be measured",
    );
  });

  it("names the tolerances whose joint effect is not in the estimate", async () => {
    const whole = mtfResult();
    const all = whole.sensitivities.map((r) => r.tolerance);
    const note = async (without: string[] | undefined) => {
      mockFetch({ ...whole, without_cross_terms: without });
      const { unmount } = render(
        <LensTolerancePanel lens={makeLens()} displayUnit="mm" />,
      );
      fireEvent.click(screen.getByText("Analyse with default tolerances"));
      await waitFor(() => screen.getByTestId("tolerance-result"));
      const text = screen.queryByTestId("without-cross-terms")?.textContent;
      unmount();
      return text;
    };
    expect(all.length).toBeGreaterThan(1);
    expect(await note([])).toBeUndefined();
    expect(await note(undefined)).toBeUndefined(); // an older result
    expect(await note(all.slice(0, 1))).toContain(
      `leaves out how ${all[0]} acts together with the others.`,
    );
    expect(await note(all)).toContain("how the tolerances act together.");
  });

  /** Three zoom positions, of which the last is worst. */
  const zoomLens = (): LensData => ({
    ...makeLens(),
    configuration_names: ["wide", "middle", "tele"],
    zoom: [{ surface: 2, parameter: "thickness", values: [0.09, 0.08, 0.07] }],
  });
  const zoomResult = (): LensToleranceResult => {
    const one = mtfResult();
    const at = (k: number, nominal: number, passes: number) => ({
      ...one,
      configuration: k,
      name: ["wide", "middle", "tele"][k],
      nominal,
      predicted: { ...one.predicted, yield: passes },
      reduced_fields: k === 2 ? [3] : [],
      compensators: [],
    });
    return {
      ...one,
      nominal: 0.35,
      predicted: { ...one.predicted, yield: 0.805 },
      configurations: [0, 1, 2],
      sensitivities: one.sensitivities.map((r, k) => ({
        ...r,
        configuration: k ? 2 : 1,
      })),
      compensators: [
        {
          compensator: "back_focus",
          configuration: null,
          mean: 0,
          std: 1e-5,
          max_abs: 2e-5,
        },
      ],
      positions: [at(0, 0.45, 0.95), at(1, 0.4, 0.912), at(2, 0.35, 0.82)],
    };
  };

  it("tolerances all zoom positions with one focus, unless told otherwise", async () => {
    const fetchMock = mockFetch(zoomResult());
    render(
      <LensTolerancePanel
        lens={zoomLens()}
        displayUnit="mm"
        configuration={1}
      />,
    );
    const sent = (k: number) =>
      JSON.parse(String(fetchMock.mock.calls[k][1]?.body));
    const analyse = () =>
      fireEvent.click(screen.getByText("Analyse with default tolerances"));
    const done = () =>
      waitFor(() =>
        expect(
          screen.getByText("Analyse with default tolerances"),
        ).toBeTruthy(),
      );
    analyse();
    await waitFor(() => screen.getByTestId("tolerance-result"));
    expect(sent(0).configurations).toBe("all");
    expect(sent(0).compensators).toEqual([
      { kind: "back_focus", limit: null, per_position: false },
    ]);

    fireEvent.change(screen.getByLabelText("Focus is set"), {
      target: { value: "each" },
    });
    fireEvent.change(screen.getByLabelText("Metric position"), {
      target: { value: "2" },
    });
    fireEvent.change(screen.getByLabelText("Metric property"), {
      target: { value: "efl" },
    });
    await done();
    analyse();
    await done();
    expect(sent(1).compensators[0].per_position).toBe(true);
    expect(sent(1).metric.configuration).toBe(2);

    fireEvent.change(screen.getByLabelText("Positions toleranced"), {
      target: { value: "one" },
    });
    expect(screen.queryByLabelText("Focus is set")).toBeNull();
    expect(screen.queryByLabelText("Metric position")).toBeNull();
    analyse();
    await done();
    expect(sent(2).configurations).toBeNull();
    expect(sent(2).configuration).toBe(1);
    expect(sent(2).metric.configuration).toBeNull();
    expect(sent(2).compensators).toEqual([{ kind: "back_focus", limit: null }]);
  });

  it("shows the lens as a whole and each position", async () => {
    const fetchMock = mockFetch(zoomResult());
    render(<LensTolerancePanel lens={zoomLens()} displayUnit="mm" />);
    fireEvent.click(screen.getByText("Analyse with default tolerances"));
    await waitFor(() => screen.getByTestId("tolerance-result"));
    expect(screen.getByTestId("yield").textContent).toBe("80.5 %");
    expect(screen.getByRole("note").textContent).toContain("field 3 (tele)");
    expect(screen.getByTestId("refocus").textContent).toContain(
      "once for all positions",
    );
    const table = screen.getByLabelText("Results by position");
    expect(table.textContent).toContain("All positions0.3500");
    expect(table.textContent).toContain("80.5 %");
    expect(table.textContent).toContain("wide0.4500");
    const offenders = () =>
      screen.getByLabelText("Sensitivities").querySelectorAll("tbody tr");
    expect(offenders()[0].textContent).toContain("DLT S1");
    expect(offenders()[0].textContent).toContain("tele");
    expect(offenders()[1].textContent).toContain("middle");

    fireEvent.click(screen.getByRole("button", { name: "wide" }));
    expect(screen.getByTestId("yield").textContent).toBe("95.0 %");
    expect(offenders()[0].textContent).not.toContain("tele");

    const counted = {
      trials: 9,
      failed_trials: 1,
      failures: [{ reason: "tele: The ray misses surface 2", builds: 1 }],
      values: [0.4, 0.35],
      mean: 0.38,
      std: 0.04,
      percentiles: { "50.0": 0.39, "84.13": 0.35 },
      yield: 0.7,
      yield_range: [0.4, 0.9],
    };
    const mc = mockFetch({
      ...counted,
      positions: [0, 1, 2].map((k) => ({
        ...counted,
        configuration: k,
        yield: 0.9 - k / 10,
      })),
    });
    fireEvent.click(screen.getByText("Check with Monte Carlo"));
    await waitFor(() => screen.getByTestId("monte-carlo-result"));
    expect(
      JSON.parse(String(mc.mock.calls[mc.mock.calls.length - 1][1]?.body)),
    ).toMatchObject({
      configurations: "all",
      compensators: [{ per_position: false }],
    });
    expect(screen.getByTestId("monte-carlo-result").textContent).toContain(
      "90.0 %",
    );
    fireEvent.click(screen.getByRole("button", { name: "All positions" }));
    expect(screen.getByTestId("monte-carlo-result").textContent).toContain(
      "70.0 %",
    );
    expect(screen.getByTestId("failed-builds").textContent).toContain(
      "tele: The ray misses surface 2",
    );
    expect(fetchMock).toBeTruthy();
  });

  it("loads the default tolerances into an editable table", async () => {
    mockFetch({
      tolerances: [
        { kind: "DLF", surface: 1, limit: 3 },
        { kind: "BTX", surface: 1, last_surface: 2, limit: Math.PI / 10800 },
      ],
    });
    render(<LensTolerancePanel lens={makeLens()} displayUnit="mm" />);
    fireEvent.click(screen.getByText("Load default tolerances"));
    await waitFor(() => screen.getByLabelText("Tolerances"));
    expect(
      (screen.getByLabelText("BTX surface 1 limit") as HTMLInputElement).value,
    ).toBe("1");
    expect(screen.getByText("Analyse (2 tolerances)")).toBeTruthy();
  });

  it("adds an irregularity to the tolerances, in place of an earlier one", async () => {
    const plain = [{ kind: "DLF", surface: 1, limit: 3 }];
    const reply = (kind: string, limit: number) =>
      mockFetch({
        tolerances: [
          ...plain,
          { kind, surface: 1, limit },
          { kind, surface: 2, limit },
        ],
      });
    let fetchMock = reply("DFA", 1);
    render(<LensTolerancePanel lens={makeLens()} displayUnit="mm" />);
    const add = async (tolerances: number) => {
      fireEvent.click(screen.getByText("Add irregularity"));
      await waitFor(() =>
        screen.getByText(`Analyse (${tolerances} tolerances)`),
      );
      return JSON.parse(String(fetchMock.mock.calls[0][1]?.body));
    };
    // with none loaded, on top of the default ones
    expect(await add(3)).toMatchObject({ irregularity: 1 });
    const table = screen.getByLabelText("Tolerances");
    expect(table.textContent).toContain("Irregularity, astigmatic");
    const limit = (kind: string) =>
      screen.getByLabelText(`${kind} surface 2 limit`) as HTMLInputElement;
    expect(limit("DFA").value).toBe("1");
    expect(limit("DFA").parentElement?.textContent).toContain("fringes");

    // the other shape is one more
    fireEvent.change(screen.getByLabelText("Irregularity shape"), {
      target: { value: "DFS" },
    });
    const size = screen.getByLabelText("Irregularity (fringes)");
    fireEvent.change(size, { target: { value: "0.5" } });
    fetchMock = reply("DFS", 0.5);
    const body = await add(5);
    expect(body.symmetric_irregularity).toBe(0.5);
    expect(body.irregularity).toBeUndefined();

    // and once more takes the place of the first
    fireEvent.change(size, { target: { value: "0.25" } });
    fetchMock = reply("DFS", 0.25);
    fireEvent.click(screen.getByText("Add irregularity"));
    await waitFor(() => expect(limit("DFS").value).toBe("0.25"));
    expect(screen.getByText("Analyse (5 tolerances)")).toBeTruthy();
    expect(limit("DFA").value).toBe("1");

    fireEvent.change(size, { target: { value: "0" } });
    fireEvent.click(screen.getByText("Add irregularity"));
    expect(screen.getByRole("alert").textContent).toContain("more than 0");
  });

  it("says along which direction an irregularity does most harm", async () => {
    const result = mtfResult();
    const row = result.sensitivities[0];
    result.sensitivities = [
      { ...row, tolerance: "DFA S3", kind: "DFA", orientation: Math.PI / 4 },
      {
        ...row,
        tolerance: "DFA S4 (30 deg)",
        kind: "DFA",
        orientation: Math.PI / 6,
      },
      { ...row, tolerance: "DFS S3", kind: "DFS" },
    ];
    mockFetch(result);
    render(<LensTolerancePanel lens={makeLens()} displayUnit="mm" />);
    fireEvent.click(screen.getByText("Analyse with default tolerances"));
    await waitFor(() => screen.getByTestId("tolerance-result"));
    const names = [
      ...screen.getByLabelText("Sensitivities").querySelectorAll("tbody tr"),
    ].map((tr) => tr.querySelector("td")?.textContent);
    expect(names).toEqual(["DFA S3at 45°", "DFA S4 (30 deg)", "DFS S3"]);
  });
});
