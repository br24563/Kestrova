import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, fireEvent, cleanup } from "@testing-library/react";
import { MeritPanel } from "./MeritPanel";
import { ConstraintsEditor } from "./ConstraintsEditor";
import { deleteSurface, insertSurface, newSurface } from "./lensEdit";
import type { LensConstraint, LensData, Operand } from "../../types";

afterEach(cleanup);

const lens: LensData = {
  name: "Singlet",
  surfaces: [
    { ...newSurface(), radius: 0.05, thickness: 0.004, material: "N-BK7" },
    { ...newSurface(), radius: -0.05, thickness: 0.01 },
    { ...newSurface(), thickness: 0.08, semi_diameter: 0.006, is_stop: true },
  ],
  object_distance: null,
  object_height: 0,
  field_angle: 0.1,
  entrance_pupil_diameter: null,
  wavelengths: [486.1327e-9, 587.5618e-9],
  first_surface_position: 0,
  analysis_settings: {
    num_rays: 11,
    ray_types: ["chief"],
    aperture_fraction: 1,
    wavelength: 587.5618e-9,
  },
};

const withOperands = (operands: Operand[]): LensData => ({
  ...lens,
  merit: {
    kind: "transverse",
    rings: 3,
    reference: "chief",
    image_weight: 1,
    operands,
  },
});

/** The merit panel on one operand; returns the operand after the last edit. */
function renderOperand(operand: Partial<Operand> & Pick<Operand, "kind">) {
  const onChange = vi.fn();
  render(
    <MeritPanel
      lens={withOperands([{ target: 0, weight: 1, ...operand }])}
      displayUnit="mm"
      busy={false}
      onChange={onChange}
    />,
  );
  return () => onChange.mock.lastCall?.[0].merit.operands[0] as Operand;
}

const choose = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });

function commit(label: string, text: string) {
  const input = screen.getByLabelText(label) as HTMLInputElement;
  fireEvent.change(input, { target: { value: text } });
  fireEvent.blur(input);
  return input;
}

describe("settings of a target", () => {
  it("sets the surface, field, wavelength and pupil point of a ray", () => {
    const edited = renderOperand({ kind: "ray_y" });
    choose("Operand 1 surface", "0");
    expect(edited()).toMatchObject({ kind: "ray_y", surface: 0 });
    choose("Operand 1 surface", "none"); // the image
    expect(edited().surface).toBeNull();
    choose("Operand 1 field", "1");
    expect(edited().field).toBe(1);
    choose("Operand 1 wavelength", "0");
    expect(edited().wavelength).toBe(0);
    commit("Operand 1 pupil y", "-0.7");
    expect(edited().pupil_y).toBe(-0.7);
  });

  it("refuses a pupil point outside the stop", () => {
    const edited = renderOperand({ kind: "ray_x", pupil_x: 0.8 });
    expect(commit("Operand 1 pupil y", "0.7").value).toBe("0");
    expect(edited()).toBeUndefined();
    commit("Operand 1 pupil y", "0.6");
    expect(edited().pupil_y).toBe(0.6);
  });

  it("sets the frequency of an MTF, which must be positive", () => {
    const edited = renderOperand({ kind: "mtf_sagittal", frequency: 50 });
    expect(commit("Operand 1 frequency", "0").value).toBe("50");
    expect(edited()).toBeUndefined();
    commit("Operand 1 frequency", "80");
    expect(edited().frequency).toBe(80);
    expect(screen.queryByLabelText("Operand 1 pupil y")).toBeNull();
  });

  it("sets the Zernike term, named as the wavefront analysis orders them", () => {
    const edited = renderOperand({ kind: "zernike", term: 4 });
    const term = screen.getByLabelText("Operand 1 term") as HTMLSelectElement;
    expect(term.options).toHaveLength(37);
    expect(term.selectedOptions[0].textContent).toBe("Z4 defocus");
    choose("Operand 1 term", "11");
    expect(edited().term).toBe(11);
  });

  it("gives a new property its settings and clears those it does not take", () => {
    const edited = renderOperand({
      kind: "ray_y",
      surface: 1,
      field: 1,
      wavelength: 0,
      pupil_y: 0.7,
      target: 0.002,
    });
    choose("Operand 1 property", "ray_incidence");
    expect(edited()).toMatchObject({ surface: 1, pupil_y: 0.7, wavelength: 0 });
    choose("Operand 1 property", "mtf_average");
    expect(edited()).toEqual({
      kind: "mtf_average",
      surface: null,
      field: 1,
      wavelength: 0,
      pupil_x: null,
      pupil_y: null,
      frequency: 50,
      term: null,
      function: null,
      target: 1,
      weight: 1,
    });
    choose("Operand 1 property", "zernike");
    expect(edited()).toMatchObject({ term: 4, frequency: null, target: 0 });
    choose("Operand 1 property", "efl");
    expect(edited()).toMatchObject({ field: null, wavelength: null });
    choose("Operand 1 property", "center_thickness");
    expect(edited()).toMatchObject({ surface: 1, pupil_y: null });
  });

  it("shows angles in degrees and positions in the display unit", () => {
    const edited = renderOperand({
      kind: "ray_incidence",
      target: Math.PI / 6,
    });
    const target = screen.getByLabelText("Operand 1 target");
    expect((target as HTMLInputElement).value).toBe("30");
    commit("Operand 1 target", "45");
    expect(edited().target).toBeCloseTo(Math.PI / 4, 12);
  });

  it("is the same in the constraint table", () => {
    const onChange = vi.fn();
    const constraint: LensConstraint = {
      kind: "mtf_tangential",
      frequency: 40,
      minimum: 0.5,
      configuration: 0,
    };
    render(
      <ConstraintsEditor
        lens={{ ...lens, constraints: [constraint] }}
        displayUnit="mm"
        statuses={null}
        busy={false}
        onChange={onChange}
        onCheck={vi.fn()}
      />,
    );
    commit("Constraint 1 frequency", "60");
    expect(onChange.mock.calls[0][0][0]).toEqual({
      ...constraint,
      frequency: 60,
    });
    choose("Constraint 1 property", "ray_y");
    expect(onChange.mock.calls[1][0][0]).toMatchObject({
      kind: "ray_y",
      frequency: null,
      minimum: 0.5,
      configuration: 0,
    });
  });
});

describe("targets when rows change", () => {
  const base: LensData = {
    ...withOperands([
      { kind: "ray_y", surface: 0, target: 0, weight: 1 },
      { kind: "ray_y", surface: 1, target: 0, weight: 1 },
      { kind: "ray_y", surface: null, target: 0, weight: 1 },
    ]),
    constraints: [{ kind: "center_thickness", surface: 1, minimum: 0.001 }],
  };
  const surfaces = (l: LensData) => [
    l.merit?.operands.map((o) => o.surface),
    l.constraints?.map((c) => c.surface),
  ];

  it("stay on their surfaces when one is inserted", () => {
    expect(surfaces(insertSurface(base, 1))).toEqual([[0, 2, null], [2]]);
  });

  it("go with a deleted surface", () => {
    expect(surfaces(deleteSurface(base, 0))).toEqual([[0, null], [0]]);
    expect(surfaces(deleteSurface(base, 1))).toEqual([[0, null], []]);
  });

  it("are not invented for a lens without any", () => {
    const out = insertSurface(lens, 0);
    expect("merit" in out || "constraints" in out).toBe(false);
  });
});
