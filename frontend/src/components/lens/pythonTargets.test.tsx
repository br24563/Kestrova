import { describe, it, expect, vi, afterEach, beforeEach } from "vitest";
import {
  render,
  screen,
  fireEvent,
  cleanup,
  waitFor,
  within,
} from "@testing-library/react";
import { useState } from "react";
import { LensDataEditor } from "./LensDataEditor";
import { newSurface } from "./lensEdit";
import { removePythonTarget, renamePythonTarget } from "./pythonTargets";
import type {
  LensData,
  MeritReport,
  OpticalSystem,
  PythonTarget,
} from "../../types";

const CODE = "def target(lens):\n    return lens.efl\n";
const HIDDEN = "def target(lens): # \u202e\n    return 1\n";

const lens = (python_targets: PythonTarget[]): LensData => ({
  name: "Singlet",
  surfaces: [
    {
      ...newSurface(),
      radius: 0.05,
      thickness: 0.004,
      material: "N-BK7",
      is_stop: true,
    },
    { ...newSurface(), radius: -0.05, thickness: 0.05 },
  ],
  object_distance: null,
  object_height: 0,
  field_angle: 0.1,
  entrance_pupil_diameter: 0.01,
  wavelengths: [587.5618e-9],
  first_surface_position: 0,
  analysis_settings: {
    num_rays: 11,
    ray_types: ["chief"],
    aperture_fraction: 1,
    wavelength: 587.5618e-9,
  },
  merit: {
    kind: "transverse",
    rings: 3,
    reference: "chief",
    image_weight: 1,
    operands: python_targets.map((t) => ({
      kind: "python",
      function: t.name,
      target: 0,
      weight: 1,
    })),
  },
  python_targets,
});

/** An engine that keeps approvals; `calls` are the requests it got. */
let calls: { path: string; body: { code?: string } }[];
let approved: Set<string>;
let merit: Partial<MeritReport>;

beforeEach(() => {
  calls = [];
  approved = new Set();
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit) => {
      const path = url.replace("/api", "");
      const body = JSON.parse(String(init.body));
      calls.push({ path, body });
      const status = (t: PythonTarget) => ({
        name: t.name,
        approved: approved.has(t.code),
        problem: t.code === HIDDEN ? "Line 1 has a character" : null,
      });
      let answer: unknown = {};
      if (path === "/python-targets/status")
        answer = { targets: body.targets.map(status) };
      if (path === "/python-targets/approve") approved.add(body.code);
      if (path === "/python-targets/withdraw") approved.delete(body.code);
      if (/approve|withdraw/.test(path)) answer = status(body);
      if (path === "/lens/merit") answer = merit;
      return new Response(JSON.stringify(answer), { status: 200 });
    }),
  );
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const sent = (path: string) =>
  calls.filter((c) => c.path === `/python-targets/${path}`);

/** The editor on a lens it can change; returns the lens it holds now. */
function edit(start: LensData) {
  const now = {
    lens: start,
    open: null as unknown as (next: LensData) => void,
  };
  function Host() {
    const [current, setCurrent] = useState(start);
    now.lens = current;
    now.open = setCurrent;
    return (
      <LensDataEditor
        lens={current}
        system={{ image_plane: { position: 0.05 } } as OpticalSystem}
        displayUnit="mm"
        dirty={false}
        onChange={setCurrent}
        onResolved={(r) => setCurrent(r.lens)}
        onImported={setCurrent}
        onUndo={() => {}}
        onRedo={() => {}}
      />
    );
  }
  render(<Host />);
  return now;
}

describe("a lens that brings Python code", () => {
  it("asks once, showing the code and what approving means", async () => {
    edit(lens([{ name: "mine", code: CODE }]));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByTestId("python-code-0").textContent).toBe(CODE);
    expect(dialog.textContent).toMatch(/all your rights/);
    expect(dialog.textContent).toMatch(/no sandbox/);
    expect(sent("approve")).toHaveLength(0);
    // the buttons come after all of the code
    const approve = within(dialog).getByText("Approve this code");
    const code = within(dialog).getByTestId("python-code-0");
    expect(
      code.compareDocumentPosition(approve) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();

    fireEvent.click(approve);
    await waitFor(() =>
      expect(screen.getByTestId("python-status-0").textContent).toBe(
        "Approved on this computer",
      ),
    );
    expect(sent("approve").map((c) => c.body.code)).toEqual([CODE]);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("stays usable when it is refused, and says what was not run", async () => {
    const now = edit(lens([{ name: "mine", code: CODE }]));
    fireEvent.click(await screen.findByText("Do not run it"));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(sent("approve")).toHaveLength(0);
    expect(screen.getByTestId("python-status-0").textContent).toMatch(
      /Not approved: not run/,
    );
    merit = {
      merit: null,
      configurations: [
        {
          configuration: 0,
          image_kind: "transverse",
          image_rms: 1e-5,
          image_contribution: 1e-10,
          operands: [
            {
              ...now.lens.merit!.operands[0],
              value: null,
              contribution: null,
              not_run: "has not been approved",
              index: 0,
            },
          ],
          merit: null as unknown as number,
        },
      ],
    };
    fireEvent.click(screen.getByText("Evaluate"));
    const cell = await screen.findByText("not run");
    expect(cell.title).toMatch(/approved/);
    expect(screen.getByTestId("merit-report").textContent).toMatch(
      /RMS spot 10.*merit unknown: a Python target was not run/,
    );
    // It is approved only where all of it is shown, changed here or not.
    const code = screen.getByLabelText("Python target 1 code");
    fireEvent.change(code, { target: { value: "x = 1\n" + CODE } });
    fireEvent.blur(code);
    await waitFor(() => expect(sent("status")).toHaveLength(2));
    expect(screen.queryByRole("dialog")).toBeNull();
    fireEvent.click(screen.getByText("Read and approve…"));
    expect(screen.getByRole("dialog").textContent).toMatch(/x = 1/);
    expect(sent("approve")).toHaveLength(0);
    fireEvent.click(screen.getByText("Do not run it"));
    now.open(lens([{ name: "mine", code: CODE }]));
    // the same code is not asked about again; other code is
    now.open({ ...now.lens, name: "again" });
    now.open(lens([{ name: "mine", code: CODE + "# changed\n" }]));
    const dialog = await screen.findByRole("dialog");
    expect(dialog.textContent).toMatch(/# changed/);
  });

  it("closes with Escape as a refusal", async () => {
    edit(lens([{ name: "mine", code: CODE }]));
    fireEvent.keyDown(await screen.findByRole("dialog"), { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(sent("approve")).toHaveLength(0);
  });

  it("does not ask about code approved before", async () => {
    approved.add(CODE);
    edit(lens([{ name: "mine", code: CODE }]));
    await screen.findByText("Approved on this computer");
    expect(screen.queryByRole("dialog")).toBeNull();
    fireEvent.click(screen.getByText("Withdraw approval"));
    await screen.findByText("Not approved: not run");
    expect(sent("withdraw")).toHaveLength(1);
  });

  it("does not offer to approve code that does not show", async () => {
    edit(
      lens([
        { name: "fair", code: CODE },
        { name: "foul", code: HIDDEN },
      ]),
    );
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByRole("alert").textContent).toMatch(
      /cannot be approved: Line 1/,
    );
    fireEvent.click(within(dialog).getByText("Approve this code"));
    await screen.findByText("Approved on this computer");
    expect(sent("approve").map((c) => c.body.code)).toEqual([CODE]);
  });
});

describe("writing a Python target", () => {
  it("is approved with the button beside it, and again after a change", async () => {
    const now = edit(lens([]));
    // the property is offered once there is a target to use
    fireEvent.click(screen.getByText("Add operand"));
    const property = () => screen.getByLabelText("Operand 1 property");
    expect(property().textContent).not.toMatch(/Python target/);
    fireEvent.click(screen.getByText("Add Python target"));
    await waitFor(() => expect(sent("status")).toHaveLength(1));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(sent("approve")).toHaveLength(0);
    fireEvent.change(property(), { target: { value: "python" } });
    expect(now.lens.merit?.operands[0]).toMatchObject({
      kind: "python",
      function: "target 1",
      field: null,
    });

    const code = screen.getByLabelText("Python target 1 code");
    const button = screen.getByText("Approve this code");
    fireEvent.change(code, { target: { value: CODE } });
    fireEvent.blur(code); // as pressing the button does
    // the button pressed is still the one on the page, so the click counts
    expect(screen.getByText("Approve this code")).toBe(button);
    fireEvent.click(button);
    await screen.findByText("Approved on this computer");
    expect(sent("approve").map((c) => c.body.code)).toEqual([CODE]);
    expect(now.lens.python_targets?.[0].code).toBe(CODE);

    fireEvent.change(code, { target: { value: CODE + "#" } });
    expect(screen.getByTestId("python-status-0").textContent).toMatch(
      /not run/,
    );
    fireEvent.blur(code);
    await waitFor(() =>
      expect(now.lens.python_targets?.[0].code).toBe(CODE + "#"),
    );
    expect(screen.getByTestId("python-status-0").textContent).toMatch(
      /not run/,
    );
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(sent("approve")).toHaveLength(1);
  });

  it("renames and removes it with what uses it", () => {
    const start: LensData = {
      ...lens([
        { name: "a", code: CODE },
        { name: "b", code: CODE },
      ]),
      constraints: [
        { kind: "python", function: "a", minimum: 1 },
        { kind: "efl", target: 1 },
      ],
    };
    const renamed = renamePythonTarget(start, 0, "c")!;
    expect(renamed.python_targets?.map((t) => t.name)).toEqual(["c", "b"]);
    expect(renamed.merit?.operands.map((o) => o.function)).toEqual(["c", "b"]);
    expect(renamed.constraints?.[0].function).toBe("c");
    expect(renamePythonTarget(start, 0, "b")).toBeNull();
    expect(renamePythonTarget(start, 0, "")).toBeNull();
    const removed = removePythonTarget(start, 0);
    expect(removed.python_targets?.map((t) => t.name)).toEqual(["b"]);
    expect(removed.merit?.operands.map((o) => o.function)).toEqual(["b"]);
    expect(removed.constraints?.map((c) => c.kind)).toEqual(["efl"]);
  });
});
