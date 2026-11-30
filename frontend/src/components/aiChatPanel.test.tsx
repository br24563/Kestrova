import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import {
  render,
  screen,
  fireEvent,
  waitFor,
  cleanup,
} from "@testing-library/react";
import { AIChatPanel } from "./AIChatPanel";
import { newSurface } from "./lens/lensEdit";
import type { LensData } from "../types";

beforeEach(() => {
  vi.restoreAllMocks();
});
afterEach(cleanup);

const lens: LensData = {
  name: "Singlet",
  surfaces: [
    {
      ...newSurface(),
      radius: 0.1,
      thickness: 0.005,
      material: "N-BK7",
      semi_diameter: 0.01,
      is_stop: true,
    },
    { ...newSurface(), radius: -0.1, thickness: 0.09 },
  ],
  object_distance: null,
  object_height: 0,
  field_angle: 0,
  entrance_pupil_diameter: null,
  wavelengths: [587.56e-9],
  first_surface_position: 0,
  analysis_settings: {
    num_rays: 11,
    ray_types: ["chief"],
    aperture_fraction: 1,
    wavelength: 587.56e-9,
  },
};

function respond(body: unknown) {
  return { ok: true, status: 200, json: async () => body } as Response;
}

function mockBackend(commandReply: Record<string, unknown>) {
  const command = {
    action: "set_parameter",
    surface: 1,
    parameter: "radius",
    value: -0.2,
  };
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input);
    if (url.endsWith("/ai/provider"))
      return respond({ use_ollama: false, model: "", ollama_url: "" });
    if (url.endsWith("/ai/interpret"))
      return respond({
        commands: [command],
        message: "Interpreted 1 command(s).",
      });
    return respond(commandReply);
  });
}

function send(text: string) {
  fireEvent.change(screen.getByPlaceholderText(/change the lens/i), {
    target: { value: text },
  });
  fireEvent.click(screen.getByRole("button", { name: "Send" }));
}

describe("AIChatPanel", () => {
  it("sends the lens and puts an edited lens into the editor", async () => {
    const edited = {
      ...lens,
      surfaces: [lens.surfaces[0], { ...lens.surfaces[1], radius: -0.2 }],
    };
    const system = { components: [{ id: "s1" }] };
    const fetchMock = mockBackend({
      lens: edited,
      system,
      changed: true,
      warnings: [],
      result: null,
      message: "Set surface 1 radius to -200 mm.",
    });
    const onLensUpdate = vi.fn();
    render(<AIChatPanel lens={lens} onLensUpdate={onLensUpdate} />);
    send("set radius of surface 1 to -200 mm");

    await waitFor(() => expect(onLensUpdate).toHaveBeenCalledTimes(1));
    expect(onLensUpdate).toHaveBeenCalledWith(edited, system);
    expect(
      await screen.findByText(/Set surface 1 radius to -200 mm/),
    ).toBeTruthy();

    const interpret = fetchMock.mock.calls.find(([u]) =>
      String(u).endsWith("/ai/interpret"),
    );
    expect(JSON.parse(String(interpret?.[1]?.body)).lens).toEqual(lens);
  });

  it("leaves the editor alone after a read-only command", async () => {
    mockBackend({
      lens,
      system: { components: [] },
      changed: false,
      warnings: ["[warning] vignetting"],
      result: { efl: 0.1 },
      message: "Analysis: EFL 100 mm.",
    });
    const onLensUpdate = vi.fn();
    render(<AIChatPanel lens={lens} onLensUpdate={onLensUpdate} />);
    send("analyze");

    expect(await screen.findByText(/Analysis: EFL 100 mm/)).toBeTruthy();
    expect(screen.getByText(/Warning: \[warning\] vignetting/)).toBeTruthy();
    expect(onLensUpdate).not.toHaveBeenCalled();
  });

  it("asks for a lens when there is none", () => {
    mockBackend({});
    render(<AIChatPanel lens={null} onLensUpdate={vi.fn()} />);
    expect(
      screen.getByText(/Open a lens in the Lens Data Editor/),
    ).toBeTruthy();
    expect(
      (screen.getByPlaceholderText(/change the lens/i) as HTMLInputElement)
        .disabled,
    ).toBe(true);
  });
});
