import { describe, it, expect, vi, afterEach } from "vitest";
import {
  render,
  screen,
  fireEvent,
  waitFor,
  cleanup,
} from "@testing-library/react";
import { GlassCatalogsPanel } from "./GlassCatalogsPanel";
import { materialLabel } from "./lensEdit";

const catalog = {
  name: "MINE",
  glasses: [
    {
      name: "MELT7",
      material: "GLASS:MELT7:TABLE:0.5876=1.618:",
      nd: 1.618,
      vd: 63.25,
      range_um: [0.4, 0.7],
      built_in: false,
    },
    {
      name: "N-BK7",
      material: "GLASS:N-BK7:AGF5:1.6,0,0:",
      nd: null,
      vd: null,
      range_um: null,
      built_in: true,
    },
  ],
};

function reply(body: unknown, status = 200): Response {
  const response = {
    ok: status < 400,
    status,
    statusText: "",
    json: async () => body,
  } as Response;
  response.clone = () => response;
  return response;
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("materialLabel", () => {
  it("shows a user glass by its name alone", () => {
    expect(materialLabel("GLASS:MELT 7:TABLE:0.5876=1.618:")).toBe("MELT 7");
    expect(materialLabel("N-BK7")).toBe("N-BK7");
    expect(materialLabel("MODEL:1.62:36.3")).toBe("MODEL:1.62:36.3");
    expect(materialLabel(null)).toBe("");
  });
});

describe("GlassCatalogsPanel", () => {
  it("imports a catalog, lists what to type and removes it", async () => {
    let stored: unknown[] = [];
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      if (init?.method === "POST") {
        stored = [catalog];
        return reply({ ...catalog, warnings: ["BAD left out: no data"] });
      }
      if (init?.method === "DELETE") {
        stored = [];
        return reply({ removed: "MINE" });
      }
      return reply({ catalogs: stored });
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<GlassCatalogsPanel disabled={false} />);
    expect(fetchMock).not.toHaveBeenCalled(); // only once it is opened

    fireEvent.click(screen.getByText("My glass catalogs"));
    await screen.findByText(/No catalogs yet/);

    fireEvent.change(screen.getByLabelText("Glass catalog file"), {
      target: { files: [new File(["NM"], "mine.agf")] },
    });
    await screen.findByText("MELT7");
    expect(screen.getByText("1.61800")).toBeTruthy();
    expect(screen.getByText("BAD left out: no data")).toBeTruthy();
    // Kestrova's own N-BK7 wins, so the catalog must be named
    expect(screen.getByText("N-BK7_MINE")).toBeTruthy();

    fireEvent.change(screen.getByLabelText("Find a glass"), {
      target: { value: "melt" },
    });
    expect(screen.queryByText("N-BK7_MINE")).toBeNull();

    fireEvent.click(screen.getByLabelText("Remove catalog MINE"));
    await screen.findByText(/No catalogs yet/);
  });

  it("says why a file was refused", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) =>
        init?.method === "POST"
          ? reply({ detail: "it is not an AGF glass catalog" }, 400)
          : reply({ catalogs: [] }),
      ),
    );
    render(<GlassCatalogsPanel disabled={false} />);
    fireEvent.click(screen.getByText("My glass catalogs"));
    await screen.findByText(/No catalogs yet/);
    fireEvent.change(screen.getByLabelText("Glass catalog file"), {
      target: { files: [new File(["x"], "x.agf")] },
    });
    await waitFor(() =>
      expect(screen.getByRole("alert").textContent).toContain(
        "not an AGF glass catalog",
      ),
    );
  });
});
