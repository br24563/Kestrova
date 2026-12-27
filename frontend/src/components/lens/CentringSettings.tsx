/**
 * What is centred when a lens is built: elements and mirrors that are moved
 * sideways or tilted, and the image plane that is tilted, to undo errors.
 * Each is adjusted in two directions, along or about x and y.
 */

import { useState } from "react";
import type { LensCompensator, LensData, LengthUnit } from "../../types";
import { LENGTH_UNIT_LABELS, toMeters } from "../../types";

export type CentringKind = "decenter" | "tilt" | "image_tilt";

/** One adjustment; `limit` as typed (arcmin for a tilt; empty: free). */
export interface Centring {
  kind: CentringKind;
  surface: number | null;
  last_surface: number | null;
  limit: string;
}

export const ARCMIN = Math.PI / (180 * 60);

const KIND_LABELS: Record<CentringKind, string> = {
  decenter: "Decenter",
  tilt: "Tilt",
  image_tilt: "Tilt of the image plane",
};

/** (first, last surface) of what can be moved: each element of glass, cemented
 * ones as one, and each mirror (as optics/tolerancing.py finds them). */
export function movable(lens: LensData): [number, number][] {
  const out: [number, number][] = [];
  let start: number | null = null;
  lens.surfaces.forEach((s, i) => {
    if (s.surface_type === "coordinate_break") return;
    if (s.material === "MIRROR") {
      if (start === null) out.push([i, i]);
    } else if (s.material != null) {
      start ??= i;
    } else if (start !== null) {
      out.push([start, i]);
      start = null;
    }
  });
  return out.filter(
    ([a, b]) =>
      a === b ||
      lens.surfaces.slice(a, b + 1).every((s) => s.material !== "MIRROR"),
  );
}

const span = (a: number, b: number) => (a === b ? `${a}` : `${a}–${b}`);

/** As compensators of the API; null where a limit is not a number above 0. */
export function centringCompensators(
  rows: Centring[],
  unit: LengthUnit,
): LensCompensator[] | null {
  const out: LensCompensator[] = [];
  for (const row of rows) {
    const text = row.limit.trim();
    const v = Number(text);
    if (text !== "" && !(Number.isFinite(v) && v > 0)) return null;
    out.push({
      kind: row.kind,
      ...(row.surface !== null && {
        surface: row.surface,
        last_surface: row.last_surface,
      }),
      limit:
        text === ""
          ? null
          : row.kind === "decenter"
            ? toMeters(v, unit)
            : v * ARCMIN,
    });
  }
  return out;
}

interface Props {
  lens: LensData;
  displayUnit: LengthUnit;
  rows: Centring[];
  onChange: (rows: Centring[]) => void;
}

export function CentringSettings({ lens, displayUnit, rows, onChange }: Props) {
  const parts = movable(lens);
  const [chosen, setChosen] = useState("");
  const [kind, setKind] = useState<"decenter" | "tilt">("decenter");
  const image = chosen === "image" || parts.length === 0;
  const part = parts.find(([a, b]) => `${a}-${b}` === chosen) ?? parts[0];

  const add = () => {
    const row: Centring =
      image || !part
        ? { kind: "image_tilt", surface: null, last_surface: null, limit: "" }
        : { kind, surface: part[0], last_surface: part[1], limit: "" };
    const same = (r: Centring) =>
      r.kind === row.kind &&
      r.surface === row.surface &&
      r.last_surface === row.last_surface;
    if (!rows.some(same)) onChange([...rows, row]);
  };
  const set = (k: number, patch: Partial<Centring>) =>
    onChange(rows.map((r, i) => (i === k ? { ...r, ...patch } : r)));
  const last = lens.surfaces.length - 1;

  return (
    <div className="mb-2 flex flex-wrap items-center gap-2 text-gray-600">
      <span title="Adjustments made when the lens is built, besides the focus: each build is centred for the least RMS wavefront error over the field on all sides of the axis">
        Centring
      </span>
      {rows.map((r, k) => {
        const name = `${KIND_LABELS[r.kind]}${r.surface === null ? "" : ` ${span(r.surface, r.last_surface ?? r.surface)}`}`;
        return (
          <span
            key={k}
            data-testid="centring"
            className="flex items-center gap-1 border border-gray-200 rounded px-1 py-0.5"
          >
            {KIND_LABELS[r.kind]}
            {r.surface !== null && (
              <>
                {" "}
                of surface {r.surface} to
                <select
                  aria-label={`${name} last surface`}
                  title="The last surface that moves with the first: more than one element moves as a group"
                  value={r.last_surface ?? r.surface}
                  onChange={(e) =>
                    set(k, { last_surface: Number(e.target.value) })
                  }
                  className="py-0.5 bg-transparent"
                >
                  {Array.from(
                    { length: last - r.surface + 1 },
                    (_, i) => (r.surface ?? 0) + i,
                  ).map((i) => (
                    <option key={i} value={i}>
                      {i}
                    </option>
                  ))}
                </select>
              </>
            )}
            <span>±</span>
            <input
              aria-label={`${name} limit`}
              value={r.limit}
              onChange={(e) => set(k, { limit: e.target.value })}
              placeholder="free"
              className="w-14 px-1 border border-gray-200 rounded text-right"
            />
            {r.kind === "decenter" ? LENGTH_UNIT_LABELS[displayUnit] : "arcmin"}
            <button
              onClick={() => onChange(rows.filter((_, i) => i !== k))}
              aria-label={`Remove ${name}`}
              className="text-gray-400 hover:text-red-600"
            >
              ✕
            </button>
          </span>
        );
      })}
      <span className="flex items-center gap-1">
        <button
          onClick={add}
          className="px-2 py-0.5 border border-gray-300 rounded hover:bg-gray-50"
          title="A shop moves an element sideways or tilts it until the image is best, in two directions"
        >
          Add
        </button>
        {!image && (
          <select
            aria-label="Centring adjustment"
            value={kind}
            onChange={(e) => setKind(e.target.value as "decenter" | "tilt")}
            className="py-0.5 border border-gray-200 rounded bg-white"
          >
            <option value="decenter">decenter</option>
            <option value="tilt">tilt</option>
          </select>
        )}
        <select
          aria-label="What is centred"
          value={image ? "image" : `${part?.[0]}-${part?.[1]}`}
          onChange={(e) => setChosen(e.target.value)}
          className="py-0.5 border border-gray-200 rounded bg-white"
        >
          {parts.map(([a, b]) => (
            <option key={a} value={`${a}-${b}`}>
              {a === b ? `mirror ${a}` : `element ${a}–${b}`}
            </option>
          ))}
          <option value="image">tilt of the image plane</option>
        </select>
      </span>
    </div>
  );
}
