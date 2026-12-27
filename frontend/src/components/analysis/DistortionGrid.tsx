/**
 * Distortion grid: the chief-ray image of a square grid of field points
 * (blue) against the ideal image (grey) in the paraxial image plane, with
 * the displacements exaggerated by a chosen factor.
 */

import { useState } from "react";
import type { OpticalSystem } from "../../types";
import { analyzeDistortionGrid, type GridReference } from "../../api";
import { ExportButton } from "../ExportButton";
import { useAnalysis } from "./useAnalysis";

const SIZE = 340;
const FACTORS = [1, 5, 10, 20];
type Point = [number, number];

/** The real points with their displacements from the ideal ones magnified. */
export function exaggerate(
  ideal: Point[],
  real: (Point | null)[],
  factor: number,
): (Point | null)[] {
  return real.map((p, i) =>
    p
      ? [
          ideal[i][0] + factor * (p[0] - ideal[i][0]),
          ideal[i][1] + factor * (p[1] - ideal[i][1]),
        ]
      : null,
  );
}

/** Path through the rows and columns of n by n points, broken at gaps. */
export function gridPath(
  points: (Point | null)[],
  n: number,
  map: (p: Point) => Point,
): string {
  let d = "";
  const line = (index: (j: number) => number) => {
    let pen = false;
    for (let j = 0; j < n; j++) {
      const p = points[index(j)];
      if (p) {
        const [x, y] = map(p);
        d += `${pen ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`;
      }
      pen = p !== null;
    }
  };
  for (let i = 0; i < n; i++) {
    line((j) => i * n + j);
    line((j) => j * n + i);
  }
  return d;
}

export function DistortionGrid({
  system,
  angular,
  wide = false,
}: {
  system: OpticalSystem;
  /** The object is at infinity, so an f-θ image can be the ideal one. */
  angular: boolean;
  /** The full field is 90 degrees or more, so an f-θ image must be. */
  wide?: boolean;
}) {
  const [factor, setFactor] = useState(1);
  const [wanted, setWanted] = useState<GridReference>("paraxial");
  const reference = wide ? "f_theta" : angular ? wanted : "paraxial";
  const { data, error, loading } = useAnalysis(
    () => analyzeDistortionGrid(system, reference),
    [system, reference],
  );

  const real = data ? exaggerate(data.ideal_mm, data.real_mm, factor) : [];
  const reach = data
    ? 1.06 *
      (Math.max(
        ...[...data.ideal_mm, ...real].flatMap((p) =>
          p ? p.map(Math.abs) : [],
        ),
      ) || 1)
    : 1;
  const map = ([x, y]: Point): Point => [
    (SIZE / 2) * (1 + x / reach),
    (SIZE / 2) * (1 - y / reach),
  ];
  const at = data?.max_distortion_at_mm;

  return (
    <section data-testid="distortion-grid">
      <div className="flex flex-wrap items-center gap-3 text-gray-600">
        <h4 className="font-medium text-gray-700 mr-auto">Distortion grid</h4>
        {angular && (
          <label className="flex items-center gap-1">
            Ideal image
            <select
              aria-label="Ideal image"
              value={reference}
              onChange={(e) => setWanted(e.target.value as GridReference)}
              className="border border-gray-200 rounded px-1 py-0.5"
            >
              {!wide && <option value="paraxial">Paraxial (f·tan θ)</option>}
              <option value="f_theta">F-θ</option>
            </select>
          </label>
        )}
        <label className="flex items-center gap-1">
          Exaggeration
          <select
            aria-label="Distortion exaggeration"
            value={factor}
            onChange={(e) => setFactor(parseInt(e.target.value, 10))}
            className="border border-gray-200 rounded px-1 py-0.5"
          >
            {FACTORS.map((v) => (
              <option key={v} value={v}>
                {v}×
              </option>
            ))}
          </select>
        </label>
        <ExportButton svgId="distortion-grid" filename="distortion-grid" />
      </div>
      {error && (
        <p className="text-red-500" role="alert">
          {error}
        </p>
      )}
      {loading && !data && <p className="text-gray-400">Computing...</p>}
      {data && (
        <>
          <svg
            id="distortion-grid"
            width={SIZE}
            height={SIZE}
            className="mx-auto block"
            xmlns="http://www.w3.org/2000/svg"
          >
            <rect width={SIZE} height={SIZE} fill="#fafafa" stroke="#d1d5db" />
            <path
              d={gridPath(data.ideal_mm, data.points, map)}
              fill="none"
              stroke="#9ca3af"
              strokeWidth={1}
            />
            <path
              d={gridPath(real, data.points, map)}
              fill="none"
              stroke="#2563eb"
              strokeWidth={1.5}
            />
            {real.map((p, i) => {
              if (!p) return null;
              const [cx, cy] = map(p);
              const [x, y] = data.real_mm[i]!;
              const d = data.distortion[i];
              return (
                <circle
                  key={i}
                  cx={cx}
                  cy={cy}
                  r={data.blocked[i] ? 4 : 5}
                  fill={data.blocked[i] ? "#fafafa" : "transparent"}
                  stroke={data.blocked[i] ? "#2563eb" : "none"}
                >
                  <title>
                    {`(${x.toFixed(4)}, ${y.toFixed(4)}) mm${
                      d === null ? "" : `, distortion ${(d * 100).toFixed(3)} %`
                    }${data.blocked[i] ? ", blocked by an aperture" : ""}`}
                  </title>
                </circle>
              );
            })}
          </svg>
          <div className="flex flex-wrap gap-3 mt-1 justify-center">
            <span className="flex items-center gap-1">
              <span
                className="inline-block w-4"
                style={{ borderTop: "2px solid #9ca3af" }}
              />
              Ideal
            </span>
            <span className="flex items-center gap-1">
              <span
                className="inline-block w-4"
                style={{ borderTop: "2px solid #2563eb" }}
              />
              Real chief rays
              {factor > 1 ? `, displacements ${factor}× too large` : ""}
            </span>
          </div>
          <p
            className="text-center text-gray-700 mt-1"
            data-testid="distortion-grid-maximum"
          >
            {data.max_distortion === null
              ? "No distortion can be given."
              : `Largest distortion ${data.max_distortion > 0 ? "+" : ""}${(
                  data.max_distortion * 100
                ).toFixed(3)} %${
                  at
                    ? ` at an ideal image point (${at[0].toFixed(3)}, ${at[1].toFixed(3)}) mm`
                    : ""
                }`}
          </p>
          {data.failed_count + data.blocked_count > 0 && (
            <p
              className="text-center text-amber-700"
              data-testid="distortion-grid-lost"
            >
              {[
                data.failed_count &&
                  `Chief rays left out because they cannot be traced: ${data.failed_count}`,
                data.blocked_count &&
                  `Chief rays blocked by an aperture (circles): ${data.blocked_count}`,
              ]
                .filter(Boolean)
                .join("; ")}
              .
            </p>
          )}
          <p className="text-center text-gray-500">
            In the paraxial image plane at {(data.wavelength * 1e9).toFixed(1)}{" "}
            nm; the corners are the full field.
          </p>
        </>
      )}
    </section>
  );
}
