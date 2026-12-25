/**
 * Line and edge spread of a field point: the image of a thin line and of an
 * edge, tangential and sagittal. The Fourier transform of the line spread is
 * the OTF, whose modulus is the MTF tab's curve.
 */

import { useState } from "react";
import type { OpticalSystem } from "../../types";
import { analyzeLineSpread } from "../../api";
import { ExportButton } from "../ExportButton";
import { LinePlot, type PlotSeries } from "./LinePlot";
import { fieldCount } from "./MtfPlot";
import { useAnalysis } from "./useAnalysis";

const COLOR = "#2563eb";
/** Below this share of the diffraction-limited peak the limit is left out. */
const SHOW_LIMIT = 0.1;

export function LineSpreadPanel({ system }: { system: OpticalSystem }) {
  const [field, setField] = useState(0);
  const nFields = fieldCount(system);
  const f = Math.min(field, nFields - 1);
  const { data, error, loading } = useAnalysis(
    () => analyzeLineSpread(system, f),
    [system, f],
  );

  const x = data ? data.position_mm.map((v) => v * 1e3) : [];
  const peak = data ? Math.max(...data.diffraction_limit) : 1;
  const relative = (values: number[]) => values.map((v) => v / peak);
  const limit =
    data !== null &&
    Math.max(data.peak_ratio.tangential, data.peak_ratio.sagittal) > SHOW_LIMIT;
  const pair = (t: number[], s: number[]): PlotSeries[] => [
    { label: "Tangential", color: COLOR, x, y: t },
    { label: "Sagittal", color: COLOR, x, y: s, dashed: true },
  ];
  const line: PlotSeries[] = data
    ? [
        ...pair(relative(data.tangential), relative(data.sagittal)),
        ...(limit
          ? [
              {
                label: "Diffraction limit",
                color: "#9ca3af",
                x,
                y: relative(data.diffraction_limit),
                dashed: true,
              },
            ]
          : []),
      ]
    : [];
  const top = Math.max(
    0,
    ...line.flatMap((s) => s.y.filter((v): v is number => v !== null)),
  );
  // only as wide as the line is above 1 % of its peak
  const own = Math.max(0, ...line.slice(0, 2).flatMap((s) => s.y as number[]));
  const lit = x.filter((_, i) =>
    line.slice(0, 2).some((s) => (s.y[i] ?? 0) >= 0.01 * own),
  );
  const cropped = line.map((s) => ({
    ...s,
    y: s.y.map((v, i) =>
      x[i] >= lit[0] && x[i] <= lit[lit.length - 1] ? v : null,
    ),
  }));
  const width = (v: number | null) =>
    v === null ? "—" : `${(v * 1e3).toPrecision(3)} µm`;

  return (
    <div className="p-4 space-y-4 text-xs">
      <div className="flex flex-wrap items-center gap-3">
        <h3 className="text-sm font-semibold text-gray-700 mr-auto">
          Line and edge spread (wavelength-weighted)
        </h3>
        <label className="flex items-center gap-1 text-gray-600">
          Field
          <select
            aria-label="Line spread field"
            value={f}
            onChange={(e) => setField(parseInt(e.target.value, 10))}
            className="border border-gray-200 rounded px-1 py-0.5"
          >
            {Array.from({ length: nFields }, (_, k) => (
              <option key={k} value={k}>
                {k + 1}
              </option>
            ))}
          </select>
        </label>
      </div>
      {error && (
        <p className="text-red-500" role="alert">
          {error}
        </p>
      )}
      {loading && !data && <p className="text-gray-400">Computing...</p>}
      {data && !data.resolved && (
        <p className="text-amber-700" data-testid="line-spread-rays">
          The aberrations are too large for a diffraction calculation, so these
          are the spreads of the rays. They agree with the MTF at low
          frequencies only.
        </p>
      )}
      {data && (
        <>
          <table data-testid="line-spread-stats">
            <thead>
              <tr className="text-left text-gray-500 border-b border-gray-200">
                <th />
                <th className="pr-4 font-medium">Full width at half maximum</th>
                <th className="font-medium">Peak against the limit</th>
              </tr>
            </thead>
            <tbody>
              {(["tangential", "sagittal"] as const).map((d) => (
                <tr key={d}>
                  <td className="pr-4 text-gray-600 capitalize">{d}</td>
                  <td className="pr-4 font-mono">{width(data.fwhm_mm[d])}</td>
                  <td className="font-mono">{data.peak_ratio[d].toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <section>
            <div className="flex justify-between items-center">
              <h4 className="font-medium text-gray-700">Line spread</h4>
              <ExportButton svgId="line-spread" filename="line-spread" />
            </div>
            <LinePlot
              id="line-spread"
              series={cropped}
              xDomain={
                lit.length > 1 ? [lit[0], lit[lit.length - 1]] : undefined
              }
              xLabel="Position from the chief ray (µm)"
              yLabel="Relative to the limit's peak"
              yDomain={[0, limit ? Math.max(1, top) : top * 1.05 || 1]}
            />
          </section>
          <section>
            <div className="flex justify-between items-center">
              <h4 className="font-medium text-gray-700">Edge spread</h4>
              <ExportButton svgId="edge-spread" filename="edge-spread" />
            </div>
            <LinePlot
              id="edge-spread"
              series={pair(data.edge.tangential, data.edge.sagittal)}
              xLabel="Position from the chief ray (µm)"
              yLabel="Energy fraction"
              yDomain={[0, 1]}
            />
          </section>
        </>
      )}
    </div>
  );
}
