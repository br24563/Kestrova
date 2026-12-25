/**
 * Beam footprints: where the rays of the chosen fields and wavelengths meet
 * one surface, in the surface's own coordinates, with its clear aperture.
 * Rays that do not reach the image stay visible, marked by where they are
 * lost, and are counted in the table.
 */

import { useState } from "react";
import type { LengthUnit, LensData } from "../../types";
import { fromMeters, LENGTH_UNIT_LABELS } from "../../types";
import { lensFootprint } from "../../api";
import type { Footprint, FootprintBeam } from "../../api";
import { ExportButton } from "../ExportButton";
import { formatTick } from "./LinePlot";
import { useAnalysis } from "./useAnalysis";

const COLORS = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#ea580c"];
const DASHES = [undefined, "6,3", "2,2", "8,3,2,3"];
const SIZE = 440;
const PAD = { left: 52, right: 12, top: 12, bottom: 36 };
const PLOT = SIZE - PAD.left - PAD.right;

const STATUS_TEXT: Record<string, string> = {
  passed: "reaches the image",
  blocked_here: "blocked by this surface",
  blocked_after: "blocked at a later surface",
  failed_after: "cannot be traced beyond this surface",
};

/** "blocked at surface 3 (12)": where a beam loses rays, and how many. */
export function describeLoss(beam: FootprintBeam, surfaces: number): string {
  return beam.lost
    .map(({ surface, reason, rays }) => {
      const where =
        surface === null
          ? "before the first surface"
          : surface === surfaces
            ? "at the image"
            : `at surface ${surface}`;
      const what = reason === "aperture" ? "blocked" : "cannot be traced";
      return `${what} ${where} (${rays})`;
    })
    .join(", ");
}

const colorOf = (beam: FootprintBeam) => COLORS[beam.field % COLORS.length];

function FootprintPlot({
  data,
  wavelengths,
  unit,
}: {
  data: Footprint;
  wavelengths: number[];
  unit: LengthUnit;
}) {
  const clear = data.clear_aperture;
  const reach =
    1.08 *
    (Math.max(
      data.max_radius ?? 0,
      clear?.semi_diameter ?? 0,
      clear?.half_x ?? 0,
      clear?.half_y ?? 0,
    ) || 1e-6);
  const sx = (x: number) => PAD.left + (PLOT / 2) * (1 + x / reach);
  const sy = (y: number) => PAD.top + (PLOT / 2) * (1 - y / reach);
  const length = (v: number) => (PLOT / 2) * (v / reach);
  const nm = (w: number) => `${(w * 1e9).toFixed(1)} nm`;
  const ticks = [-1, -0.5, 0, 0.5, 1].map((t) => t * reach);
  const outline = (points: ([number, number] | null)[]) => {
    let d = "";
    let pen = false;
    [...points, points[0]].forEach((p) => {
      if (p)
        d += `${pen ? "L" : "M"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`;
      pen = p !== null;
    });
    return d;
  };
  // one label per field at its chief ray, shared where they would overlap
  const labels: { at: [number, number]; fields: number[] }[] = [];
  data.beams.forEach(({ field, chief }) => {
    if (!chief || labels.some((l) => l.fields.includes(field))) return;
    const at: [number, number] = [sx(chief[0]), sy(chief[1])];
    const near = labels.find(
      (l) => Math.abs(l.at[0] - at[0]) < 22 && Math.abs(l.at[1] - at[1]) < 12,
    );
    if (near) near.fields.push(field);
    else labels.push({ at, fields: [field] });
  });
  const edge = { fill: "none", stroke: "#111827", strokeWidth: 1.5 };

  return (
    <svg
      id="footprint-plot"
      width={SIZE}
      height={SIZE}
      className="block"
      xmlns="http://www.w3.org/2000/svg"
    >
      <rect
        x={PAD.left}
        y={PAD.top}
        width={PLOT}
        height={PLOT}
        fill="#fafafa"
        stroke="#d1d5db"
      />
      {ticks.map((t, i) => (
        <g key={i} fontSize={9} fill="#6b7280" stroke="none">
          <line
            x1={sx(t)}
            y1={PAD.top}
            x2={sx(t)}
            y2={PAD.top + PLOT}
            stroke="#e5e7eb"
            strokeWidth={0.5}
          />
          <line
            x1={PAD.left}
            y1={sy(t)}
            x2={PAD.left + PLOT}
            y2={sy(t)}
            stroke="#e5e7eb"
            strokeWidth={0.5}
          />
          <text x={sx(t)} y={PAD.top + PLOT + 12} textAnchor="middle">
            {formatTick(fromMeters(t, unit))}
          </text>
          <text x={PAD.left - 4} y={sy(t) + 3} textAnchor="end">
            {formatTick(fromMeters(t, unit))}
          </text>
        </g>
      ))}
      <text
        x={PAD.left + PLOT / 2}
        y={SIZE - 6}
        fontSize={10}
        fill="#374151"
        textAnchor="middle"
      >
        {`x on the surface (${LENGTH_UNIT_LABELS[unit]})`}
      </text>
      <text
        x={12}
        y={PAD.top + PLOT / 2}
        fontSize={10}
        fill="#374151"
        textAnchor="middle"
        transform={`rotate(-90, 12, ${PAD.top + PLOT / 2})`}
      >
        {`y on the surface (${LENGTH_UNIT_LABELS[unit]})`}
      </text>
      {clear && (
        <g data-testid="clear-aperture" {...edge}>
          {clear.semi_diameter !== null && (
            <circle cx={sx(0)} cy={sy(0)} r={length(clear.semi_diameter)} />
          )}
          {clear.shape === "rectangular" && (
            <rect
              x={sx(-(clear.half_x ?? 0))}
              y={sy(clear.half_y ?? 0)}
              width={2 * length(clear.half_x ?? 0)}
              height={2 * length(clear.half_y ?? 0)}
            />
          )}
          {clear.shape === "elliptical" && (
            <ellipse
              cx={sx(0)}
              cy={sy(0)}
              rx={length(clear.half_x ?? 0)}
              ry={length(clear.half_y ?? 0)}
            />
          )}
          {clear.obscuration ? (
            <circle cx={sx(0)} cy={sy(0)} r={length(clear.obscuration)} />
          ) : null}
        </g>
      )}
      {data.beams.map((beam) => {
        const color = colorOf(beam);
        const colour = Math.max(0, wavelengths.indexOf(beam.wavelength));
        return (
          <g key={`${beam.field}-${beam.wavelength}`}>
            <path
              d={outline(beam.outline)}
              fill="none"
              stroke={color}
              strokeWidth={1.2}
              strokeDasharray={DASHES[colour % DASHES.length]}
            />
            {beam.x.map((x, i) => {
              const y = beam.y[i];
              const status = beam.status[i];
              if (x === null || y === null || !(status in STATUS_TEXT))
                return null;
              const [cx, cy] = [sx(x), sy(y)];
              const title = (
                <title>
                  {`Field ${beam.field + 1}, ${nm(beam.wavelength)}: ${STATUS_TEXT[status]}`}
                </title>
              );
              if (status === "blocked_here")
                return (
                  <path
                    key={i}
                    data-status={status}
                    d={`M${cx - 3} ${cy - 3}l6 6m0-6l-6 6`}
                    stroke={color}
                    strokeWidth={1.2}
                  >
                    {title}
                  </path>
                );
              const passed = status === "passed";
              return (
                <circle
                  key={i}
                  data-status={status}
                  cx={cx}
                  cy={cy}
                  r={passed ? 1.8 : 2.4}
                  fill={passed ? color : "#fafafa"}
                  stroke={passed ? "none" : color}
                  strokeWidth={1}
                >
                  {title}
                </circle>
              );
            })}
          </g>
        );
      })}
      {labels.map(({ at: [x, y], fields }) => (
        <text
          key={fields[0]}
          x={x}
          y={y + 4}
          fontSize={11}
          fontWeight={600}
          fill="#111827"
          stroke="#fafafa"
          strokeWidth={3}
          paintOrder="stroke"
          textAnchor="middle"
        >
          {fields.map((f) => `F${f + 1}`).join(", ")}
        </text>
      ))}
    </svg>
  );
}

export function FootprintPanel({
  lens,
  displayUnit,
}: {
  lens: LensData | null;
  displayUnit: LengthUnit;
}) {
  const [chosen, setSurface] = useState<number | null>(null);
  const [field, setField] = useState<number | null>(null);
  const [colour, setColour] = useState("reference");
  const [position, setPosition] = useState(0);

  const surfaces = lens?.surfaces.length ?? 0;
  const names = lens?.configuration_names ?? [];
  const configuration = position < Math.max(1, names.length) ? position : 0;
  const stop = Math.max(0, lens?.surfaces.findIndex((s) => s.is_stop) ?? 0);
  const allowed = (i: number) =>
    i === surfaces || lens?.surfaces[i]?.surface_type !== "coordinate_break";
  const surface =
    chosen !== null && chosen <= surfaces && allowed(chosen) ? chosen : stop;
  const all = lens?.wavelengths ?? [];
  const wavelengths =
    colour === "all"
      ? all
      : colour === "reference" || !all[Number(colour)]
        ? null
        : [all[Number(colour)]];

  const { data, error, loading } = useAnalysis<Footprint>(
    () =>
      lens
        ? lensFootprint(lens, surface, { configuration, wavelengths })
        : Promise.reject(new Error("No lens")),
    [lens, surface, configuration, colour],
  );

  if (!lens)
    return (
      <p className="p-4 text-xs text-gray-500">
        The footprints work on the lens data (open or convert a lens in the Lens
        Data Editor).
      </p>
    );

  const fields = [...new Set(data?.beams.map((b) => b.field) ?? [])];
  const only = field !== null && fields.includes(field) ? field : null;
  const shown = data && {
    ...data,
    beams: data.beams.filter((b) => only === null || b.field === only),
  };
  const length = (v: number | null) =>
    v === null ? "—" : fromMeters(v, displayUnit).toFixed(3);
  const select = "border border-gray-200 rounded px-1 py-0.5";
  const unit = LENGTH_UNIT_LABELS[displayUnit];

  return (
    <div className="p-4 space-y-3 text-xs" data-testid="footprint">
      <div className="flex flex-wrap items-center gap-3 text-gray-600">
        <h3 className="text-sm font-semibold text-gray-700 mr-auto">
          Beam footprints
        </h3>
        <label className="flex items-center gap-1">
          Surface
          <select
            aria-label="Footprint surface"
            value={surface}
            onChange={(e) => setSurface(parseInt(e.target.value, 10))}
            className={select}
          >
            {lens.surfaces.map((s, i) =>
              allowed(i) ? (
                <option key={i} value={i}>
                  {`${i}${s.is_stop ? " (stop)" : s.label ? ` ${s.label}` : ""}`}
                </option>
              ) : null,
            )}
            <option value={surfaces}>Image</option>
          </select>
        </label>
        <label className="flex items-center gap-1">
          Field
          <select
            aria-label="Footprint field"
            value={only ?? "all"}
            onChange={(e) =>
              setField(
                e.target.value === "all" ? null : parseInt(e.target.value, 10),
              )
            }
            className={select}
          >
            <option value="all">All</option>
            {fields.map((k) => (
              <option key={k} value={k}>
                {k + 1}
              </option>
            ))}
          </select>
        </label>
        <label className="flex items-center gap-1">
          Wavelength
          <select
            aria-label="Footprint wavelength"
            value={colour}
            onChange={(e) => setColour(e.target.value)}
            className={select}
          >
            <option value="reference">Reference</option>
            {all.map((w, k) => (
              <option key={k} value={k}>
                {(w * 1e9).toFixed(1)} nm
              </option>
            ))}
            {all.length > 1 && <option value="all">All</option>}
          </select>
        </label>
        {names.length > 1 && (
          <label className="flex items-center gap-1">
            Configuration
            <select
              aria-label="Footprint configuration"
              value={configuration}
              onChange={(e) => setPosition(parseInt(e.target.value, 10))}
              className={select}
            >
              {names.map((name, k) => (
                <option key={k} value={k}>
                  {name || k + 1}
                </option>
              ))}
            </select>
          </label>
        )}
        <ExportButton svgId="footprint-plot" filename="footprint" />
      </div>
      {error && (
        <p className="text-red-500" role="alert">
          {error}
        </p>
      )}
      {loading && !data && <p className="text-gray-400">Computing...</p>}
      {shown && (
        <div className="flex flex-wrap gap-6">
          <div>
            <FootprintPlot
              data={shown}
              wavelengths={[
                lens.analysis_settings.wavelength,
                ...all.filter((w) => w !== lens.analysis_settings.wavelength),
              ]}
              unit={displayUnit}
            />
            <p className="text-gray-500 mt-1">
              ● reaches the image · ○ lost at a later surface · × blocked by
              this surface · black: clear aperture
            </p>
          </div>
          <div className="self-start space-y-2 overflow-x-auto">
            <p className="text-gray-600" data-testid="footprint-aperture">
              {shown.surface_name}:{" "}
              {shown.clear_aperture === null
                ? "no aperture"
                : shown.clear_aperture.semi_diameter === null
                  ? `${shown.clear_aperture.shape} aperture`
                  : `clear semi-diameter ${length(shown.clear_aperture.semi_diameter)} ${unit}${
                      shown.clear_aperture.automatic ? " (automatic)" : ""
                    }`}
              . Rays reach {length(shown.max_radius)} {unit} from its vertex.
            </p>
            <table data-testid="footprint-table">
              <thead>
                <tr className="text-left text-gray-500 border-b border-gray-200">
                  <th className="pr-3 font-medium">Beam</th>
                  <th className="pr-3 font-medium">Reaches ({unit})</th>
                  <th className="pr-3 font-medium">Arrives here</th>
                  <th className="pr-3 font-medium">Reaches the image</th>
                  <th className="font-medium">Rays lost</th>
                </tr>
              </thead>
              <tbody className="text-gray-700">
                {shown.beams.map((b) => (
                  <tr key={`${b.field}-${b.wavelength}`}>
                    <td className="pr-3 whitespace-nowrap">
                      <span
                        className="inline-block w-2 h-2 rounded-full mr-1"
                        style={{ background: colorOf(b) }}
                      />
                      F{b.field + 1}, {(b.wavelength * 1e9).toFixed(1)} nm
                    </td>
                    <td className="pr-3 font-mono">{length(b.max_radius)}</td>
                    <td className="pr-3 font-mono">
                      {(b.arrived_fraction * 100).toFixed(1)} %
                    </td>
                    <td className="pr-3 font-mono">
                      {(b.passed_fraction * 100).toFixed(1)} %
                    </td>
                    <td>
                      {b.lost.length === 0
                        ? "none"
                        : `${describeLoss(b, surfaces)} of ${b.rays}`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-gray-500 max-w-md">
              Shares are of the pupil&apos;s area. A clear aperture blocks rays
              only where its semi-diameter is entered; an automatic one is sized
              to pass every beam.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
