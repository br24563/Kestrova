/**
 * Fast tolerancing of the lens prescription (Code V TOR style).
 *
 * Load the starting tolerance set (or edit it), choose what to measure (the
 * RMS wavefront error, the MTF, any other target), run the analysis, and read
 * the sensitivity to each tolerance at its limits (with refocus), the
 * predicted distribution over random builds and the yield. "Check with Monte
 * Carlo" traces and refocuses real random builds to confirm the prediction; a
 * budget gives the limit each tolerance may have. Besides the focus elements
 * can be centred when a lens is built (CentringSettings).
 *
 * A zoom lens is toleranced at all its positions together, as one lens with
 * one set of errors, or at the one shown. The results are then of the lens as
 * a whole, which is as good as its worst position, or of a position chosen in
 * the table of positions.
 */

import { useState } from "react";
import type {
  BuildFailure,
  LengthUnit,
  LensCompensator,
  LensData,
  LensMonteCarloResult,
  LensTolerance,
  LensToleranceResult,
  ToleranceDistribution,
  ToleranceKind,
  ToleranceMetric,
} from "../../types";
import {
  fromMeters,
  toMeters,
  ELEMENT_TOLERANCES,
  LENGTH_UNIT_LABELS,
} from "../../types";
import {
  lensToleranceDefaults,
  monteCarloLens,
  toleranceLens,
} from "../../api";
import { LinePlot } from "../analysis/LinePlot";
import type { PlotSeries } from "../analysis/LinePlot";
import {
  ARCMIN,
  CentringSettings,
  centringCompensators,
} from "./CentringSettings";
import type { Centring } from "./CentringSettings";
import {
  DEFAULT_METRIC,
  ToleranceMetricSettings,
  metricName,
  showMetric,
} from "./ToleranceMetricSettings";
import {
  PROPERTY_LABELS,
  fromDisplayValue,
  toDisplayValue,
  unitLabel,
} from "./properties";

export const TOLERANCE_LABELS: Record<ToleranceKind, string> = {
  DLF: "Radius (fringes)",
  DLR: "Radius",
  DLT: "Thickness",
  DLN: "Index",
  DLV: "Abbe number",
  DSX: "Surface decenter x",
  DSY: "Surface decenter y",
  TRX: "Surface tilt x",
  TRY: "Surface tilt y",
  DLX: "Element decenter x",
  DLY: "Element decenter y",
  BTX: "Element tilt x",
  BTY: "Element tilt y",
  DFA: "Irregularity, astigmatic",
  DFS: "Irregularity, symmetric",
};

/** The kinds that count in fringes. */
const FRINGE_KINDS: ToleranceKind[] = ["DLF", "DFA", "DFS"];

const LENGTH_KINDS: ToleranceKind[] = [
  "DLR",
  "DLT",
  "DSX",
  "DSY",
  "DLX",
  "DLY",
];
const TILT_KINDS: ToleranceKind[] = ["TRX", "TRY", "BTX", "BTY"];

/** A tolerance limit in display units (fringes, length unit, arcmin, ...). */
export function limitToDisplay(
  kind: ToleranceKind,
  limit: number,
  unit: LengthUnit,
): number {
  if (LENGTH_KINDS.includes(kind)) return fromMeters(limit, unit);
  if (TILT_KINDS.includes(kind)) return limit / ARCMIN;
  return limit;
}

export function limitFromDisplay(
  kind: ToleranceKind,
  value: number,
  unit: LengthUnit,
): number {
  if (LENGTH_KINDS.includes(kind)) return toMeters(value, unit);
  if (TILT_KINDS.includes(kind)) return value * ARCMIN;
  return value;
}

export function limitUnit(kind: ToleranceKind, unit: LengthUnit): string {
  if (FRINGE_KINDS.includes(kind)) return "fringes";
  if (LENGTH_KINDS.includes(kind)) return LENGTH_UNIT_LABELS[unit];
  if (TILT_KINDS.includes(kind)) return "arcmin";
  return "";
}

const PCT_LABELS: [string, string][] = [
  ["50.0", "50 %"],
  ["84.13", "84 %"],
  ["97.72", "97.7 %"],
  ["99.87", "99.9 %"],
];

const percent = (v: number) => `${(100 * v).toFixed(1)} %`;

/** "3 builds: the ray misses surface 2; ..." */
function Failures({ failures }: { failures: BuildFailure[] }) {
  return (
    <>
      {failures
        .map((f) => `${f.builds} × ${f.reason.replace(/\.$/, "")}`)
        .join("; ")}
    </>
  );
}

/** How far a compensator went over the builds. */
function Adjusted({
  row,
  displayUnit,
  where,
}: {
  row: LensToleranceResult["compensators"][number];
  displayUnit: LengthUnit;
  where: string;
}) {
  const tilt = row.units === "rad";
  const unit = tilt ? "arcmin" : LENGTH_UNIT_LABELS[displayUnit];
  const show = (v: number) =>
    `${(tilt ? v / ARCMIN : fromMeters(v, displayUnit)).toPrecision(3)} ${unit}`;
  const focus = !/tilt|decenter/.test(row.compensator);
  return (
    <div className="text-gray-600" data-testid="refocus">
      <div className="font-medium">
        {focus
          ? `Refocus (${row.compensator}${where})`
          : `Centring (${row.compensator}${where})`}
      </div>
      {row.idle ? (
        <div>does nothing to this lens, and is left alone</div>
      ) : (
        <>
          {row.nominal !== undefined &&
            (focus || Math.abs(row.nominal) > 1e-8) && (
              <div title="Where the nominal lens is best, relative to the prescription">
                nominal {show(row.nominal)}
              </div>
            )}
          <div>
            per build ±{show(row.std)} (1σ)
            {row.max_change !== undefined && `, up to ${show(row.max_change)}`}
          </div>
          {!!row.at_limit && (
            <div className="text-amber-700">
              at its limit in {percent(row.at_limit)} of the builds
            </div>
          )}
          {!!row.same_as?.length && (
            <div title="Any of one can be undone by the other, so they share what there is to do. One of them is enough">
              does the same as {row.same_as.join(", ")}
            </div>
          )}
        </>
      )}
    </div>
  );
}

interface Props {
  lens: LensData;
  displayUnit: LengthUnit;
  /** Configuration shown (0-based) of a multi-configuration lens. */
  configuration?: number;
}

/** What an analysis was run with, for its Monte Carlo check. */
interface Settings {
  compensators: LensCompensator[];
  metric: ToleranceMetric;
  configuration: number;
  configurations: "all" | null;
}

export function LensTolerancePanel({
  lens,
  displayUnit,
  configuration = 0,
}: Props) {
  const [tolerances, setTolerances] = useState<LensTolerance[] | null>(null);
  const [metric, setMetric] = useState<ToleranceMetric>(DEFAULT_METRIC);
  const names = lens.configuration_names ?? [];
  const [together, setTogether] = useState(true);
  const all = together && names.length > 1;
  const [refocused, setRefocused] = useState<"once" | "each">("once");
  const [figure, setFigure] = useState("1");
  const [figureKind, setFigureKind] = useState<"DFA" | "DFS">("DFA");
  const [compLimit, setCompLimit] = useState("");
  const [centring, setCentring] = useState<Centring[]>([]);
  const [trials, setTrials] = useState("20000");
  const [budget, setBudget] = useState("");
  const [mcTrials, setMcTrials] = useState("50");
  // of the lens, or as a whole over its zoom positions
  const [whole, setWhole] = useState<LensToleranceResult | null>(null);
  const [wholeMc, setWholeMc] = useState<LensMonteCarloResult | null>(null);
  const [ran, setRan] = useState<Settings | null>(null);
  /** The zoom position whose results are shown (null: the lens as a whole). */
  const [viewed, setViewed] = useState<number | null>(null);
  const [busy, setBusy] = useState<"defaults" | "run" | "mc" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const unit = LENGTH_UNIT_LABELS[displayUnit];

  const settings = (): Settings | null => {
    const last = lens.surfaces.length - 1;
    const moved = centringCompensators(
      // surfaces may have been deleted since
      centring.filter((c) => (c.last_surface ?? 0) <= last),
      displayUnit,
    );
    if (moved === null) {
      setError("The limit of a centring adjustment must be more than 0");
      return null;
    }
    const v = Number(compLimit);
    const focus: LensCompensator = {
      kind: "back_focus",
      limit:
        compLimit.trim() !== "" && Number.isFinite(v) && v > 0
          ? toMeters(v, displayUnit)
          : null,
    };
    if (all) focus.per_position = refocused === "each";
    const at = metric.configuration;
    return {
      compensators: [focus, ...moved],
      // a metric can be of one position only while others are toleranced too
      metric:
        at == null || (all && at < names.length)
          ? metric
          : { ...metric, configuration: null },
      configuration,
      configurations: all ? "all" : null,
    };
  };

  const run = async <T,>(
    kind: "defaults" | "run" | "mc",
    fn: () => Promise<T>,
  ): Promise<T | null> => {
    setBusy(kind);
    setError(null);
    try {
      return await fn();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      return null;
    } finally {
      setBusy(null);
    }
  };

  const loadDefaults = async () => {
    const out = await run("defaults", () =>
      lensToleranceDefaults(lens, configuration),
    );
    if (out) {
      setTolerances(out.tolerances);
      setWhole(null);
      setWholeMc(null);
    }
  };

  /** The irregularity on every surface, with the tolerances there are (or the
   * default ones), in place of an earlier one of its kind. */
  const addIrregularity = async () => {
    const v = Number(figure);
    if (figure.trim() === "" || !Number.isFinite(v) || v <= 0) {
      setError("The irregularity must be more than 0 fringes");
      return;
    }
    const out = await run("defaults", () =>
      lensToleranceDefaults(
        lens,
        configuration,
        figureKind === "DFA"
          ? { irregularity: v }
          : { symmetric_irregularity: v },
      ),
    );
    if (out) {
      const added = out.tolerances.filter((t) => t.kind === figureKind);
      setTolerances(
        tolerances
          ? [...tolerances.filter((t) => t.kind !== figureKind), ...added]
          : out.tolerances,
      );
      setWhole(null);
      setWholeMc(null);
    }
  };

  const analyse = async () => {
    const n = parseInt(trials, 10);
    const b = Number(budget);
    const chosen = settings();
    if (!chosen) return;
    const out = await run("run", () =>
      toleranceLens(lens, tolerances, chosen.compensators, {
        trials: Number.isFinite(n) && n >= 100 ? n : 20000,
        rssBudget:
          budget.trim() !== "" && Number.isFinite(b) && b > 0
            ? fromDisplayValue(metric.kind, b, displayUnit)
            : null,
        configuration,
        configurations: chosen.configurations,
        metric: chosen.metric,
      }),
    );
    if (out) {
      setWhole(out);
      setWholeMc(null);
      setRan(chosen);
      setViewed(null);
    }
  };

  const monteCarlo = async () => {
    const n = parseInt(mcTrials, 10);
    // the check is of what was analysed, whatever has been changed since
    const same = ran ?? settings();
    if (!same) return;
    const out = await run("mc", () =>
      monteCarloLens(
        lens,
        tolerances,
        same.compensators,
        Number.isFinite(n) && n > 0 ? Math.min(n, 500) : 50,
        same.configuration,
        whole?.metric ?? same.metric,
        same.configurations,
      ),
    );
    if (out) setWholeMc(out);
  };

  const setTol = (k: number, patch: Partial<LensTolerance>) =>
    setTolerances(
      (tolerances ?? []).map((t, i) => (i === k ? { ...t, ...patch } : t)),
    );

  const positions = whole?.positions ?? [];
  const nameOf = (k: number) =>
    positions.find((p) => p.configuration === k)?.name ??
    names[k] ??
    String(k + 1);
  const isViewed = (p: { configuration?: number }) =>
    p.configuration === viewed;
  const result = positions.find(isViewed) ?? whole;
  const mc =
    viewed === null ? wholeMc : (wholeMc?.positions?.find(isViewed) ?? null);
  // values of different positions that have no direction do not compare: the
  // lens as a whole then has the largest departure from nominal
  const departures =
    positions.length > 0 && viewed === null && whole?.better === "nominal";

  const ranked = result
    ? [...result.sensitivities].sort((a, b) => b.loss - a.loss)
    : [];
  const maxLoss = Math.max(...ranked.map((r) => r.loss), 1e-12);

  // the results are of the metric they were computed for, not the one chosen
  const measured = result?.metric ?? metric;
  const show = (v: number | null | undefined) =>
    showMetric(measured, v, displayUnit);
  const change = (v: number) => (v >= 0 ? "+" : "") + show(v);
  const measuredUnit = unitLabel(measured.kind, displayUnit);
  const inUnits = measuredUnit && ` ${measuredUnit}`;
  const reached = (share: string) =>
    result?.better === "nominal"
      ? departures
        ? `${share} of builds within ± of nominal`
        : `${share} of builds within ±`
      : `${share} of builds ${result?.better === "larger" ? "≥" : "≤"}`;
  const limits = [
    measured.minimum != null && `≥ ${show(measured.minimum)}${inUnits}`,
    measured.maximum != null && `≤ ${show(measured.maximum)}${inUnits}`,
  ]
    .filter(Boolean)
    .join(", ");

  const curves = (r: LensToleranceResult): PlotSeries[] => {
    const at = (v: number) => toDisplayValue(measured.kind, v, displayUnit);
    const out: PlotSeries[] = [
      {
        label: "Predicted",
        color: "#2563eb",
        x: r.predicted.cumulative.values.map(at),
        y: r.predicted.cumulative.probability.map((p) => p * 100),
      },
    ];
    if (mc) {
      const sorted = [...mc.values].sort((a, b) =>
        r.better === "larger" ? b - a : a - b,
      );
      const builds = mc.trials + mc.failed_trials;
      out.push({
        label: "Traced",
        color: "#d97706",
        x: sorted.map(at),
        y: sorted.map((_, i) => (100 * (i + 1)) / builds),
      });
    }
    for (const limit of [measured.minimum, measured.maximum])
      if (limit != null && !departures)
        out.push({
          label: "Limit",
          color: "#dc2626",
          x: [at(limit), at(limit)],
          y: [0, 100],
          dashed: true,
        });
    return out;
  };

  return (
    <div className="mt-4 pt-3 border-t border-gray-200 text-xs">
      <div className="flex flex-wrap items-center gap-2 mb-2">
        <h4 className="font-semibold text-gray-700">Tolerancing</h4>
        <span className="text-[11px] text-gray-400">
          Every build refocused{centring.length > 0 && " and centred"} for the
          least RMS wavefront error over the field; solves and pickups frozen
        </span>
      </div>

      {names.length > 1 && (
        <div className="flex flex-wrap items-center gap-2 mb-2 text-gray-600">
          <label
            className="flex items-center gap-1"
            title="All positions: every build has the same errors at each, and passes only if it does at all of them"
          >
            Positions
            <select
              aria-label="Positions toleranced"
              value={together ? "all" : "one"}
              onChange={(e) => setTogether(e.target.value === "all")}
              className="py-0.5 border border-gray-200 rounded bg-white"
            >
              <option value="all">All {names.length}, as one lens</option>
              <option value="one">
                Only the one shown ({names[configuration]})
              </option>
            </select>
          </label>
          {all && (
            <>
              <label
                className="flex items-center gap-1"
                title="Once: the focus is adjusted when the lens is built and stays as it zooms. At each: the lens is focused again at every position, by an autofocus or by hand"
              >
                Focus is set
                <select
                  aria-label="Focus is set"
                  value={refocused}
                  onChange={(e) =>
                    setRefocused(e.target.value as "once" | "each")
                  }
                  className="py-0.5 border border-gray-200 rounded bg-white"
                >
                  <option value="once">once for all positions</option>
                  <option value="each">at each position</option>
                </select>
              </label>
              <label className="flex items-center gap-1">
                Measured at
                <select
                  aria-label="Metric position"
                  value={
                    metric.configuration != null &&
                    metric.configuration < names.length
                      ? String(metric.configuration)
                      : ""
                  }
                  onChange={(e) => {
                    const at = e.target.value;
                    setMetric((m) => ({
                      ...m,
                      configuration: at === "" ? null : Number(at),
                    }));
                  }}
                  className="py-0.5 border border-gray-200 rounded bg-white"
                >
                  <option value="">every position</option>
                  {names.map((name, k) => (
                    <option key={k} value={k}>
                      {name}
                    </option>
                  ))}
                </select>
              </label>
            </>
          )}
        </div>
      )}

      <div className="mb-2">
        <ToleranceMetricSettings
          metric={metric}
          lens={lens}
          displayUnit={displayUnit}
          onChange={setMetric}
        />
      </div>

      <CentringSettings
        lens={lens}
        displayUnit={displayUnit}
        rows={centring}
        onChange={setCentring}
      />

      <div className="flex flex-wrap items-center gap-2">
        <button
          onClick={loadDefaults}
          disabled={busy !== null}
          className="px-2 py-1 border border-gray-300 rounded hover:bg-gray-50 disabled:opacity-40"
          title="A starting set for every element; edit the limits to your fabricator's"
        >
          {busy === "defaults" ? "Loading..." : "Load default tolerances"}
        </button>
        <span
          className="flex items-center gap-1 text-gray-600"
          title="On every surface of glass and every mirror: how far apart its highest and lowest point may be from the right shape besides the power, in fringes of 546 nm (half a wavelength each) over the clear aperture. Astigmatic: along a random direction"
        >
          <button
            onClick={addIrregularity}
            disabled={busy !== null}
            className="px-2 py-1 border border-gray-300 rounded hover:bg-gray-50 disabled:opacity-40"
          >
            Add irregularity
          </button>
          <input
            aria-label="Irregularity (fringes)"
            value={figure}
            onChange={(e) => setFigure(e.target.value)}
            className="w-10 px-1 py-0.5 border border-gray-200 rounded text-right"
          />
          fringes
          <select
            aria-label="Irregularity shape"
            value={figureKind}
            onChange={(e) => setFigureKind(e.target.value as "DFA" | "DFS")}
            className="py-0.5 border border-gray-200 rounded bg-white"
          >
            <option value="DFA">astigmatic</option>
            <option value="DFS">rotationally symmetric</option>
          </select>
        </span>
        <label className="flex items-center gap-1 text-gray-600">
          Refocus limit ({unit})
          <input
            value={compLimit}
            onChange={(e) => setCompLimit(e.target.value)}
            placeholder="free"
            className="w-16 px-1 py-0.5 border border-gray-200 rounded text-right"
          />
        </label>
        <label className="flex items-center gap-1 text-gray-600">
          Builds
          <input
            value={trials}
            onChange={(e) => setTrials(e.target.value)}
            className="w-16 px-1 py-0.5 border border-gray-200 rounded text-right"
          />
        </label>
        <label
          className="flex items-center gap-1 text-gray-600"
          title="Optional: how much worse the metric may get in total, shared equally (RSS) to suggest each tolerance's limit"
        >
          Budget
          {unitLabel(metric.kind, displayUnit) &&
            ` (${unitLabel(metric.kind, displayUnit)})`}
          <input
            value={budget}
            onChange={(e) => setBudget(e.target.value)}
            placeholder="none"
            className="w-14 px-1 py-0.5 border border-gray-200 rounded text-right"
          />
        </label>
        <button
          onClick={analyse}
          disabled={busy !== null}
          className="px-3 py-1 bg-optical-600 text-white rounded hover:bg-optical-700 disabled:opacity-50"
        >
          {busy === "run"
            ? "Analysing..."
            : tolerances
              ? `Analyse (${tolerances.length} tolerances)`
              : "Analyse with default tolerances"}
        </button>
      </div>

      {tolerances && tolerances.length > 0 && (
        <div className="mt-2 max-h-56 overflow-y-auto border border-gray-200 rounded">
          <table className="w-full" aria-label="Tolerances">
            <thead className="bg-gray-50 text-gray-600 sticky top-0">
              <tr>
                <th className="px-1 py-0.5 text-left font-medium">Tolerance</th>
                <th className="px-1 py-0.5 text-left font-medium">Surfaces</th>
                <th className="px-1 py-0.5 text-right font-medium">± Limit</th>
                <th className="px-1 py-0.5 text-left font-medium">
                  Distribution
                </th>
                <th />
              </tr>
            </thead>
            <tbody>
              {tolerances.map((t, k) => (
                <tr key={k} className="border-t border-gray-100">
                  <td className="px-1" title={t.kind}>
                    <span className="font-mono text-gray-400 mr-1">
                      {t.kind}
                    </span>
                    {TOLERANCE_LABELS[t.kind]}
                  </td>
                  <td className="px-1 font-mono">
                    {ELEMENT_TOLERANCES.includes(t.kind)
                      ? `${t.surface}–${t.last_surface ?? t.surface + 1}`
                      : t.surface}
                  </td>
                  <td className="px-1 text-right">
                    <input
                      key={`${k}-${t.limit}`}
                      aria-label={`${t.kind} surface ${t.surface} limit`}
                      defaultValue={String(
                        Number(
                          limitToDisplay(
                            t.kind,
                            t.limit,
                            displayUnit,
                          ).toPrecision(6),
                        ),
                      )}
                      onBlur={(e) => {
                        const v = Number(e.target.value);
                        if (Number.isFinite(v) && v > 0)
                          setTol(k, {
                            limit: limitFromDisplay(t.kind, v, displayUnit),
                          });
                      }}
                      className="w-20 px-1 border border-gray-200 rounded text-right font-mono"
                    />{" "}
                    <span className="text-gray-400">
                      {limitUnit(t.kind, displayUnit)}
                    </span>
                  </td>
                  <td className="px-1">
                    <select
                      aria-label={`${t.kind} surface ${t.surface} distribution`}
                      value={t.distribution ?? "uniform"}
                      onChange={(e) =>
                        setTol(k, {
                          distribution: e.target.value as ToleranceDistribution,
                        })
                      }
                      className="bg-transparent py-0.5"
                    >
                      <option value="uniform">uniform</option>
                      <option value="gaussian">gaussian (2σ)</option>
                      <option value="end_point">end point</option>
                    </select>
                  </td>
                  <td className="px-1 text-right">
                    <button
                      onClick={() =>
                        setTolerances(tolerances.filter((_, i) => i !== k))
                      }
                      aria-label={`Remove ${t.kind} surface ${t.surface}`}
                      className="text-gray-400 hover:text-red-600"
                    >
                      ✕
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {error && (
        <p className="mt-2 text-red-500" role="alert">
          {error}
        </p>
      )}

      {result && (
        <div className="mt-3 space-y-3" data-testid="tolerance-result">
          <p className="font-medium text-gray-700" data-testid="metric-name">
            {metricName(measured)}
            {measuredUnit && ` (${measuredUnit})`}
            {measured.configuration != null &&
              viewed === null &&
              `, ${nameOf(measured.configuration)}`}
            {viewed !== null && `, ${nameOf(viewed)}`}
          </p>
          {positions.length > 0 && whole && (
            <table aria-label="Results by position">
              <thead className="text-gray-600">
                <tr>
                  <th className="pr-3 text-left font-medium">Position</th>
                  <th className="pr-3 text-right font-medium">Nominal</th>
                  <th className="pr-3 text-right font-medium">Mean ± std</th>
                  <th className="pr-3 text-right font-medium">84 %</th>
                  {whole.predicted.yield !== null && (
                    <th className="pr-3 text-right font-medium">Yield</th>
                  )}
                  <th className="text-left font-medium">Worst tolerance</th>
                </tr>
              </thead>
              <tbody>
                {[whole, ...positions].map((p) => {
                  const k = p === whole ? null : (p.configuration ?? null);
                  const worst = p.sensitivities.reduce<
                    (typeof p.sensitivities)[number] | null
                  >((a, b) => (a && a.loss >= b.loss ? a : b), null);
                  return (
                    <tr
                      key={k ?? "whole"}
                      className={k === viewed ? "bg-optical-50" : ""}
                    >
                      <td className="pr-3">
                        <button
                          onClick={() => setViewed(k)}
                          aria-pressed={k === viewed}
                          className="text-optical-700 hover:underline"
                          title={
                            k === null
                              ? "The lens as a whole: as good as its worst position"
                              : "Show the results at this position"
                          }
                        >
                          {k === null ? "All positions" : nameOf(k)}
                        </button>
                      </td>
                      <td className="whitespace-nowrap pr-3 text-right font-mono">
                        {k === null && whole.better === "nominal"
                          ? "—"
                          : show(p.nominal)}
                      </td>
                      <td className="whitespace-nowrap pr-3 text-right font-mono">
                        {show(p.predicted.mean)} ± {show(p.predicted.std)}
                      </td>
                      <td className="whitespace-nowrap pr-3 text-right font-mono">
                        {show(p.predicted.percentiles["84.13"])}
                      </td>
                      {whole.predicted.yield !== null && (
                        <td className="whitespace-nowrap pr-3 text-right font-mono">
                          {p.predicted.yield !== null &&
                            percent(p.predicted.yield)}
                        </td>
                      )}
                      <td className="font-mono text-gray-500">
                        {worst?.tolerance}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
          {[result, ...(viewed === null ? positions : [])].map(
            (p) =>
              !!p.reduced_fields?.length && (
                <p
                  key={p.configuration ?? "whole"}
                  className="text-amber-700"
                  role="note"
                >
                  The lens does not pass the whole pupil at field
                  {p.reduced_fields.length > 1 ? "s " : " "}
                  {p.reduced_fields.join(", ")}
                  {p.configuration !== undefined &&
                    ` (${nameOf(p.configuration)})`}
                  : these results are for the part it passes.
                </p>
              ),
          )}
          {!!(result.added_fields ?? positions[0]?.added_fields)?.length && (
            <p className="text-gray-600" data-testid="added-fields">
              Built lenses are not the same on all sides of the axis: the fields
              listed are also taken on the other sides, for the adjustments and
              for these results.
            </p>
          )}
          {!!result.without_cross_terms?.length && (
            <p className="text-gray-600" data-testid="without-cross-terms">
              The estimate leaves out how{" "}
              {result.without_cross_terms.length === result.sensitivities.length
                ? "the tolerances act together"
                : result.without_cross_terms.length > 6
                  ? `${result.without_cross_terms.length} of the tolerances act together with the others`
                  : `${result.without_cross_terms.join(", ")} ${result.without_cross_terms.length > 1 ? "act" : "acts"} together with the others`}
              . Check it with Monte Carlo.
            </p>
          )}
          <div className="flex flex-wrap gap-6">
            <table>
              <tbody>
                {!departures && (
                  <tr>
                    <td className="pr-3 text-gray-600">Nominal</td>
                    <td className="font-mono">{show(result.nominal)}</td>
                  </tr>
                )}
                {PCT_LABELS.map(([key, label]) => (
                  <tr key={key}>
                    <td className="pr-3 text-gray-600">{reached(label)}</td>
                    <td className="font-mono" data-testid={`pct-${key}`}>
                      {show(result.predicted.percentiles[key])}
                    </td>
                  </tr>
                ))}
                <tr>
                  <td className="pr-3 text-gray-600">Mean ± std</td>
                  <td className="font-mono">
                    {show(result.predicted.mean)} ± {show(result.predicted.std)}
                  </td>
                </tr>
                {result.predicted.yield !== null && (
                  <tr>
                    <td className="pr-3 text-gray-600">Yield ({limits})</td>
                    <td className="font-mono" data-testid="yield">
                      {percent(result.predicted.yield)}
                    </td>
                  </tr>
                )}
                <tr>
                  <td className="pr-3 text-gray-600">RSS of changes</td>
                  <td className="font-mono">{show(result.rss_increase)}</td>
                </tr>
              </tbody>
            </table>
            {result.compensators.map((c) => (
              <Adjusted
                key={`${c.compensator}-${c.configuration}`}
                row={c}
                displayUnit={displayUnit}
                where={
                  c.configuration === null
                    ? ", once for all positions"
                    : c.configuration !== undefined
                      ? `, ${nameOf(c.configuration)}`
                      : ""
                }
              />
            ))}
            {mc && (
              <table data-testid="monte-carlo-result">
                <thead>
                  <tr className="text-gray-600">
                    <th className="pr-3 text-left font-medium">
                      Check ({mc.trials + mc.failed_trials} traced builds)
                    </th>
                    <th className="pr-3 text-right font-medium">Predicted</th>
                    <th className="text-right font-medium">Traced</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td className="pr-3 text-gray-600">Mean</td>
                    <td className="pr-3 text-right font-mono">
                      {show(result.predicted.mean)}
                    </td>
                    <td className="text-right font-mono">{show(mc.mean)}</td>
                  </tr>
                  {PCT_LABELS.slice(0, 2).map(([key, label]) => (
                    <tr key={key}>
                      <td className="pr-3 text-gray-600">{label}</td>
                      <td className="pr-3 text-right font-mono">
                        {show(result.predicted.percentiles[key])}
                      </td>
                      <td className="text-right font-mono">
                        {show(mc.percentiles[key])}
                      </td>
                    </tr>
                  ))}
                  {mc.yield !== null && result.predicted.yield !== null && (
                    <tr>
                      <td className="pr-3 text-gray-600">Yield</td>
                      <td className="pr-3 text-right font-mono">
                        {percent(result.predicted.yield)}
                      </td>
                      <td className="text-right font-mono">
                        {percent(mc.yield)}
                        {mc.yield_range && (
                          <div
                            className="text-gray-500"
                            title="95 % confidence interval of a yield counted on this many builds"
                          >
                            {mc.yield_range.map(percent).join(" to ")}
                          </div>
                        )}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            )}
          </div>
          {!!mc?.failed_trials && (
            <p className="text-amber-700" data-testid="failed-builds">
              {mc.failed_trials} of {mc.trials + mc.failed_trials} traced builds
              could not be measured: they are not in the mean and percentiles
              {mc.yield !== null && ", and count as failed in the yield"} (
              <Failures failures={mc.failures} />
              ).
            </p>
          )}
          {result.check && (
            <p
              className={result.check.poor ? "text-amber-700" : "text-gray-500"}
              data-testid="estimate-check"
            >
              {result.check.poor && "This estimate is poor. "}
              {result.check.rms_difference !== null &&
                `On ${result.check.builds - result.check.failed} builds traced exactly it is off by ${show(
                  result.check.rms_difference,
                )}${inUnits} (RMS), ${(
                  100 * (result.check.relative_difference ?? 0)
                ).toFixed(0)} % of the spread of the builds. `}
              {result.check.failed > 0 && (
                <>
                  {result.check.failed} of {result.check.builds} builds could
                  not be measured (
                  <Failures failures={result.check.failures} />
                  ), which the estimate does not know.{" "}
                </>
              )}
              {result.check.poor &&
                "Rely on the Monte Carlo check below, or use smaller limits."}
            </p>
          )}

          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={monteCarlo}
              disabled={busy !== null}
              className="px-2 py-1 border border-gray-300 rounded hover:bg-gray-50 disabled:opacity-40"
              title="Trace and refocus real random builds to confirm the prediction (slower)"
            >
              {busy === "mc" ? "Tracing builds..." : "Check with Monte Carlo"}
            </button>
            <label className="flex items-center gap-1 text-gray-600">
              builds
              <input
                value={mcTrials}
                onChange={(e) => setMcTrials(e.target.value)}
                className="w-12 px-1 py-0.5 border border-gray-200 rounded text-right"
              />
            </label>
          </div>

          <LinePlot
            id="tolerance-cumulative"
            series={curves(result)}
            xLabel={
              PROPERTY_LABELS[measured.kind] +
              (departures ? ", largest departure from nominal" : "") +
              (measuredUnit && ` (${measuredUnit})`)
            }
            yLabel={
              result.better === "larger"
                ? "Builds at or above (%)"
                : "Builds at or below (%)"
            }
            yDomain={[0, 100]}
            height={180}
          />

          {ranked.length === 0 && (
            <p className="text-gray-500">
              No tolerances were analysed: the default set covers glass
              elements, and ideal (paraxial) lenses have none.
            </p>
          )}
          <table className="w-full" aria-label="Sensitivities">
            <thead className="text-gray-600">
              <tr>
                <th className="text-left font-medium">Tolerance</th>
                {positions.length > 0 && viewed === null && (
                  <th
                    className="text-left font-medium"
                    title="Where the tolerance does most harm: the changes are those there"
                  >
                    Worst at
                  </th>
                )}
                <th className="text-right font-medium">± Limit</th>
                <th className="text-right font-medium">Change at +</th>
                <th className="text-right font-medium">Change at −</th>
                <th className="w-1/3" />
              </tr>
            </thead>
            <tbody>
              {ranked.map((r) => {
                const inverse = result.inverse_limits?.find(
                  (x) => x.tolerance === r.tolerance,
                );
                return (
                  <tr key={r.tolerance} className="border-t border-gray-100">
                    <td className="py-0.5">
                      <span className="font-mono text-gray-400 mr-1">
                        {r.tolerance}
                      </span>
                      {r.orientation !== undefined &&
                        !r.tolerance.includes("(") && (
                          <span
                            className="text-gray-500"
                            title="The direction that does most harm, from x toward y; builds have random ones"
                          >
                            at {Math.round((r.orientation * 180) / Math.PI)}°
                          </span>
                        )}
                      {!!r.at_limit?.length && (
                        <span
                          className="ml-1 text-amber-700"
                          title={`At its limit: ${r.at_limit.join(", ")}`}
                        >
                          (adjustment at its limit)
                        </span>
                      )}
                    </td>
                    {r.configuration !== undefined && (
                      <td className="text-gray-600">
                        {nameOf(r.configuration)}
                      </td>
                    )}
                    <td className="text-right font-mono">
                      {Number(
                        limitToDisplay(
                          r.kind,
                          r.limit,
                          displayUnit,
                        ).toPrecision(3),
                      )}{" "}
                      <span className="text-gray-400">
                        {limitUnit(r.kind, displayUnit)}
                      </span>
                      {inverse && Number.isFinite(inverse.limit) && (
                        <div
                          className={
                            inverse.extrapolated
                              ? "text-amber-600"
                              : "text-gray-500"
                          }
                          title={
                            inverse.extrapolated
                              ? "Suggested limit from the budget (extrapolated beyond the analysed limit)"
                              : "Suggested limit from the budget"
                          }
                        >
                          →{" "}
                          {Number(
                            limitToDisplay(
                              r.kind,
                              inverse.limit,
                              displayUnit,
                            ).toPrecision(3),
                          )}
                        </div>
                      )}
                    </td>
                    <td className="text-right font-mono">
                      {change(r.change_plus)}
                    </td>
                    <td className="text-right font-mono">
                      {change(r.change_minus)}
                    </td>
                    <td className="pl-2">
                      <div className="h-2 bg-gray-100 rounded">
                        <div
                          className="h-2 bg-amber-400 rounded"
                          style={{
                            width: `${(100 * Math.max(r.loss, 0)) / maxLoss}%`,
                          }}
                        />
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
