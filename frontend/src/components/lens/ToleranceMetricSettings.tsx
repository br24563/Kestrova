/**
 * What tolerancing measures: any property a merit operand can be on, at one
 * field, or its average or worst value over the fields, with the limits a
 * build must keep, from which the yield follows.
 */
import type {
  LengthUnit,
  LensConstraintKind,
  LensData,
  ToleranceMetric,
} from "../../types";
import { TargetSettings } from "./TargetSettings";
import {
  FIELD_PROPERTIES,
  MTF_PROPERTIES,
  PROPERTY_LABELS,
  fromDisplayValue,
  propertyOptions,
  settingsFor,
  showValue,
  toDisplayValue,
  unitLabel,
  whereMeasured,
} from "./properties";

/** The RMS wavefront error over the whole field. */
export const DEFAULT_METRIC: ToleranceMetric = {
  kind: "wavefront_rms",
  over_fields: "average",
};

const RMS_PROPERTIES: LensConstraintKind[] = ["spot_rms", "wavefront_rms"];

/** "MTF, tangential (50 cycles/mm), worst field" */
export function metricName(m: ToleranceMetric): string {
  let field = "";
  if (m.over_fields === "worst") field = ", worst field";
  else if (m.over_fields)
    field = RMS_PROPERTIES.includes(m.kind)
      ? ", whole field"
      : ", average of the fields";
  else if (FIELD_PROPERTIES.includes(m.kind))
    field = m.field == null ? ", last field" : `, field ${m.field + 1}`;
  return `${PROPERTY_LABELS[m.kind]}${whereMeasured(m)}${field}`;
}

/** A value of the metric in display units, without the unit. */
export function showMetric(
  m: ToleranceMetric,
  v: number | null | undefined,
  unit: LengthUnit,
): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  if (m.kind === "wavefront_rms" || MTF_PROPERTIES.includes(m.kind))
    return v.toFixed(4);
  return String(Number(toDisplayValue(m.kind, v, unit).toPrecision(5)));
}

export function ToleranceMetricSettings({
  metric,
  lens,
  displayUnit,
  onChange,
}: {
  metric: ToleranceMetric;
  lens: LensData;
  displayUnit: LengthUnit;
  onChange: (update: (m: ToleranceMetric) => ToleranceMetric) => void;
}) {
  const { kind } = metric;
  const unit = unitLabel(kind, displayUnit);

  const setKind = (next: LensConstraintKind) =>
    onChange((m) => ({
      ...settingsFor(next, m, lens),
      configuration: m.configuration,
      over_fields: FIELD_PROPERTIES.includes(next) ? m.over_fields : null,
    }));

  /** A limit in display units, committed on blur; empty for none. */
  const limit = (name: "minimum" | "maximum", text: string) => {
    const shown = showValue(kind, metric[name], displayUnit);
    return (
      <label className="flex items-center gap-1">
        {text}
        <input
          key={`${kind}-${shown}`}
          aria-label={`Metric ${name}`}
          defaultValue={shown}
          placeholder="none"
          onBlur={(e) => {
            const typed = e.target.value.trim();
            const v = Number(typed);
            if (!Number.isFinite(v)) e.target.value = shown;
            else if (typed !== shown)
              onChange((m) => ({
                ...m,
                [name]:
                  typed === "" ? null : fromDisplayValue(kind, v, displayUnit),
              }));
          }}
          className="w-16 px-1 py-0.5 border border-gray-200 rounded text-right"
        />
      </label>
    );
  };

  return (
    <div className="flex flex-wrap items-center gap-2 text-gray-600">
      <label className="flex items-center gap-1">
        Measure
        <select
          aria-label="Metric property"
          value={kind}
          onChange={(e) => setKind(e.target.value as LensConstraintKind)}
          className="py-0.5 border border-gray-200 rounded bg-white"
        >
          {propertyOptions(lens).map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      </label>
      <TargetSettings
        label="Metric"
        target={metric}
        lens={lens}
        onChange={(patch) => onChange((m) => ({ ...m, ...patch }))}
        allFields={{
          options: [
            [
              "average",
              RMS_PROPERTIES.includes(kind)
                ? "Whole field"
                : "Average of fields",
            ],
            ["worst", "Worst field"],
          ],
          value: metric.over_fields ?? null,
          onChange: (value) =>
            onChange((m) => ({
              ...m,
              over_fields: value as ToleranceMetric["over_fields"],
              field: null,
            })),
        }}
      />
      <span
        className="flex flex-wrap items-center gap-1"
        title="Optional: the share of the builds within these limits is the yield"
      >
        Passes if
        {!RMS_PROPERTIES.includes(kind) && limit("minimum", "at least")}
        {!MTF_PROPERTIES.includes(kind) && limit("maximum", "at most")}
        {unit}
      </span>
    </div>
  );
}
