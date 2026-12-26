/**
 * Where a merit operand or a constraint is measured: the surface, field,
 * wavelength, pupil point, spatial frequency or Zernike term its property
 * takes, or the Python target it is. Shared by the merit and constraint tables.
 */
import type { LensData, LensTarget } from "../../types";
import { SURFACE_CONSTRAINTS } from "../../types";
import {
  FIELD_PROPERTIES,
  MTF_PROPERTIES,
  RAY_PROPERTIES,
  WAVELENGTH_PROPERTIES,
  ZERNIKE_NAMES,
  ZERNIKE_TERMS,
} from "./properties";

const INPUT = "border border-gray-200 rounded px-1 text-right";
const SELECT = "bg-transparent text-xs py-0.5";

/** Stands for the value of a Python target that was not run. */
export function NotRun({ reason }: { reason: string }) {
  return (
    <span className="text-amber-700" title={reason}>
      not run
    </span>
  );
}

export function TargetSettings({
  label,
  target,
  lens,
  onChange,
  allFields,
}: {
  /** Of the row, for the inputs' names: "Operand 1". */
  label: string;
  target: LensTarget;
  lens: LensData;
  onChange: (patch: Partial<LensTarget>) => void;
  /** Ways to measure over the whole field table, offered with its fields. */
  allFields?: {
    options: [string, string][];
    value: string | null;
    onChange: (value: string | null) => void;
  };
}) {
  const { kind } = target;
  const isRay = RAY_PROPERTIES.includes(kind);
  const isMtf = MTF_PROPERTIES.includes(kind);
  const fieldCount = lens.fields?.length ?? 3;

  /** An index into a list, with a first entry that stands for null. */
  const choice = (
    name: "surface" | "field" | "wavelength",
    none: string,
    options: string[],
  ) => (
    <select
      aria-label={`${label} ${name}`}
      value={
        name === "field" && allFields?.value
          ? allFields.value
          : target[name] == null
            ? "none"
            : String(target[name])
      }
      onChange={(e) => {
        const { value } = e.target;
        if (name === "field" && allFields) {
          const all = allFields.options.some(([key]) => key === value);
          allFields.onChange(all ? value : null);
          if (all) return;
        }
        onChange({ [name]: value === "none" ? null : parseInt(value, 10) });
      }}
      className={SELECT}
    >
      {name === "field" &&
        allFields?.options.map(([key, text]) => (
          <option key={key} value={key}>
            {text}
          </option>
        ))}
      <option value="none">{none}</option>
      {options.map((text, i) => (
        <option key={i} value={i}>
          {text}
        </option>
      ))}
    </select>
  );

  /** A number committed on blur; `accept` says which are allowed. */
  const number = (
    name: "pupil_x" | "pupil_y" | "frequency",
    title: string,
    accept: (v: number) => boolean,
  ) => {
    const shown = String(target[name] ?? 0);
    return (
      <input
        key={`${kind}-${name}-${shown}`}
        aria-label={`${label} ${title}`}
        title={title}
        defaultValue={shown}
        onBlur={(e) => {
          const v = Number(e.target.value);
          if (e.target.value.trim() === "" || !accept(v))
            e.target.value = shown;
          else if (v !== Number(shown)) onChange({ [name]: v });
        }}
        className={`w-12 ${INPUT}`}
      />
    );
  };

  if (SURFACE_CONSTRAINTS.includes(kind))
    return (
      <input
        aria-label={`${label} surface`}
        type="number"
        min={0}
        value={target.surface ?? 0}
        onChange={(e) => onChange({ surface: parseInt(e.target.value, 10) })}
        className={`w-12 ${INPUT}`}
      />
    );
  if (kind === "python")
    return (
      <select
        aria-label={`${label} function`}
        value={target.function ?? ""}
        onChange={(e) => onChange({ function: e.target.value })}
        className={SELECT}
      >
        {(lens.python_targets ?? []).map((t) => (
          <option key={t.name} value={t.name}>
            {t.name}
          </option>
        ))}
      </select>
    );
  if (!FIELD_PROPERTIES.includes(kind))
    return <span className="text-gray-300">—</span>;
  return (
    <span className="flex flex-wrap items-center gap-1">
      {isRay &&
        choice(
          "surface",
          "Image",
          lens.surfaces.map((_, i) => `Surface ${i}`),
        )}
      {choice(
        "field",
        "Last field",
        Array.from({ length: fieldCount }, (_, i) => `Field ${i + 1}`),
      )}
      {WAVELENGTH_PROPERTIES.includes(kind) &&
        choice(
          "wavelength",
          isMtf ? "All wavelengths" : "Reference wavelength",
          lens.wavelengths.map((w) => `${Number((w * 1e9).toFixed(2))} nm`),
        )}
      {isRay && (
        <span
          className="flex items-center gap-1 text-gray-400"
          title="Where the ray crosses the aperture stop, as fractions of its radius; (0, 0) is the chief ray"
        >
          pupil
          {number(
            "pupil_x",
            "pupil x",
            (v) => Math.hypot(v, target.pupil_y ?? 0) <= 1,
          )}
          {number(
            "pupil_y",
            "pupil y",
            (v) => Math.hypot(target.pupil_x ?? 0, v) <= 1,
          )}
        </span>
      )}
      {isMtf && (
        <span className="flex items-center gap-1 text-gray-400">
          at
          {number("frequency", "frequency", (v) => v > 0 && Number.isFinite(v))}
          cycles/mm
        </span>
      )}
      {kind === "zernike" && (
        <select
          aria-label={`${label} term`}
          title="Noll's order and normalisation, as in the wavefront analysis"
          value={target.term ?? 4}
          onChange={(e) => onChange({ term: parseInt(e.target.value, 10) })}
          className={SELECT}
        >
          {Array.from({ length: ZERNIKE_TERMS }, (_, i) => (
            <option key={i} value={i + 1}>
              Z{i + 1}
              {ZERNIKE_NAMES[i] ? ` ${ZERNIKE_NAMES[i]}` : ""}
            </option>
          ))}
        </select>
      )}
    </span>
  );
}
