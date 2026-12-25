/**
 * The lens's merit targets written in Python: their names, their code, and
 * whether it is approved on this computer. Code written here is approved with
 * the button beside it, code that came with the lens in the dialog that shows
 * all of it. A change has to be approved again.
 */
import { useState } from "react";
import type { LensData, PythonTarget } from "../../types";
import { RIGHTS_WARNING } from "./PythonConsentDialog";
import {
  addPythonTarget,
  removePythonTarget,
  renamePythonTarget,
  setPythonCode,
} from "./pythonTargets";
import type { Approval, PythonApprovals } from "./pythonTargets";

const BUTTON =
  "px-2 py-0.5 text-xs border border-gray-300 rounded hover:bg-gray-50 disabled:opacity-40";

/** What the view of the lens offers (optics/python_targets.py, LensView). */
const REFERENCE: [string, string][] = [
  [
    "lens.value(kind, field=…, surface=…, …)",
    'any built-in target: "distortion", "mtf_average" with frequency=50, …',
  ],
  [
    "lens.ray(field, pupil_x, pupil_y, surface, wavelength)",
    "one real ray: .x .y .z .dir_x .dir_y .dir_z .incidence .refraction",
  ],
  ["lens.spot_rms(field), lens.wavefront_rms(field)", "m, waves"],
  ["lens.efl, lens.bfl, lens.f_number, lens.first_order()", "paraxial data"],
  [
    "lens.get(surface, name), lens.material(surface), len(lens)",
    'the prescription: "radius", "thickness", "conic", …',
  ],
  ["lens.num_fields, lens.wavelengths, lens.configuration", "counted from 0"],
];

function Row({
  target,
  index,
  approval,
  own,
  onCode,
  onRename,
  onRemove,
  onApprove,
  onWithdraw,
}: {
  target: PythonTarget;
  index: number;
  approval: Approval | undefined;
  own: boolean;
  onCode: (code: string) => void;
  onRename: (name: string) => boolean;
  onRemove: () => void;
  onApprove: (code: string) => void;
  onWithdraw: () => void;
}) {
  // The text being typed, until the stored code changes (undo). The row is
  // not remounted then: the click that ended the typing would be lost.
  const [stored, setStored] = useState(target.code);
  const [draft, setDraft] = useState(target.code);
  if (stored !== target.code) {
    setStored(target.code);
    setDraft(target.code);
  }
  const label = `Python target ${index + 1}`;
  const approved = draft === target.code && approval?.approved === true;
  const problem = draft === target.code ? approval?.problem : null;
  return (
    <div className="mt-2 border border-gray-200 rounded p-2">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <input
          key={target.name}
          aria-label={`${label} name`}
          defaultValue={target.name}
          onBlur={(e) => {
            const name = e.target.value.trim();
            if (name !== target.name && !onRename(name))
              e.target.value = target.name;
          }}
          className="w-40 border border-gray-200 rounded px-1 py-0.5"
        />
        <span
          data-testid={`python-status-${index}`}
          className={`px-1.5 py-0.5 rounded ${
            approved
              ? "bg-green-100 text-green-800"
              : "bg-amber-100 text-amber-800"
          }`}
        >
          {approved ? "Approved on this computer" : "Not approved: not run"}
        </span>
        <span className="ml-auto flex gap-2">
          {approved ? (
            <button onClick={onWithdraw} className={BUTTON}>
              Withdraw approval
            </button>
          ) : (
            <button
              onClick={() => onApprove(draft)}
              disabled={!!problem}
              title={RIGHTS_WARNING}
              className="px-2 py-0.5 text-xs bg-amber-600 text-white rounded hover:bg-amber-700 disabled:opacity-40"
            >
              {own ? "Approve this code" : "Read and approve…"}
            </button>
          )}
          <button
            aria-label={`Remove ${label}`}
            title="Remove it, with the operands and constraints on it"
            onClick={onRemove}
            className="text-gray-400 hover:text-red-600"
          >
            ✕
          </button>
        </span>
      </div>
      <textarea
        aria-label={`${label} code`}
        value={draft}
        spellCheck={false}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={() => {
          if (draft !== target.code) onCode(draft);
        }}
        rows={Math.min(Math.max(draft.split("\n").length, 4), 24)}
        className="mt-1 w-full font-mono text-xs border border-gray-200 rounded p-2 bg-gray-50"
      />
      {problem && (
        <p className="text-xs text-red-600" role="alert">
          It cannot be approved: {problem}.
        </p>
      )}
    </div>
  );
}

export function PythonTargetsPanel({
  lens,
  approvals,
  onChange,
}: {
  lens: LensData;
  approvals: PythonApprovals;
  onChange: (lens: LensData) => void;
}) {
  const targets = lens.python_targets ?? [];
  const change = (next: LensData) => {
    next.python_targets?.forEach((t, i) => {
      if (t.code !== targets[i]?.code)
        approvals.edited(targets[i]?.code, t.code);
    });
    onChange(next);
  };
  return (
    <div className="mt-3" data-testid="python-targets">
      <div className="flex items-center gap-2 mb-1">
        <h4 className="text-xs font-semibold text-gray-700">Python targets</h4>
        <span className="text-[11px] text-gray-400">
          your own functions, for operands and constraints
        </span>
        <button
          onClick={() => change(addPythonTarget(lens))}
          className={`ml-auto ${BUTTON}`}
        >
          Add Python target
        </button>
      </div>
      {targets.map((t, i) => (
        <Row
          key={i}
          target={t}
          index={i}
          approval={approvals.of(t.code)}
          own={approvals.isOwn(t.code)}
          onCode={(code) => change(setPythonCode(lens, i, code))}
          onRename={(name) => {
            const next = renamePythonTarget(lens, i, name);
            if (next) change(next);
            return next !== null;
          }}
          onRemove={() => onChange(removePythonTarget(lens, i))}
          onApprove={(code) => {
            if (code !== t.code) change(setPythonCode(lens, i, code));
            const target = { name: t.name, code };
            if (approvals.isOwn(code)) approvals.approve([target]);
            else approvals.review(target);
          }}
          onWithdraw={() => approvals.withdraw(t)}
        />
      ))}
      {approvals.error && targets.length > 0 && (
        <p className="text-xs text-red-500 mt-1" role="alert">
          {approvals.error}
        </p>
      )}
      {targets.length > 0 && (
        <div className="mt-1 text-[11px] text-gray-500 space-y-1">
          <p>{RIGHTS_WARNING} A change to the code has to be approved again.</p>
          <details>
            <summary className="cursor-pointer">
              What <code>target(lens)</code> can read
            </summary>
            <dl className="mt-1">
              {REFERENCE.map(([call, text]) => (
                <div key={call}>
                  <dt className="inline font-mono text-gray-700">{call}</dt>{" "}
                  <dd className="inline">{text}</dd>
                </div>
              ))}
            </dl>
            <p>
              It returns a number. Units are m and rad; surfaces and fields
              count from 0. <code>np</code> and <code>math</code> are there. It
              is stopped after 30 seconds.
            </p>
          </details>
        </div>
      )}
    </div>
  );
}
