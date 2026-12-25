/**
 * Merit targets written in Python: edits on the lens's list, and which of
 * them the user has approved on this computer. The engine decides what may
 * run (optics/python_targets.py); this only asks it and tells it.
 */
import { useEffect, useRef, useState } from "react";
import {
  approvePythonTarget,
  pythonTargetStatus,
  withdrawPythonTarget,
} from "../../api";
import type { LensData, LensTarget, PythonTarget } from "../../types";

export const NEW_TARGET_CODE = `def target(lens):
    """The largest RMS spot of the field table, in um."""
    return max(lens.spot_rms(k) for k in range(lens.num_fields)) * 1e6
`;

/** The lens with every constraint and operand passed through `change`. */
function mapTargets(
  lens: LensData,
  change: <T extends LensTarget>(target: T) => T[],
): LensData {
  return {
    ...lens,
    ...(lens.constraints && {
      constraints: lens.constraints.flatMap(change),
    }),
    ...(lens.merit && {
      merit: { ...lens.merit, operands: lens.merit.operands.flatMap(change) },
    }),
  };
}

export function addPythonTarget(lens: LensData): LensData {
  const targets = lens.python_targets ?? [];
  let n = targets.length + 1;
  while (targets.some((t) => t.name === `target ${n}`)) n += 1;
  const added = { name: `target ${n}`, code: NEW_TARGET_CODE };
  return { ...lens, python_targets: [...targets, added] };
}

export function setPythonCode(
  lens: LensData,
  index: number,
  code: string,
): LensData {
  return {
    ...lens,
    python_targets: (lens.python_targets ?? []).map((t, i) =>
      i === index ? { ...t, code } : t,
    ),
  };
}

/** Rename a target, and what uses it; null if the name cannot be used. */
export function renamePythonTarget(
  lens: LensData,
  index: number,
  name: string,
): LensData | null {
  const targets = lens.python_targets ?? [];
  const old = targets[index].name;
  if (name === "" || name.length > 60) return null;
  if (targets.some((t, i) => i !== index && t.name === name)) return null;
  return {
    ...mapTargets(lens, (t) => [
      t.function === old ? { ...t, function: name } : t,
    ]),
    python_targets: targets.map((t, i) => (i === index ? { ...t, name } : t)),
  };
}

/** Remove a target with the constraints and operands on it. */
export function removePythonTarget(lens: LensData, index: number): LensData {
  const targets = lens.python_targets ?? [];
  const { name } = targets[index];
  return {
    ...mapTargets(lens, (t) => (t.function === name ? [] : [t])),
    python_targets: targets.filter((_, i) => i !== index),
  };
}

export interface Approval {
  approved: boolean;
  /** Why the code cannot be approved. */
  problem: string | null;
}

export interface PythonApprovals {
  /** What the engine says about this code (undefined: not known yet). */
  of: (code: string) => Approval | undefined;
  /** Targets that came with a lens and that the user has not seen yet. */
  asking: PythonTarget[];
  /** Close the question, approving none. */
  refuse: () => void;
  /** Approve exactly this code. Only from the user's click beside it. */
  approve: (targets: PythonTarget[]) => Promise<void>;
  withdraw: (target: PythonTarget) => Promise<void>;
  /**
   * The user changed `from` (undefined: a new target) into `code` here, so
   * do not ask about it now.
   */
  edited: (from: string | undefined, code: string) => void;
  /**
   * Whether the user wrote this code here, or had approved what it was
   * written from. Such code is approved with the button beside it; any other,
   * changed here or not, only where all of it is shown.
   */
  isOwn: (code: string) => boolean;
  /** Ask about this target. */
  review: (target: PythonTarget) => void;
  error: string | null;
}

/**
 * Which Python targets of the lens are approved. When a lens brings code
 * that is not (a project was opened, a script sent a lens), `asking` holds
 * it, once.
 */
export function usePythonApprovals(lens: LensData | null): PythonApprovals {
  const [known, setKnown] = useState<Record<string, Approval>>({});
  const [asking, setAsking] = useState<PythonTarget[]>([]);
  const [error, setError] = useState<string | null>(null);
  const seen = useRef(new Set<string>());
  const own = useRef(new Set<string>());
  const targets = lens?.python_targets ?? [];
  const key = JSON.stringify(targets);

  useEffect(() => {
    const current: PythonTarget[] = JSON.parse(key);
    // a question about a lens that is no longer open is void
    setAsking((asked) =>
      asked.filter((a) => current.some((t) => t.code === a.code)),
    );
    if (current.length === 0) return;
    let stale = false;
    pythonTargetStatus(current)
      .then(({ targets: found }) => {
        if (stale) return;
        const answers = found.map(({ approved, problem }) => ({
          approved,
          problem,
        }));
        // an approval given while this was on its way is newer
        setKnown((k) => ({
          ...Object.fromEntries(current.map((t, i) => [t.code, answers[i]])),
          ...k,
        }));
        const unseen = current.filter(
          (t, i) => !answers[i].approved && !seen.current.has(t.code),
        );
        unseen.forEach((t) => seen.current.add(t.code));
        if (unseen.length > 0) setAsking(unseen);
      })
      .catch((err) => {
        if (!stale) setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      stale = true;
    };
  }, [key]);

  const record = async (
    change: typeof approvePythonTarget,
    list: PythonTarget[],
  ) => {
    setError(null);
    try {
      for (const target of list) {
        const { approved, problem } = await change(target);
        setKnown((k) => ({ ...k, [target.code]: { approved, problem } }));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return {
    of: (code) => known[code],
    asking,
    refuse: () => setAsking([]),
    approve: async (list) => {
      setAsking([]);
      await record(approvePythonTarget, list);
    },
    withdraw: (target) => record(withdrawPythonTarget, [target]),
    edited: (from, code) => {
      seen.current.add(code);
      if (from === undefined || own.current.has(from) || known[from]?.approved)
        own.current.add(code);
    },
    isOwn: (code) => own.current.has(code) || known[code]?.approved === true,
    review: (target) => setAsking([target]),
    error,
  };
}
