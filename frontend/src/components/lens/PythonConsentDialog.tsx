/**
 * Asks before a lens's Python targets may run: shows all of their code, and
 * says what approving means. The buttons come after the code, so whoever
 * approves has passed all of it. Nothing runs unless it is approved here (or
 * beside the code in the editor); the engine holds to that.
 */
import { useEffect, useRef } from "react";
import type { PythonTarget } from "../../types";
import type { Approval } from "./pythonTargets";

export const RIGHTS_WARNING =
  "Approved code runs on this computer with all your rights, like any " +
  "program you start: it can read, change and delete your files and use the " +
  "network. There is no sandbox.";

export function PythonConsentDialog({
  targets,
  approvalOf,
  onApprove,
  onRefuse,
}: {
  targets: PythonTarget[];
  approvalOf: (code: string) => Approval | undefined;
  onApprove: (targets: PythonTarget[]) => void;
  onRefuse: () => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => box.current?.focus(), []);
  const allowed = targets.filter((t) => !approvalOf(t.code)?.problem);
  const many = targets.length > 1;

  return (
    <div className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-6">
      <div
        ref={box}
        role="dialog"
        aria-modal="true"
        aria-label="Python code in this lens"
        tabIndex={-1}
        onKeyDown={(e) => {
          if (e.key === "Escape") onRefuse();
        }}
        className="bg-white rounded-lg shadow-xl max-w-3xl w-full max-h-full overflow-y-auto p-5 text-sm text-gray-700 outline-none"
      >
        <h3 className="text-base font-semibold text-gray-800">
          This lens carries Python code
        </h3>
        <p className="mt-2">
          {many
            ? `${targets.length} of its merit targets are`
            : "One of its merit targets is"}{" "}
          written in Python and {many ? "have" : "has"} not been approved on
          this computer. {RIGHTS_WARNING}
        </p>
        <p className="mt-2 font-medium">
          Approve it only if you understand the code below, or trust whoever
          wrote it.
        </p>
        {targets.map((t, i) => {
          const problem = approvalOf(t.code)?.problem;
          return (
            <section key={i} className="mt-3">
              <h4 className="font-medium">
                {t.name}{" "}
                <span className="text-xs font-normal text-gray-400">
                  {t.code.split("\n").length} lines
                </span>
              </h4>
              <pre
                data-testid={`python-code-${i}`}
                className="mt-1 p-2 bg-gray-50 border border-gray-200 rounded font-mono text-xs whitespace-pre-wrap break-all"
              >
                {t.code}
              </pre>
              {problem && (
                <p className="mt-1 text-red-600" role="alert">
                  It cannot be approved: {problem}.
                </p>
              )}
            </section>
          );
        })}
        <p className="mt-3 text-gray-500">
          If you do not approve it, the lens opens as usual, and what uses the
          code is reported as not run. You can decide later under Python
          targets.
        </p>
        <div className="mt-3 flex justify-end gap-2">
          <button
            onClick={onRefuse}
            className="px-3 py-1.5 border border-gray-300 rounded hover:bg-gray-50"
          >
            Do not run it
          </button>
          <button
            onClick={() => onApprove(allowed)}
            disabled={allowed.length === 0}
            className="px-3 py-1.5 bg-amber-600 text-white rounded hover:bg-amber-700 disabled:opacity-40"
          >
            Approve this code
          </button>
        </div>
      </div>
    </div>
  );
}
