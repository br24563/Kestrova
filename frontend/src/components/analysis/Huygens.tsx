/**
 * What the Huygens PSF and MTF have in common in the editor: the choice of a
 * curved image surface, and what the result says about its accuracy. The
 * Huygens sum adds up the wavelets of the rays on the image surface itself.
 */

import { useState } from "react";
import type { HuygensQuality } from "../../api";

export const WHEN_HUYGENS =
  "Huygens: the rays' wavelets added up on the image surface itself. Prefer it for a tilted or curved image surface and for fast lenses (NA above about 0.2). It takes longer, and cannot be used for very blurred images.";

/** A radius typed in: null for a flat surface, undefined if it is no number. */
export function parseRadius(text: string): number | null | undefined {
  if (text.trim() === "") return null;
  const value = Number(text);
  if (!Number.isFinite(value)) return undefined;
  return value === 0 ? null : value;
}

/** Calculates when the field is left or Enter is pressed. */
export function ImageRadiusInput({
  onChange,
}: {
  onChange: (radiusMm: number | null) => void;
}) {
  const [text, setText] = useState("");
  const radius = parseRadius(text);
  const commit = () => {
    if (radius !== undefined) onChange(radius);
  };
  return (
    <label
      className="flex items-center gap-1 text-gray-600"
      title="Radius of curvature of the image surface, positive with its centre beyond the image (for light travelling to the right). Empty: flat."
    >
      Image radius
      <input
        aria-label="Image surface radius"
        aria-invalid={radius === undefined}
        placeholder="flat"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter") commit();
        }}
        className={`w-16 px-1 py-0.5 border rounded text-right ${
          radius === undefined ? "border-red-400" : "border-gray-200"
        }`}
      />
      mm
    </label>
  );
}

export function HuygensNotes({
  data,
  children,
}: {
  data: HuygensQuality;
  children?: React.ReactNode;
}) {
  return (
    <div className="space-y-1" data-testid="huygens-notes">
      {data.warnings.map((w) => (
        <p key={w} className="text-amber-700">
          {w}.
        </p>
      ))}
      <p className="text-gray-500">
        Estimated error{" "}
        {data.error < 1e-4 ? "below 0.0001" : data.error.toPrecision(1)}
        {data.incidence_deg >= 0.5 &&
          `; the chief ray meets the image surface at ${data.incidence_deg.toFixed(1)}°`}
        .{children}
      </p>
    </div>
  );
}
