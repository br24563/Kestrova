/**
 * The user's own glass catalogs: import an AGF file, look its glasses up and
 * remove it. A glass is used by typing its name in the Material column; the
 * lens then carries the glass's data itself.
 */
import { useRef, useState } from "react";
import {
  getGlassCatalogs,
  importGlassCatalog,
  removeGlassCatalog,
} from "../../api";
import type { GlassCatalog } from "../../api";

/** Rows listed at once; the search narrows the rest. */
const SHOWN = 50;

const failure = (err: unknown) =>
  err instanceof Error ? err.message : "The glass catalogs are unavailable";

export function GlassCatalogsPanel({ disabled }: { disabled: boolean }) {
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [catalogs, setCatalogs] = useState<GlassCatalog[]>([]);
  const [search, setSearch] = useState("");
  const [warnings, setWarnings] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const run = async (action: () => Promise<string[]>) => {
    setBusy(true);
    setError(null);
    setWarnings([]);
    try {
      setWarnings(await action());
      setCatalogs(await getGlassCatalogs());
    } catch (err) {
      setError(failure(err));
    } finally {
      setBusy(false);
    }
  };

  const toggle = () => {
    setOpen(!open);
    if (!open) void run(async () => []);
  };

  const wanted = search.trim().toLowerCase();
  const rows = catalogs.flatMap((c) =>
    c.glasses
      .filter((g) => g.name.toLowerCase().includes(wanted))
      .map((g) => ({
        ...g,
        catalog: c.name,
        // a built-in glass wins when only the name is typed
        typed: g.built_in ? `${g.name}_${c.name}` : g.name,
      })),
  );

  return (
    <div className="mt-2 text-xs text-gray-600" data-testid="glass-catalogs">
      <button
        onClick={toggle}
        aria-expanded={open}
        title="Import AGF glass catalogs and look up their glasses"
        className="px-3 py-1 border border-gray-400 rounded hover:bg-gray-50"
      >
        My glass catalogs
      </button>
      {open && (
        <div className="mt-2 p-2 border border-gray-200 rounded">
          <input
            ref={fileInput}
            type="file"
            accept=".agf"
            aria-label="Glass catalog file"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = "";
              if (file)
                void run(async () => (await importGlassCatalog(file)).warnings);
            }}
          />
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => fileInput.current?.click()}
              disabled={disabled || busy}
              className="px-2 py-1 border border-gray-300 rounded hover:bg-gray-50 disabled:opacity-40"
            >
              {busy ? "Working..." : "Import .agf"}
            </button>
            {catalogs.map((c) => (
              <span
                key={c.name}
                className="px-2 py-0.5 bg-gray-100 rounded text-gray-700"
              >
                {c.name} ({c.glasses.length}){" "}
                <button
                  onClick={() =>
                    void run(async () => {
                      await removeGlassCatalog(c.name);
                      return [];
                    })
                  }
                  disabled={busy}
                  aria-label={`Remove catalog ${c.name}`}
                  title="Remove this catalog; lenses that use its glasses keep them"
                  className="text-gray-400 hover:text-red-500"
                >
                  ×
                </button>
              </span>
            ))}
          </div>
          {catalogs.length === 0 && !busy && !error && (
            <p className="mt-1 text-gray-500">
              No catalogs yet. Import an AGF file, the glass catalog format of
              OpticStudio, then type a glass&apos;s name in the Material column.
            </p>
          )}
          {error && (
            <p className="mt-1 text-red-500" role="alert">
              {error}
            </p>
          )}
          {warnings.length > 0 && (
            <ul className="mt-1 ml-5 list-disc text-amber-700">
              {warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          )}
          {catalogs.length > 0 && (
            <>
              <input
                aria-label="Find a glass"
                placeholder="Find a glass"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                className="mt-2 px-2 py-1 border border-gray-200 rounded"
              />
              <div className="mt-1 max-h-56 overflow-y-auto">
                <table className="w-full text-left">
                  <thead className="text-gray-500">
                    <tr>
                      <th className="font-medium">Type in Material</th>
                      <th className="font-medium">Catalog</th>
                      <th className="font-medium text-right">nd</th>
                      <th className="font-medium text-right">Vd</th>
                      <th className="font-medium text-right">Range (µm)</th>
                    </tr>
                  </thead>
                  <tbody className="font-mono">
                    {rows.slice(0, SHOWN).map((g) => (
                      <tr key={`${g.catalog}/${g.name}`}>
                        <td>{g.typed}</td>
                        <td>{g.catalog}</td>
                        <td className="text-right">
                          {g.nd === null ? "—" : g.nd.toFixed(5)}
                        </td>
                        <td className="text-right">
                          {g.vd === null ? "—" : g.vd.toFixed(2)}
                        </td>
                        <td className="text-right">
                          {g.range_um === null
                            ? "—"
                            : g.range_um.map((v) => v.toFixed(2)).join("–")}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {rows.length > SHOWN && (
                <p className="text-gray-500">
                  {SHOWN} of {rows.length} glasses shown; search to narrow them.
                </p>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}
