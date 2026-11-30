/**
 * Main application component for Kestrova.
 *
 * This component manages the application state and renders the
 * optical system editor, optical bench visualization, analysis panel,
 * and spot diagram.
 */

import { useState, useEffect, useCallback, useRef } from "react";
import type {
  OpticalSystem,
  OpticalComponent,
  ThinLens,
  SphericalSurface,
  ThickLens,
  ApertureStop,
  Mirror,
  RayTraceResult,
  AnalysisResult,
  LengthUnit,
  LensData,
  LensResolveResult,
} from "./types";
import {
  getDefaultSystem,
  traceRays,
  analyzeSystem,
  listSystems,
  saveSystem,
  loadSystem,
  deleteSystem,
  getPresets,
  getPreset,
  lensFromSystem,
  type SystemMetadata,
  type PresetInfo,
} from "./api";
import { OpticalBench } from "./components/OpticalBench";
import { ComponentEditor } from "./components/ComponentEditor";
import { AnalysisPanel } from "./components/AnalysisPanel";
import { SpotDiagram } from "./components/SpotDiagram";
import { AIChatPanel } from "./components/AIChatPanel";
import { OptimizationPanel } from "./components/OptimizationPanel";
import { DiffractionPanel } from "./components/DiffractionPanel";
import { SeidelPanel } from "./components/SeidelPanel";
import { TolerancePanel } from "./components/TolerancePanel";
import { ComparisonPanel } from "./components/ComparisonPanel";
import { RayFanPlot } from "./components/analysis/RayFanPlot";
import { OPDPlot } from "./components/analysis/OPDPlot";
import { FieldCurvaturePlot } from "./components/analysis/FieldCurvaturePlot";
import { MtfPlot } from "./components/analysis/MtfPlot";
import { PsfPlot } from "./components/analysis/PsfPlot";
import { FieldPlotsPanel } from "./components/analysis/FieldPlotsPanel";
import { PolarizationPanel } from "./components/analysis/PolarizationPanel";
import { EnvironmentPanel } from "./components/analysis/EnvironmentPanel";
import { GhostTracePanel } from "./components/analysis/GhostTracePanel";
import { BeamPanel } from "./components/analysis/BeamPanel";
import { ImageSimulationPanel } from "./components/analysis/ImageSimulationPanel";
import { LensLayoutPanel } from "./components/analysis/LensLayoutPanel";
import { ChromaticAberrationPlot } from "./components/analysis/ChromaticAberrationPlot";
import { GhostAnalysisPanel } from "./components/analysis/GhostAnalysisPanel";
import { AdvancedOptimizationPanel } from "./components/optimization/AdvancedOptimizationPanel";
import { ReportGenerator } from "./components/report/ReportGenerator";
import { DesignReportPanel } from "./components/report/DesignReportPanel";
import { DrawingsPanel } from "./components/report/DrawingsPanel";
import { ScriptConsole } from "./components/script/ScriptConsole";
import { LensDataEditor } from "./components/lens/LensDataEditor";
import { LoadingSpinner } from "./components/LoadingSpinner";
import { ErrorMessage } from "./components/ErrorMessage";
import { useTheme } from "./context/ThemeContext";
import { useHistory } from "./hooks/useHistory";
import { DEFAULT_LENGTH_UNIT, LENGTH_UNIT_LABELS } from "./types";

const STORAGE_KEY = "ai-optical-design-engineer-system";

// Analysis tabs under the optical bench; only the active one is mounted,
// so only it queries the backend.
const ANALYSIS_TABS = [
  { id: "layout", label: "Lens Layout" },
  { id: "ray-fan", label: "Ray Fan" },
  { id: "opd", label: "OPD" },
  { id: "field", label: "Field Curvature" },
  { id: "mtf", label: "MTF" },
  { id: "psf", label: "PSF" },
  { id: "field-plots", label: "Distortion & Colour" },
  { id: "polarization", label: "Polarization" },
  { id: "environment", label: "Environment" },
  { id: "beam", label: "Gaussian Beam" },
  { id: "image-sim", label: "Image Simulation" },
  { id: "chromatic", label: "Chromatic" },
  { id: "ghosts", label: "Ghosts" },
  { id: "optimize", label: "Advanced Optimization" },
  { id: "report", label: "Report" },
  { id: "drawings", label: "Drawings" },
  { id: "script", label: "Script" },
] as const;
type AnalysisTab = (typeof ANALYSIS_TABS)[number]["id"];

// The original component editor is hidden: the component list, the
// optical bench and its own optimization, tolerance and comparison panels.
// The Lens Data Editor replaces them. To show them again, run
//   localStorage.setItem("kestrova.componentEditor", "1")
// in the developer console and reload.
const SHOW_COMPONENT_EDITOR = (() => {
  try {
    return localStorage.getItem("kestrova.componentEditor") === "1";
  } catch {
    return false;
  }
})();
// The Advanced Optimization tab works on the component system.
const VISIBLE_TABS = ANALYSIS_TABS.filter(
  (tab) => SHOW_COMPONENT_EDITOR || tab.id !== "optimize",
);

function App() {
  // Theme
  const { theme, toggleTheme } = useTheme();

  // Application state
  const [system, setSystemState] = useState<OpticalSystem | null>(null);
  const [rayResult, setRayResult] = useState<RayTraceResult | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [selectedComponentId, setSelectedComponentId] = useState<string | null>(
    null,
  );
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [displayUnit, setDisplayUnit] =
    useState<LengthUnit>(DEFAULT_LENGTH_UNIT);
  const [projects, setProjects] = useState<SystemMetadata[]>([]);
  const [projectName, setProjectName] = useState<string>("");
  const [presets, setPresets] = useState<PresetInfo[]>([]);
  // Without the optical bench, the layout tab is the picture of the lens.
  const [analysisTab, setAnalysisTab] = useState<AnalysisTab>(
    SHOW_COMPONENT_EDITOR ? "ray-fan" : "layout",
  );
  // Surface-by-surface prescription shown in the lens data editor
  // Its edits, resolves and optimizations have their own undo history.
  const lensHistory = useHistory<LensData | null>(null);
  const lens = lensHistory.state;
  const [lensDirty, setLensDirty] = useState(false);
  const [showLensEditor, setShowLensEditor] = useState(true);

  // History for system state (undo/redo)
  const systemHistory = useHistory<OpticalSystem | null>(null);
  // Undo/redo act on whichever was edited last: the system or the lens.
  const lastEdited = useRef<"system" | "lens">("system");

  // Wrapper for setSystem that tracks history
  const setSystem = (
    newSystem:
      | OpticalSystem
      | null
      | ((prev: OpticalSystem | null) => OpticalSystem | null),
  ) => {
    lastEdited.current = "system";
    if (typeof newSystem === "function") {
      const newVal = newSystem(systemHistory.state);
      systemHistory.set(newVal);
      setSystemState(newVal);
    } else {
      systemHistory.set(newSystem);
      setSystemState(newSystem);
    }
  };

  // Undo/Redo handlers
  const undoLens = () => {
    lensHistory.undo();
    setLensDirty(true);
  };
  const redoLens = () => {
    lensHistory.redo();
    setLensDirty(true);
  };
  const lensFirst = (can: boolean) => lastEdited.current === "lens" && can;

  const handleUndo = () => {
    if (lensFirst(lensHistory.canUndo) || !systemHistory.canUndo) {
      if (lensHistory.canUndo) undoLens();
      return;
    }
    setSystemState(systemHistory.undo());
  };

  const handleRedo = () => {
    if (lensFirst(lensHistory.canRedo) || !systemHistory.canRedo) {
      if (lensHistory.canRedo) redoLens();
      return;
    }
    setSystemState(systemHistory.redo());
  };

  // Load the default system on mount
  useEffect(() => {
    loadDefaultSystem();
    loadPresets();
  }, []);

  // Trace rays and analyze whenever the system changes
  useEffect(() => {
    if (system) {
      updateSimulation();
    }
  }, [system]);

  // Keyboard shortcuts
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // Ctrl/Cmd + S: Save
      if ((e.ctrlKey || e.metaKey) && e.key === "s") {
        e.preventDefault();
        saveToLocalStorage();
      }
      // Ctrl/Cmd + L: Load
      if ((e.ctrlKey || e.metaKey) && e.key === "l") {
        e.preventDefault();
        loadFromLocalStorage();
      }
      // Ctrl/Cmd + D: Toggle dark mode
      if ((e.ctrlKey || e.metaKey) && e.key === "d") {
        e.preventDefault();
        toggleTheme();
      }
      // Ctrl/Cmd + R: Refresh simulation
      if ((e.ctrlKey || e.metaKey) && e.key === "r") {
        e.preventDefault();
        updateSimulation();
      }
      // Text fields keep the browser's own undo
      const t = e.target as HTMLElement | null;
      const editing =
        !!t &&
        (t.tagName === "INPUT" ||
          t.tagName === "TEXTAREA" ||
          t.tagName === "SELECT" ||
          t.isContentEditable);
      // Ctrl/Cmd + Z: Undo
      if (
        !editing &&
        (e.ctrlKey || e.metaKey) &&
        e.key === "z" &&
        !e.shiftKey
      ) {
        e.preventDefault();
        handleUndo();
      }
      // Ctrl/Cmd + Shift + Z or Ctrl+Y: Redo
      if (
        !editing &&
        (((e.ctrlKey || e.metaKey) &&
          e.shiftKey &&
          e.key.toLowerCase() === "z") ||
          ((e.ctrlKey || e.metaKey) && e.key === "y"))
      ) {
        e.preventDefault();
        handleRedo();
      }
      // Escape: Clear error
      if (e.key === "Escape") {
        setError(null);
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [
    system,
    lens,
    systemHistory.canUndo,
    systemHistory.canRedo,
    lensHistory.canUndo,
    lensHistory.canRedo,
  ]);

  const loadDefaultSystem = async () => {
    try {
      setLoading(true);
      setError(null);
      const response = await getDefaultSystem();
      setSystem(response.system);
      setSelectedComponentId(response.system.components[0]?.id ?? null);
      loadLensData(response.system);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load system");
    } finally {
      setLoading(false);
    }
  };

  const loadPresets = async () => {
    try {
      const presetList = await getPresets();
      setPresets(presetList);
    } catch (err) {
      console.error("Failed to load presets:", err);
    }
  };

  const loadPresetSystem = async (presetId: string) => {
    try {
      setLoading(true);
      setError(null);
      const preset = await getPreset(presetId);
      setSystem(preset.system);
      setSelectedComponentId(preset.system.components[0]?.id ?? null);
      loadLensData(preset.system);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load preset");
    } finally {
      setLoading(false);
    }
  };

  // Show a component system in the lens data editor. A system with no
  // surface prescription leaves the editor empty (the error is shown there
  // when the user converts it explicitly).
  const loadLensData = async (sys: OpticalSystem) => {
    try {
      const { lens: converted } = await lensFromSystem(sys);
      lensHistory.reset(converted);
    } catch (err) {
      console.warn("No lens data for this system:", err);
      lensHistory.reset(null);
    }
    setLensDirty(false);
  };

  const handleLensChange = (next: LensData) => {
    lensHistory.set(next);
    lastEdited.current = "lens";
    setLensDirty(true);
  };

  // A resolved or optimized lens drives the bench and every analysis panel.
  const handleLensResolved = (result: LensResolveResult) => {
    lensHistory.set(result.lens);
    setLensDirty(false);
    setSystem(result.system);
    lastEdited.current = "lens";
    setSelectedComponentId(result.system.components[0]?.id ?? null);
  };

  // The AI assistant returns its edits resolved, like Resolve does.
  const handleAssistantLens = (next: LensData, sys: OpticalSystem) => {
    lensHistory.set(next);
    setLensDirty(false);
    setSystem(sys);
    lastEdited.current = "lens";
    setSelectedComponentId(sys.components[0]?.id ?? null);
  };

  const handleLensImported = (imported: LensData) => {
    lensHistory.set(imported);
    lastEdited.current = "lens";
    setLensDirty(false);
  };

  const updateSimulation = useCallback(async () => {
    if (!system) return;

    try {
      setError(null);
      // Trace rays
      const traceResult = await traceRays(
        system,
        system.analysis_settings.num_rays,
        system.analysis_settings.aperture_fraction,
      );
      setRayResult(traceResult);

      // Analyze system
      const analysisResult = await analyzeSystem(
        system,
        system.analysis_settings.num_rays,
        system.analysis_settings.aperture_fraction,
      );
      setAnalysis(analysisResult);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Simulation failed");
    }
  }, [system]);

  // Update a component's property
  const updateComponent = (
    id: string,
    field: string,
    value: number | string,
  ) => {
    if (!system) return;

    const newComponents = system.components.map((comp) => {
      if (comp.id === id) {
        return { ...comp, [field]: value };
      }
      return comp;
    });

    setSystem({ ...system, components: newComponents });
  };

  // Update object properties
  const updateObject = (field: string, value: number) => {
    if (!system) return;
    setSystem({
      ...system,
      object: { ...system.object, [field]: value },
    });
  };

  // Update image plane position
  const updateImagePlane = (position: number) => {
    if (!system) return;
    setSystem({
      ...system,
      image_plane: { position },
    });
  };

  // Update analysis settings
  const updateAnalysisSettings = (field: string, value: number | string[]) => {
    if (!system) return;
    setSystem({
      ...system,
      analysis_settings: {
        ...system.analysis_settings,
        [field]: value,
      },
    });
  };

  // New components go 20 mm past the end of the last element (not on top
  // of an existing one); the image plane moves back if it would then sit
  // inside the system. Ids are made unique.
  const placeNew = <T extends OpticalComponent>(
    make: (id: string, position: number) => T,
    prefix: string,
  ) => {
    if (!system) return;
    const ends = system.components.map(
      (c) =>
        c.position +
        ("thickness" in c && typeof c.thickness === "number" ? c.thickness : 0),
    );
    const position = ends.length ? Math.max(...ends) + 0.02 : 0.1;
    const used = new Set(system.components.map((c) => c.id));
    let n = system.components.length + 1;
    while (used.has(`${prefix}_${n}`)) n += 1;
    const comp = make(`${prefix}_${n}`, position);
    const end =
      position +
      ("thickness" in comp && typeof comp.thickness === "number"
        ? comp.thickness
        : 0);
    const imagePlane =
      system.image_plane.position <= end
        ? { ...system.image_plane, position: end + 0.05 }
        : system.image_plane;
    setSystem({
      ...system,
      components: [...system.components, comp],
      image_plane: imagePlane,
    });
  };

  const addLens = () =>
    placeNew<ThinLens>(
      (id, position) => ({
        type: "thin_lens",
        id,
        position,
        focal_length: 0.05,
        aperture_diameter: 0.025,
        material: "N-BK7",
      }),
      "lens",
    );

  const addSurface = () =>
    placeNew<SphericalSurface>(
      (id, position) => ({
        type: "spherical_surface",
        id,
        position,
        radius: 0.1,
        thickness: 0.005,
        material: "N-BK7",
      }),
      "surface",
    );

  const addThickLens = () =>
    placeNew<ThickLens>(
      (id, position) => ({
        type: "thick_lens",
        id,
        position,
        radius1: 0.1,
        radius2: -0.1,
        thickness: 0.01,
        aperture_diameter: 0.025,
        material: "N-BK7",
      }),
      "thick_lens",
    );

  const addAperture = () =>
    placeNew<ApertureStop>(
      (id, position) => ({
        type: "aperture",
        id,
        position,
        diameter: 0.025,
      }),
      "aperture",
    );

  const addMirror = () =>
    placeNew<Mirror>(
      (id, position) => ({
        type: "mirror",
        id,
        position,
        width: 0.05,
      }),
      "mirror",
    );

  // Remove a component
  const removeComponent = (id: string) => {
    if (!system) return;
    setSystem({
      ...system,
      components: system.components.filter((c) => c.id !== id),
    });
    if (selectedComponentId === id) {
      setSelectedComponentId(null);
    }
  };

  // Reorder a component (move up or down in the list)
  const reorderComponent = (id: string, direction: "up" | "down") => {
    if (!system) return;
    const index = system.components.findIndex((c) => c.id === id);
    if (index === -1) return;
    const newIndex = direction === "up" ? index - 1 : index + 1;
    if (newIndex < 0 || newIndex >= system.components.length) return;

    const newComponents = [...system.components];
    [newComponents[index], newComponents[newIndex]] = [
      newComponents[newIndex],
      newComponents[index],
    ];
    setSystem({ ...system, components: newComponents });
  };

  // Save the current system to localStorage
  const saveToLocalStorage = () => {
    if (!system) return;
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(system));
      setSaveMessage("System saved!");
      setTimeout(() => setSaveMessage(null), 2000);
    } catch (err) {
      setSaveMessage("Failed to save system");
      setTimeout(() => setSaveMessage(null), 2000);
    }
  };

  // Load a saved system from localStorage
  const loadFromLocalStorage = () => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (!saved) {
        setSaveMessage("No saved system found");
        setTimeout(() => setSaveMessage(null), 2000);
        return;
      }
      const parsed = JSON.parse(saved) as OpticalSystem;
      setSystem(parsed);
      setSelectedComponentId(parsed.components[0]?.id ?? null);
      setSaveMessage("System loaded!");
      setTimeout(() => setSaveMessage(null), 2000);
    } catch (err) {
      setSaveMessage("Failed to load system");
      setTimeout(() => setSaveMessage(null), 2000);
    }
  };

  // Refresh the list of saved projects
  const refreshProjects = useCallback(async () => {
    try {
      const list = await listSystems();
      setProjects(list);
    } catch (err) {
      setSaveMessage(
        err instanceof Error ? err.message : "Failed to list projects",
      );
      setTimeout(() => setSaveMessage(null), 2000);
    }
  }, []);

  // Save the current system as a named project in the database
  const saveProject = async () => {
    if (!system || !projectName.trim()) {
      setSaveMessage("Enter a project name to save");
      setTimeout(() => setSaveMessage(null), 2000);
      return;
    }
    try {
      await saveSystem(projectName.trim(), system);
      setProjectName("");
      setSaveMessage("Project saved!");
      setTimeout(() => setSaveMessage(null), 2000);
      refreshProjects();
    } catch (err) {
      setSaveMessage(
        err instanceof Error ? err.message : "Failed to save project",
      );
      setTimeout(() => setSaveMessage(null), 2000);
    }
  };

  // Load a saved project from the database
  const loadProject = async (id: number) => {
    try {
      const saved = await loadSystem(id);
      const parsed = JSON.parse(saved.system_json) as OpticalSystem;
      setSystem(parsed);
      setSelectedComponentId(parsed.components[0]?.id ?? null);
      setSaveMessage("Project loaded!");
      setTimeout(() => setSaveMessage(null), 2000);
    } catch (err) {
      setSaveMessage(
        err instanceof Error ? err.message : "Failed to load project",
      );
      setTimeout(() => setSaveMessage(null), 2000);
    }
  };

  // Delete a saved project from the database
  const deleteProject = async (id: number) => {
    try {
      await deleteSystem(id);
      setSaveMessage("Project deleted!");
      setTimeout(() => setSaveMessage(null), 2000);
      refreshProjects();
    } catch (err) {
      setSaveMessage(
        err instanceof Error ? err.message : "Failed to delete project",
      );
      setTimeout(() => setSaveMessage(null), 2000);
    }
  };

  // Get the selected component
  const selectedComponent = system?.components.find(
    (c) => c.id === selectedComponentId,
  );

  if (loading && !system) {
    return (
      <div className="flex items-center justify-center h-screen bg-gray-50">
        <LoadingSpinner size="lg" message="Loading Kestrova..." />
      </div>
    );
  }

  if (!system) {
    return (
      <div className="flex items-center justify-center h-screen">
        <div>No system loaded.</div>
      </div>
    );
  }

  return (
    <div className="h-screen flex flex-col bg-gray-50">
      {/* Header */}
      <header className="bg-gradient-to-r from-optical-700 to-optical-800 text-white p-4 shadow-md">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-2xl font-bold">Kestrova</h1>
            <p className="text-sm opacity-80">
              Local-first optical design and ray-tracing simulator
            </p>
          </div>
          <div className="flex items-center gap-2">
            <label className="text-xs opacity-80">Preset:</label>
            <select
              onChange={(e) => {
                if (e.target.value) loadPresetSystem(e.target.value);
              }}
              className="px-2 py-1.5 bg-white/20 hover:bg-white/30 rounded text-sm font-medium text-white border border-white/30"
              defaultValue=""
            >
              <option value="" className="text-gray-800">
                Select...
              </option>
              {presets.map((p) => (
                <option key={p.id} value={p.id} className="text-gray-800">
                  {p.name}
                </option>
              ))}
            </select>
            <label className="text-xs opacity-80">Units:</label>
            <select
              value={displayUnit}
              onChange={(e) => setDisplayUnit(e.target.value as LengthUnit)}
              className="px-2 py-1.5 bg-white/20 hover:bg-white/30 rounded text-sm font-medium text-white border border-white/30"
            >
              {(Object.keys(LENGTH_UNIT_LABELS) as LengthUnit[]).map((u) => (
                <option key={u} value={u} className="text-gray-800">
                  {LENGTH_UNIT_LABELS[u]}
                </option>
              ))}
            </select>
            <button
              onClick={saveToLocalStorage}
              className="px-3 py-1.5 bg-white/20 hover:bg-white/30 rounded text-sm font-medium transition-colors"
            >
              Save
            </button>
            <button
              onClick={loadFromLocalStorage}
              className="px-3 py-1.5 bg-white/20 hover:bg-white/30 rounded text-sm font-medium transition-colors"
            >
              Load
            </button>
            <button
              onClick={handleUndo}
              disabled={!systemHistory.canUndo && !lensHistory.canUndo}
              className={`px-2 py-1.5 rounded text-sm font-medium transition-colors ${
                systemHistory.canUndo || lensHistory.canUndo
                  ? "bg-white/20 hover:bg-white/30"
                  : "bg-white/10 opacity-50 cursor-not-allowed"
              }`}
              title="Undo (Ctrl+Z)"
            >
              Undo
            </button>
            <button
              onClick={handleRedo}
              disabled={!systemHistory.canRedo && !lensHistory.canRedo}
              className={`px-2 py-1.5 rounded text-sm font-medium transition-colors ${
                systemHistory.canRedo || lensHistory.canRedo
                  ? "bg-white/20 hover:bg-white/30"
                  : "bg-white/10 opacity-50 cursor-not-allowed"
              }`}
              title="Redo (Ctrl+Shift+Z)"
            >
              Redo
            </button>
            <button
              onClick={toggleTheme}
              className="px-3 py-1.5 bg-white/20 hover:bg-white/30 rounded text-sm font-medium transition-colors"
              title={
                theme === "light"
                  ? "Switch to dark mode"
                  : "Switch to light mode"
              }
            >
              {theme === "light" ? "Dark" : "Light"}
            </button>
            {saveMessage && (
              <span className="text-xs bg-white/20 px-2 py-1 rounded">
                {saveMessage}
              </span>
            )}
          </div>
        </div>
      </header>

      {/* Error Display */}
      {error && (
        <div className="px-4 py-2 bg-red-50 border-b border-red-200">
          <ErrorMessage
            title="Error"
            message={error}
            onDismiss={() => setError(null)}
            onRetry={() => {
              setError(null);
              updateSimulation();
            }}
          />
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 flex overflow-hidden">
        {/* Left Panel: Component Editor + Projects */}
        <div className="w-80 bg-white border-r border-gray-200 overflow-y-auto">
          {SHOW_COMPONENT_EDITOR && (
            <ComponentEditor
              system={system}
              selectedComponent={selectedComponent ?? null}
              selectedComponentId={selectedComponentId}
              displayUnit={displayUnit}
              onSelectComponent={setSelectedComponentId}
              onUpdateComponent={updateComponent}
              onUpdateObject={updateObject}
              onUpdateImagePlane={updateImagePlane}
              onUpdateAnalysisSettings={updateAnalysisSettings}
              onAddLens={addLens}
              onAddSurface={addSurface}
              onAddThickLens={addThickLens}
              onAddAperture={addAperture}
              onAddMirror={addMirror}
              onRemoveComponent={removeComponent}
              onReorderComponent={reorderComponent}
            />
          )}

          {/* AI Chat Panel */}
          <AIChatPanel lens={lens} onLensUpdate={handleAssistantLens} />

          {/* Projects Panel */}
          <div className="p-4 border-t border-gray-200">
            <div className="flex justify-between items-center mb-2">
              <h3 className="text-sm font-medium text-gray-700">Projects</h3>
              <button
                onClick={refreshProjects}
                className="text-xs text-optical-600 hover:text-optical-700"
              >
                Refresh
              </button>
            </div>
            <div className="flex gap-1 mb-3">
              <input
                type="text"
                value={projectName}
                onChange={(e) => setProjectName(e.target.value)}
                placeholder="Project name"
                className="flex-1 px-2 py-1 border border-gray-300 rounded text-sm"
              />
              <button
                onClick={saveProject}
                className="px-2 py-1 bg-optical-600 text-white text-xs rounded hover:bg-optical-700"
              >
                Save
              </button>
            </div>
            {projects.length === 0 ? (
              <p className="text-xs text-gray-500">No saved projects.</p>
            ) : (
              <div className="space-y-1">
                {projects.map((p) => (
                  <div
                    key={p.id}
                    className="flex justify-between items-center p-2 border border-gray-200 rounded text-sm"
                  >
                    <button
                      onClick={() => loadProject(p.id)}
                      className="text-left font-medium hover:text-optical-600"
                    >
                      {p.name}
                    </button>
                    <button
                      onClick={() => deleteProject(p.id)}
                      className="text-red-500 hover:text-red-700 text-xs"
                    >
                      ✕
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Center: Lens data editor, optical bench + analysis tabs */}
        <div className="flex-1 overflow-auto">
          <div className="mx-4 mt-4 bg-white border border-gray-200 rounded-lg">
            <button
              onClick={() => setShowLensEditor((v) => !v)}
              aria-expanded={showLensEditor}
              className="w-full flex justify-between items-center px-4 py-2 text-sm font-medium text-gray-700 hover:bg-gray-50"
            >
              <span>Lens Data Editor</span>
              <span className="text-gray-400">
                {showLensEditor ? "▾" : "▸"}
              </span>
            </button>
            {showLensEditor && (
              <div className="border-t border-gray-200">
                <LensDataEditor
                  lens={lens}
                  system={system}
                  displayUnit={displayUnit}
                  dirty={lensDirty}
                  onChange={handleLensChange}
                  onResolved={handleLensResolved}
                  onImported={handleLensImported}
                  onUndo={undoLens}
                  onRedo={redoLens}
                  canUndo={lensHistory.canUndo}
                  canRedo={lensHistory.canRedo}
                />
              </div>
            )}
          </div>
          {SHOW_COMPONENT_EDITOR && (
            <OpticalBench
              system={system}
              rayResult={rayResult}
              analysis={analysis}
              displayUnit={displayUnit}
            />
          )}
          <div
            className={`mx-4 mb-4 bg-white border border-gray-200 rounded-lg ${
              SHOW_COMPONENT_EDITOR ? "" : "mt-4"
            }`}
          >
            <div
              className="flex flex-wrap border-b border-gray-200"
              role="tablist"
            >
              {VISIBLE_TABS.map((tab) => (
                <button
                  key={tab.id}
                  role="tab"
                  aria-selected={analysisTab === tab.id}
                  onClick={() => setAnalysisTab(tab.id)}
                  className={`px-3 py-2 text-sm font-medium border-b-2 -mb-px transition-colors ${
                    analysisTab === tab.id
                      ? "border-optical-600 text-optical-700"
                      : "border-transparent text-gray-500 hover:text-gray-700"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
            <div role="tabpanel">
              {analysisTab === "layout" && (
                <LensLayoutPanel lens={lens} displayUnit={displayUnit} />
              )}
              {analysisTab === "ray-fan" && (
                <RayFanPlot system={system} displayUnit={displayUnit} />
              )}
              {analysisTab === "opd" && (
                <OPDPlot system={system} displayUnit={displayUnit} />
              )}
              {analysisTab === "field" && (
                <FieldCurvaturePlot system={system} displayUnit={displayUnit} />
              )}
              {analysisTab === "mtf" && (
                <MtfPlot system={system} displayUnit={displayUnit} />
              )}
              {analysisTab === "psf" && (
                <PsfPlot system={system} displayUnit={displayUnit} />
              )}
              {analysisTab === "field-plots" && (
                <FieldPlotsPanel system={system} displayUnit={displayUnit} />
              )}
              {analysisTab === "polarization" && (
                <PolarizationPanel system={system} />
              )}
              {analysisTab === "environment" && (
                <EnvironmentPanel lens={lens} displayUnit={displayUnit} />
              )}
              {analysisTab === "beam" && <BeamPanel system={system} />}
              {analysisTab === "image-sim" && (
                <ImageSimulationPanel system={system} />
              )}
              {analysisTab === "chromatic" && (
                <ChromaticAberrationPlot
                  system={system}
                  displayUnit={displayUnit}
                />
              )}
              {analysisTab === "ghosts" && (
                <>
                  <GhostTracePanel system={system} />
                  <GhostAnalysisPanel
                    system={system}
                    displayUnit={displayUnit}
                  />
                </>
              )}
              {SHOW_COMPONENT_EDITOR && analysisTab === "optimize" && (
                <AdvancedOptimizationPanel
                  system={system}
                  displayUnit={displayUnit}
                  onApplyOptimized={setSystem}
                />
              )}
              {analysisTab === "report" && (
                <>
                  <DesignReportPanel lens={lens} />
                  <ReportGenerator system={system} displayUnit={displayUnit} />
                </>
              )}
              {analysisTab === "drawings" && <DrawingsPanel lens={lens} />}
              {analysisTab === "script" && (
                <ScriptConsole lens={lens} onApplyLens={handleLensChange} />
              )}
            </div>
          </div>
        </div>

        {/* Right Panel: Analysis & Spot Diagram */}
        <div className="w-80 bg-white border-l border-gray-200 overflow-y-auto">
          <AnalysisPanel
            analysis={analysis}
            system={system}
            displayUnit={displayUnit}
          />
          <SpotDiagram analysis={analysis} displayUnit={displayUnit} />
          <DiffractionPanel system={system} displayUnit={displayUnit} />
          <SeidelPanel system={system} displayUnit={displayUnit} />
          {SHOW_COMPONENT_EDITOR && (
            <>
              <TolerancePanel system={system} displayUnit={displayUnit} />
              <ComparisonPanel system={system} displayUnit={displayUnit} />
              <OptimizationPanel
                system={system}
                displayUnit={displayUnit}
                onApplyOptimized={setSystem}
              />
            </>
          )}
        </div>
      </div>

      {/* Footer */}
      <footer className="bg-gray-100 text-gray-600 text-xs p-2 text-center">
        Kestrova v{__APP_VERSION__} — Optical Design & Analysis Suite
      </footer>
    </div>
  );
}

export default App;
