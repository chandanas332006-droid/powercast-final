import React, { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  FileSearch,
  FolderOpen,
  Play,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  ThermometerSnowflake,
} from "lucide-react";
import { ForecastChart } from "./components/ForecastChart";
import type { CoolingSimResult, PowerCastOverview } from "./types";

type ActiveTab = "overview" | "inspection" | "models" | "cooling" | "briefing";

const NAV_ITEMS: Array<{ id: ActiveTab; label: string }> = [
  { id: "models", label: "Models" },
  { id: "cooling", label: "Cooling Proxy" },
  { id: "briefing", label: "Briefing" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("models");
  const [overview, setOverview] = useState<PowerCastOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{ kind: "info" | "error" | "success"; text: string } | null>(null);

  // Schema configuration form state (populated strictly from config)
  const [timestampCol, setTimestampCol] = useState("");
  const [targetCol, setTargetCol] = useState("");
  const [featureColsText, setFeatureColsText] = useState("");
  const [groupCol, setGroupCol] = useState("");
  const [samplingSecs, setSamplingSecs] = useState("");
  const [targetUnit, setTargetUnit] = useState("");
  const [schemaVerified, setSchemaVerified] = useState(false);

  // Cooling & power-cap proxy controls
  const [capInput, setCapInput] = useState("");
  const [coolingInput, setCoolingInput] = useState("");
  const [unitsVerifiedInput, setUnitsVerifiedInput] = useState(false);
  const [simResult, setSimResult] = useState<CoolingSimResult | null>(null);

  // GenAI briefing state
  const [genaiPrompt, setGenaiPrompt] = useState(
    "Compare each model's MAE, RMSE, MAPE, and R² on the held-out chronological test set. Explain what the results support, identify the strongest measured model, and state any limitations or missing evidence. Do not call regression error a classification accuracy."
  );
  const [genaiResponse, setGenaiResponse] = useState<string | null>(null);

  const loadOverview = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch("/api/overview");
      const data: PowerCastOverview = await res.json();
      setOverview(data);

      setTimestampCol(data.config.dataset.timestamp_column || "");
      setTargetCol(data.config.dataset.target_column || "");
      setFeatureColsText((data.config.dataset.feature_columns || []).join(", "));
      setGroupCol(data.config.dataset.group_column || "");
      setSamplingSecs(
        data.config.dataset.expected_sampling_seconds != null
          ? String(data.config.dataset.expected_sampling_seconds)
          : ""
      );
      setTargetUnit(data.config.dataset.target_unit || "");
      setSchemaVerified(Boolean(data.config.dataset.schema_verified));

      setCapInput(
        data.config.thresholds.power_cap_limit != null
          ? String(data.config.thresholds.power_cap_limit)
          : ""
      );
      setCoolingInput(
        data.config.thresholds.cooling_activation_threshold != null
          ? String(data.config.thresholds.cooling_activation_threshold)
          : ""
      );
      setUnitsVerifiedInput(Boolean(data.config.thresholds.documented_units_verified));
    } catch {
      setFeedback({
        kind: "error",
        text: "Failed to load PowerCast workspace status from the backend server.",
      });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadOverview();
  }, [loadOverview]);

  async function handleInspect() {
    setBusyAction("inspect");
    setFeedback(null);
    try {
      const res = await fetch("/api/dataset/inspect", { method: "POST" });
      const data = await res.json();
      await loadOverview();
      setFeedback({
        kind: data.status === "inspected" ? "success" : "info",
        text: data.message || "Inspection finished.",
      });
    } catch {
      setFeedback({ kind: "error", text: "Inspection request failed." });
    } finally {
      setBusyAction(null);
    }
  }

  async function handleSaveSchema(e: React.FormEvent) {
    e.preventDefault();
    setBusyAction("save-schema");
    setFeedback(null);
    try {
      const features = featureColsText
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await fetch("/api/config", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset: {
            timestamp_column: timestampCol.trim() || null,
            target_column: targetCol.trim() || null,
            feature_columns: features,
            group_column: groupCol.trim() || null,
            expected_sampling_seconds: samplingSecs.trim() ? Number(samplingSecs) : null,
            target_unit: targetUnit.trim() || null,
            schema_verified: schemaVerified,
          },
        }),
      });
      if (!res.ok) throw new Error("Failed to save schema configuration.");
      await loadOverview();
      setFeedback({ kind: "success", text: "Dataset schema configuration saved to config/powercast.config.json." });
    } catch {
      setFeedback({ kind: "error", text: "Could not save configuration." });
    } finally {
      setBusyAction(null);
    }
  }

  async function handlePrepareSplits() {
    setBusyAction("prepare");
    setFeedback(null);
    try {
      const res = await fetch("/api/dataset/prepare", { method: "POST" });
      const data = await res.json();
      if (!res.ok) {
        setFeedback({ kind: "error", text: data.detail || "Data pipeline preconditions not met." });
        return;
      }
      await loadOverview();
      setFeedback({
        kind: "success",
        text: `Prepared chronological splits (${data.splits.train.rows} train / ${data.splits.val.rows} val / ${data.splits.test.rows} test rows).`,
      });
    } catch {
      setFeedback({ kind: "error", text: "Prepare splits request failed." });
    } finally {
      setBusyAction(null);
    }
  }

  async function handleSimulateCooling(saveToConfig: boolean) {
    setBusyAction("simulate");
    setFeedback(null);
    try {
      const parsedCap = capInput.trim() ? Number(capInput) : null;
      const parsedCool = coolingInput.trim() ? Number(coolingInput) : null;
      if (saveToConfig) {
        await fetch("/api/config", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            thresholds: {
              documented_units_verified: unitsVerifiedInput,
              power_cap_limit: parsedCap,
              cooling_activation_threshold: parsedCool,
              power_only_proxy_mode: true,
            },
          }),
        });
      }
      const res = await fetch("/api/cooling/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          power_cap_override: parsedCap,
          cooling_threshold_override: parsedCool,
        }),
      });
      const sim: CoolingSimResult = await res.json();
      setSimResult(sim);
      if (saveToConfig) await loadOverview();
    } catch {
      setFeedback({ kind: "error", text: "Cooling & power-cap proxy simulation failed." });
    } finally {
      setBusyAction(null);
    }
  }

  async function handleAskBriefing(e: React.FormEvent) {
    e.preventDefault();
    setBusyAction("briefing");
    setGenaiResponse(null);
    setFeedback(null);
    try {
      const res = await fetch("/api/genai/briefing", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: genaiPrompt }),
      });
      const data = await res.json();
      if (!res.ok) {
        setFeedback({ kind: "error", text: data.error || "GenAI briefing unavailable." });
        return;
      }
      setGenaiResponse(data.text);
    } catch {
      setFeedback({ kind: "error", text: "Failed to reach GenAI briefing endpoint." });
    } finally {
      setBusyAction(null);
    }
  }

  const inspection = overview?.dataset.inspectionReport ?? null;
  const manifest = overview?.dataset.splitManifest ?? null;
  const evalReport = overview?.evaluation.report ?? null;
  const predPreview = overview?.evaluation.predictionPreview ?? [];
  const predSeriesKeys = predPreview.length
    ? Object.keys(predPreview[0]).filter((k) => k !== "timestamp")
    : [];
  const predictionModelKeys = predSeriesKeys.filter((key) => key !== "actual");
  const predictionCheckRows = predPreview.slice(-5).reverse();

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Three-Zone Top Bar Contract */}
      <header className="bg-white border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <button
            type="button"
            onClick={() => setActiveTab("models")}
            className="text-xl font-bold tracking-tight text-slate-900 font-display whitespace-nowrap shrink-0 cursor-pointer"
          >
            PowerCast
          </button>

          <nav className="flex items-center gap-6 overflow-x-auto">
            {NAV_ITEMS.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`py-2 text-sm font-medium whitespace-nowrap shrink-0 border-b-2 transition-colors cursor-pointer ${
                    isActive
                      ? "border-sky-600 text-slate-900"
                      : "border-transparent text-slate-500 hover:text-slate-900"
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

        </div>
      </header>

      <main className="max-w-7xl w-full mx-auto px-6 py-8 flex-1 space-y-8">
        {/* Page Headline + Unboxed Metadata */}
        <section className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-slate-200 pb-6">
          <div className="space-y-1.5">
            <h1 className="text-2xl md:text-3xl font-semibold tracking-tight text-slate-900">
              Power Forecasting &amp; Reproducibility Workbench
            </h1>
            <div className="flex flex-wrap items-center gap-2 text-xs font-mono text-slate-500 tabular-nums">
              <span>Raw dir: {overview?.paths.rawDataDir ?? "data/raw"}</span>
              <span aria-hidden="true">·</span>
              <span>
                Files: {overview?.dataset.discoveredFileCount ?? 0} /{" "}
                {overview?.dataset.expectedFileCount ?? 16}
              </span>
              <span aria-hidden="true">·</span>
              <span>
                Schema: {overview?.config.dataset.schema_verified ? "Verified" : "Unverified"}
              </span>
              <span aria-hidden="true">·</span>
              <span>
                Python FastAPI:{" "}
                {overview?.pythonBackendReachable ? "Connected (8000)" : "CLI / Node bridge"}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={loadOverview}
              disabled={loading}
              className="inline-flex items-center gap-2 px-3 py-2 rounded-md border border-slate-300 bg-white text-xs font-medium text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
              <span>Refresh Workspace</span>
            </button>
          </div>
        </section>

        {feedback && (
          <div
            className={`border rounded-md px-4 py-3 text-sm flex items-start gap-3 ${
              feedback.kind === "error"
                ? "bg-red-50 border-red-200 text-red-800"
                : feedback.kind === "success"
                  ? "bg-emerald-50 border-emerald-200 text-emerald-800"
                  : "bg-sky-50 border-sky-200 text-sky-900"
            }`}
          >
            {feedback.kind === "error" ? (
              <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0" />
            ) : (
              <CheckCircle2 className="w-4 h-4 mt-0.5 shrink-0" />
            )}
            <span>{feedback.text}</span>
          </div>
        )}

        {/* TAB 1: OVERVIEW */}
        {activeTab === "overview" && (
          <div className="space-y-8">
            {/* 4-column Status Strip */}
            <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-white border border-slate-200 rounded-md p-5 space-y-2">
                <div className="text-xs font-mono uppercase tracking-wider text-slate-500">
                  01. Raw Dataset Discovery
                </div>
                <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
                  {overview?.dataset.discoveredFileCount ?? 0} /{" "}
                  {overview?.dataset.expectedFileCount ?? 16}
                </div>
                <div className="text-xs text-slate-600">
                  {overview?.dataset.discoveredFileCount
                    ? "CSV files discovered in raw folder."
                    : "Awaiting your 16 CSV files in data/raw/."}
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-md p-5 space-y-2">
                <div className="text-xs font-mono uppercase tracking-wider text-slate-500">
                  02. Schema &amp; Units
                </div>
                <div className="text-2xl font-semibold font-mono text-slate-900">
                  {overview?.config.dataset.schema_verified ? "Verified" : "Unverified"}
                </div>
                <div className="text-xs text-slate-600">
                  Target:{" "}
                  <span className="font-mono">
                    {overview?.config.dataset.target_column || "unset"}
                  </span>{" "}
                  · Unit:{" "}
                  <span className="font-mono">
                    {overview?.config.dataset.target_unit || "unset"}
                  </span>
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-md p-5 space-y-2">
                <div className="text-xs font-mono uppercase tracking-wider text-slate-500">
                  03. Chronological Splits
                </div>
                <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
                  {manifest ? `${manifest.audit.total_clean_rows} rows` : "Not prepared"}
                </div>
                <div className="text-xs text-slate-600">
                  {manifest
                    ? `Train ${manifest.splits.train.rows} · Val ${manifest.splits.val.rows} · Test ${manifest.splits.test.rows}`
                    : "Run prepare_data after inspecting CSVs."}
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-md p-5 space-y-2">
                <div className="text-xs font-mono uppercase tracking-wider text-slate-500">
                  04. Model Evaluation
                </div>
                <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
                  {evalReport ? `${evalReport.models.length} models` : "Not run"}
                </div>
                <div className="text-xs text-slate-600">
                  {evalReport
                    ? `Seed ${evalReport.random_seed} · ${evalReport.evaluated_sequences} test windows`
                    : "Metrics appear only after real training & evaluation."}
                </div>
              </div>
            </section>

            {/* Honest Separation Panel */}
            <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="bg-white border border-slate-200 rounded-md p-6 space-y-4">
                <h2 className="text-base font-semibold text-slate-900">
                  Runnable Now vs. Dataset-Dependent Stages
                </h2>
                <div className="divide-y divide-slate-100 text-sm">
                  <div className="py-3 flex items-start justify-between gap-4">
                    <div>
                      <div className="font-medium text-slate-900">Implemented and runnable now</div>
                      <div className="text-slate-600 text-xs mt-0.5">
                        VS Code setup, CSV discovery &amp; inspection CLI, chronological pipeline,
                        Persistence/GRU/Transformer/Hybrid model code, test suite, and dashboard.
                      </div>
                    </div>
                    <span className="text-xs font-mono text-emerald-700 shrink-0">● Ready</span>
                  </div>
                  <div className="py-3 flex items-start justify-between gap-4">
                    <div>
                      <div className="font-medium text-slate-900">Requires your 16 CSV files</div>
                      <div className="text-slate-600 text-xs mt-0.5">
                        Schema detection, timestamp monotonicity checks, missingness stats, and
                        chronological train/val/test splitting in data/processed/.
                      </div>
                    </div>
                    <span className="text-xs font-mono text-amber-700 shrink-0">
                      {overview?.dataset.discoveredFileCount ? "● Files found" : "▲ Missing CSVs"}
                    </span>
                  </div>
                  <div className="py-3 flex items-start justify-between gap-4">
                    <div>
                      <div className="font-medium text-slate-900">
                        Requires documented units or thresholds
                      </div>
                      <div className="text-slate-600 text-xs mt-0.5">
                        Target power unit, sampling cadence, power-cap limit, and cooling activation
                        threshold remain null until documented values are supplied.
                      </div>
                    </div>
                    <span className="text-xs font-mono text-amber-700 shrink-0">
                      {overview?.config.thresholds.documented_units_verified
                        ? "● Verified"
                        : "▲ Unset"}
                    </span>
                  </div>
                  <div className="py-3 flex items-start justify-between gap-4">
                    <div>
                      <div className="font-medium text-slate-900">
                        Requires training &amp; evaluation runs
                      </div>
                      <div className="text-slate-600 text-xs mt-0.5">
                        Saved model checkpoints in models/ and MAE/RMSE/MAPE/R² metrics in reports/.
                      </div>
                    </div>
                    <span className="text-xs font-mono text-slate-600 shrink-0">
                      {evalReport ? "● Evaluated" : "○ Pending"}
                    </span>
                  </div>
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-md p-6 space-y-4">
                <h2 className="text-base font-semibold text-slate-900">
                  VS Code &amp; Windows PowerShell Quickstart
                </h2>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Place your 16 CSV files in <code className="text-slate-900">data/raw/</code>, then
                  run these commands in the VS Code terminal to inspect, split, train, and evaluate
                  reproducibly:
                </p>
                <pre className="bg-slate-900 text-slate-100 rounded-md p-4 text-xs font-mono overflow-x-auto leading-relaxed">
{`# 1. Activate venv & install Python deps
python -m venv .venv
.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt

# 2. Inspect your 16 CSV files
python -m backend.scripts.inspect_data

# 3. After verifying target/features in config/powercast.config.json:
python -m backend.scripts.prepare_data
python -m backend.scripts.train --model all
python -m backend.scripts.evaluate

# 4. Run FastAPI (port 8000) & Dashboard (port 3000)
uvicorn backend.app.main:app --reload
npm run dev`}
                </pre>
              </div>
            </section>
          </div>
        )}

        {/* TAB 2: INSPECTION & SCHEMA */}
        {activeTab === "inspection" && (
          <div className="space-y-8">
            <section className="bg-white border border-slate-200 rounded-md p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h2 className="text-lg font-semibold text-slate-900">
                    Raw CSV Discovery &amp; Quality Audit
                  </h2>
                  <p className="text-xs text-slate-600 mt-0.5">
                    Inspects <code className="font-mono">{overview?.paths.rawDataDir}</code> read-only
                    and writes <code className="font-mono">reports/data_quality_report.json</code>.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={handleInspect}
                  disabled={busyAction !== null}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-slate-900 text-white text-xs font-medium hover:bg-slate-800 disabled:opacity-60 transition-colors cursor-pointer"
                >
                  <FileSearch className="w-3.5 h-3.5" />
                  <span>Run Inspection</span>
                </button>
              </div>

              {!inspection || inspection.discovered_file_count === 0 ? (
                <div className="border border-dashed border-slate-300 rounded-md p-8 text-center space-y-3 bg-slate-50">
                  <FolderOpen className="w-8 h-8 text-slate-400 mx-auto" />
                  <div className="text-sm font-medium text-slate-900">
                    No CSV files found in {overview?.paths.rawDataDir ?? "data/raw"}
                  </div>
                  <p className="text-xs text-slate-600 max-w-xl mx-auto leading-relaxed">
                    PowerCast does not fabricate sample data or guess your schema. Add your 16
                    original CSV files to <code className="font-mono">data/raw/</code> and click{" "}
                    <strong>Run Inspection</strong> or run{" "}
                    <code className="font-mono">python -m backend.scripts.inspect_data</code>.
                  </p>
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center gap-4 text-xs font-mono text-slate-600">
                    <span>Files: {inspection.discovered_file_count}</span>
                    <span>·</span>
                    <span>Total rows: {inspection.total_rows ?? 0}</span>
                    <span>·</span>
                    <span>
                      Identical headers:{" "}
                      {inspection.schema_consistency.identical_headers ? "Yes" : "No"}
                    </span>
                  </div>

                  <div className="overflow-x-auto border border-slate-200 rounded-md">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 font-mono">
                        <tr>
                          <th className="py-2.5 px-3">File</th>
                          <th className="py-2.5 px-3 text-right">Rows</th>
                          <th className="py-2.5 px-3 text-right">Cols</th>
                          <th className="py-2.5 px-3">Candidate Timestamp</th>
                          <th className="py-2.5 px-3 text-right">Median Step (s)</th>
                          <th className="py-2.5 px-3 text-right">Gaps</th>
                          <th className="py-2.5 px-3 text-right">Duplicates</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                        {inspection.files.map((f) => (
                          <tr key={f.filename} className="hover:bg-slate-50">
                            <td className="py-2 px-3 font-sans font-medium text-slate-900">
                              {f.filename}
                            </td>
                            <td className="py-2 px-3 text-right">{f.row_count}</td>
                            <td className="py-2 px-3 text-right">{f.column_count}</td>
                            <td className="py-2 px-3">
                              {f.candidate_timestamp_columns.join(", ") || "none detected"}
                            </td>
                            <td className="py-2 px-3 text-right">
                              {f.timestamp_audit?.median_sampling_seconds ?? "n/a"}
                            </td>
                            <td className="py-2 px-3 text-right">
                              {f.timestamp_audit?.irregular_gap_count ?? "n/a"}
                            </td>
                            <td className="py-2 px-3 text-right">
                              {f.timestamp_audit?.duplicate_timestamp_count ?? "n/a"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </section>

            {/* Verified Schema Configuration Form */}
            <section className="bg-white border border-slate-200 rounded-md p-6 space-y-5">
              <div className="flex items-center justify-between gap-4">
                <div>
                  <h2 className="text-lg font-semibold text-slate-900 flex items-center gap-2">
                    <SlidersHorizontal className="w-4 h-4 text-slate-500" />
                    <span>Dataset Schema &amp; Chronological Split Configuration</span>
                  </h2>
                  <p className="text-xs text-slate-600 mt-0.5">
                    Training and preprocessing stay blocked until you verify these fields from your
                    actual CSV inspection report.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={handlePrepareSplits}
                  disabled={busyAction !== null}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-sky-600 text-white text-xs font-medium hover:bg-sky-700 disabled:opacity-60 transition-colors cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>Prepare Chronological Splits</span>
                </button>
              </div>

              <form onSubmit={handleSaveSchema} className="grid grid-cols-1 md:grid-cols-3 gap-4 text-sm">
                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-700">Timestamp Column</span>
                  <input
                    type="text"
                    value={timestampCol}
                    onChange={(e) => setTimestampCol(e.target.value)}
                    placeholder="Set after inspecting CSVs"
                    className="w-full rounded-md border border-slate-300 px-3 py-2 text-xs font-mono focus:outline-none focus:ring-2 focus:ring-sky-500"
                  />
                </label>

                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-700">Target Column</span>
                  <input
                    type="text"
                    value={targetCol}
                    onChange={(e) => setTargetCol(e.target.value)}
                    placeholder="Set after inspecting CSVs"
                    className="w-full rounded-md border border-slate-300 px-3 py-2 text-xs font-mono focus:outline-none focus:ring-2 focus:ring-sky-500"
                  />
                </label>

                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-700">
                    Documented Target Unit
                  </span>
                  <input
                    type="text"
                    value={targetUnit}
                    onChange={(e) => setTargetUnit(e.target.value)}
                    placeholder="Unset (e.g. kW, MW, W)"
                    className="w-full rounded-md border border-slate-300 px-3 py-2 text-xs font-mono focus:outline-none focus:ring-2 focus:ring-sky-500"
                  />
                </label>

                <label className="space-y-1 md:col-span-2">
                  <span className="text-xs font-medium text-slate-700">
                    Feature Columns (comma-separated)
                  </span>
                  <input
                    type="text"
                    value={featureColsText}
                    onChange={(e) => setFeatureColsText(e.target.value)}
                    placeholder="Verify numeric feature columns from inspection"
                    className="w-full rounded-md border border-slate-300 px-3 py-2 text-xs font-mono focus:outline-none focus:ring-2 focus:ring-sky-500"
                  />
                </label>

                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-700">
                    Group Column (optional)
                  </span>
                  <input
                    type="text"
                    value={groupCol}
                    onChange={(e) => setGroupCol(e.target.value)}
                    placeholder="Optional series/node ID"
                    className="w-full rounded-md border border-slate-300 px-3 py-2 text-xs font-mono focus:outline-none focus:ring-2 focus:ring-sky-500"
                  />
                </label>

                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-700">
                    Sampling Interval (seconds)
                  </span>
                  <input
                    type="number"
                    step="any"
                    value={samplingSecs}
                    onChange={(e) => setSamplingSecs(e.target.value)}
                    placeholder="Unset"
                    className="w-full rounded-md border border-slate-300 px-3 py-2 text-xs font-mono focus:outline-none focus:ring-2 focus:ring-sky-500"
                  />
                </label>

                <div className="flex items-center gap-2 pt-5">
                  <input
                    id="schema-verified-toggle"
                    type="checkbox"
                    checked={schemaVerified}
                    onChange={(e) => setSchemaVerified(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-300 text-sky-600"
                  />
                  <label htmlFor="schema-verified-toggle" className="text-xs font-medium text-slate-800">
                    I have verified this schema against the inspected CSVs
                  </label>
                </div>

                <div className="flex items-end justify-end">
                  <button
                    type="submit"
                    disabled={busyAction !== null}
                    className="px-4 py-2 rounded-md bg-slate-900 text-white text-xs font-medium hover:bg-slate-800 disabled:opacity-60 transition-colors cursor-pointer"
                  >
                    Save Config
                  </button>
                </div>
              </form>
            </section>
          </div>
        )}

        {/* TAB 3: MODELS & EVALUATION */}
        {activeTab === "models" && (
          <div className="space-y-8">
            <section className="bg-white border border-slate-200 rounded-md p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h2 className="text-lg font-semibold text-slate-900 flex items-center gap-2">
                    <Cpu className="w-4 h-4 text-slate-500" />
                    <span>Model Candidates &amp; Recorded Results</span>
                  </h2>
                  <p className="text-xs text-slate-600 mt-0.5">
                    Compare saved model artifacts and recorded evaluation results. Configured seed:{" "}
                    <span className="font-mono">{overview?.config.training.random_seed ?? 42}</span>.
                  </p>
                </div>
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={handlePrepareSplits}
                    disabled={busyAction !== null}
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-md border border-slate-300 bg-white text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60 transition-colors cursor-pointer"
                  >
                    <Play className="w-3.5 h-3.5" />
                    <span>{busyAction === "prepare" ? "Preparing..." : "Prepare Splits"}</span>
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                {[
                  {
                    id: "persistence",
                    title: "Persistence Baseline",
                    desc: "Last observed target carried forward across forecast horizon.",
                  },
                  {
                    id: "gru",
                    title: "GRU Forecaster",
                    desc: "Multi-layer PyTorch GRU with LayerNorm and GELU projection head.",
                  },
                  {
                    id: "transformer",
                    title: "Transformer Encoder",
                    desc: "Sinusoidal positional encoding + causal self-attention encoder.",
                  },
                  {
                    id: "hybrid_gru_transformer",
                    title: "Hybrid GRU–Transformer",
                    desc: "Recurrent GRU state trajectory fed into causal Transformer + gated fusion.",
                  },
                ].map((m) => {
                  const trainedInfo = overview?.models.trainingSummary?.trained_models?.[m.id];
                  return (
                    <div
                      key={m.id}
                      className="border border-slate-200 bg-white rounded-md p-4 space-y-2"
                    >
                      <span className="text-sm font-semibold text-slate-900">{m.title}</span>
                      <p className="text-xs text-slate-600 leading-relaxed">{m.desc}</p>
                      <div className="text-[11px] font-mono text-slate-500 pt-1">
                        {trainedInfo
                          ? `Trained · ${trainedInfo.parameter_count ?? 0} params`
                          : "Artifact not yet trained"}
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>

            {/* Evaluation Results & Chart */}
            <section className="bg-white border border-slate-200 rounded-md p-6 space-y-5">
              <h2 className="text-lg font-semibold text-slate-900">
                Chronological Test Evaluation
              </h2>

              {!evalReport ? (
                <div className="border border-dashed border-slate-300 rounded-md p-8 text-center space-y-2 bg-slate-50">
                  <div className="text-sm font-medium text-slate-900">
                    No evaluation metrics available yet
                  </div>
                  <p className="text-xs text-slate-600 max-w-xl mx-auto">
                    Metrics and prediction trajectories are recorded strictly after{" "}
                    <code className="font-mono">python -m backend.scripts.train --model all</code>{" "}
                    and <code className="font-mono">python -m backend.scripts.evaluate</code>{" "}
                    complete on your prepared chronological test split.
                  </p>
                </div>
              ) : (
                <div className="space-y-6">
                  <div className="border border-emerald-200 bg-emerald-50 rounded-md p-4 flex flex-wrap items-start justify-between gap-3 text-xs">
                    <div className="flex items-start gap-2 text-emerald-900">
                      <CheckCircle2 className="w-4 h-4 mt-0.5 shrink-0" />
                      <div>
                        <div className="font-semibold">Evaluation completed on held-out chronological test data</div>
                        <div className="mt-1 text-emerald-800">
                          {evalReport.evaluated_sequences.toLocaleString()} forecast windows · Target{" "}
                          <span className="font-mono">{evalReport.target_column}</span>
                          {evalReport.target_unit ? ` (${evalReport.target_unit})` : ""} · Seed{" "}
                          {evalReport.random_seed}
                          {evalReport.test_split && (
                            <>
                              {" "}· Test period{" "}
                              <span className="font-mono">
                                {evalReport.test_split.start} – {evalReport.test_split.end}
                              </span>
                            </>
                          )}
                        </div>
                      </div>
                    </div>
                    <div className="text-emerald-800">
                      {evalReport.generated_at_utc
                        ? `Evaluated ${new Date(evalReport.generated_at_utc).toLocaleString()}`
                        : "Evaluation timestamp unavailable"}
                    </div>
                  </div>

                  <div className="border border-slate-200 rounded-md p-4 space-y-4">
                    <div>
                      <h3 className="text-sm font-semibold text-slate-900">Model-wise accuracy evaluation</h3>
                      <p className="text-xs text-slate-600 mt-1">
                        Regression has no single classification-style accuracy. This view uses a clearly labeled
                        MAPE-derived score: 100% − MAPE (closer to 100% is better).
                      </p>
                    </div>
                    <div className="space-y-3">
                      {evalReport.models.map((row) => {
                        const score = row.mape_pct == null ? null : 100 - row.mape_pct;
                        const barWidth = score == null ? 0 : Math.max(0, Math.min(100, score));
                        return (
                          <div key={row.model_name} className="grid grid-cols-[minmax(7rem,12rem)_1fr_5rem] items-center gap-3">
                            <span className="text-xs font-medium text-slate-700 capitalize">
                              {row.model_name.replaceAll("_", " ")}
                            </span>
                            <div
                              className="h-3 rounded-full bg-slate-100 overflow-hidden"
                              role="progressbar"
                              aria-label={`${row.model_name} MAPE-derived score`}
                              aria-valuemin={0}
                              aria-valuemax={100}
                              aria-valuenow={barWidth}
                            >
                              <div
                                className="h-full rounded-full bg-sky-600"
                                style={{ width: `${barWidth}%` }}
                              />
                            </div>
                            <span className="text-right text-xs font-mono tabular-nums text-slate-800">
                              {score == null ? "n/a" : `${score.toFixed(2)}%`}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                    <p className="text-[11px] text-slate-500">
                      The bar is bounded to 0–100 for display; raw MAE, RMSE, MAPE and R² remain in the table below.
                    </p>
                  </div>

                  <div className="overflow-x-auto border border-slate-200 rounded-md">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 font-mono">
                        <tr>
                          <th className="py-2.5 px-3">Model</th>
                          <th className="py-2.5 px-3 text-right">MAE</th>
                          <th className="py-2.5 px-3 text-right">RMSE</th>
                          <th className="py-2.5 px-3 text-right">MAPE (%)</th>
                          <th className="py-2.5 px-3 text-right">sMAPE (%)</th>
                          <th className="py-2.5 px-3 text-right">R²</th>
                          <th className="py-2.5 px-3 text-right">Params</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                        {evalReport.models.map((row) => (
                          <tr key={row.model_name} className="hover:bg-slate-50">
                            <td className="py-2.5 px-3 font-semibold text-slate-900">
                              {row.model_name}
                            </td>
                            <td className="py-2.5 px-3 text-right">{row.mae}</td>
                            <td className="py-2.5 px-3 text-right">{row.rmse}</td>
                            <td className="py-2.5 px-3 text-right">{row.mape_pct ?? "n/a"}</td>
                            <td className="py-2.5 px-3 text-right">{row.smape_pct ?? "n/a"}</td>
                            <td className="py-2.5 px-3 text-right">{row.r2 ?? "n/a"}</td>
                            <td className="py-2.5 px-3 text-right">
                              {row.parameter_count ?? "n/a"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {predictionCheckRows.length > 0 && predictionModelKeys.length > 0 && (
                    <div className="space-y-3">
                      <div>
                        <h3 className="text-sm font-semibold text-slate-900">Prediction check against actual values</h3>
                        <p className="text-xs text-slate-600 mt-1">
                          Sample from the end of the available held-out prediction preview. Absolute error is |predicted − actual|.
                        </p>
                      </div>
                      <div className="overflow-x-auto border border-slate-200 rounded-md">
                        <table className="w-full text-left text-xs">
                          <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 font-mono">
                            <tr>
                              <th rowSpan={2} className="py-2 px-3">Timestamp</th>
                              <th rowSpan={2} className="py-2 px-3 text-right">Actual</th>
                              {predictionModelKeys.map((key) => (
                                <th key={key} colSpan={2} className="py-2 px-3 text-center border-l border-slate-200">
                                  {key.replaceAll("_", " ")}
                                </th>
                              ))}
                            </tr>
                            <tr>
                              {predictionModelKeys.map((key) => (
                                <React.Fragment key={key}>
                                  <th className="py-2 px-3 text-right border-l border-slate-200">Predicted</th>
                                  <th className="py-2 px-3 text-right">Abs. error</th>
                                </React.Fragment>
                              ))}
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                            {predictionCheckRows.map((row, index) => {
                              const actual = Number(row.actual);
                              return (
                                <tr key={`${String(row.timestamp)}-${index}`} className="hover:bg-slate-50">
                                  <td className="py-2 px-3 whitespace-nowrap">{String(row.timestamp ?? "n/a")}</td>
                                  <td className="py-2 px-3 text-right font-semibold">
                                    {Number.isFinite(actual) ? actual.toFixed(4) : "n/a"}
                                  </td>
                                  {predictionModelKeys.map((key) => {
                                    const predicted = Number(row[key]);
                                    return (
                                      <React.Fragment key={key}>
                                        <td className="py-2 px-3 text-right border-l border-slate-100">
                                          {Number.isFinite(predicted) ? predicted.toFixed(4) : "n/a"}
                                        </td>
                                        <td className="py-2 px-3 text-right">
                                          {Number.isFinite(actual) && Number.isFinite(predicted)
                                            ? Math.abs(predicted - actual).toFixed(4)
                                            : "n/a"}
                                        </td>
                                      </React.Fragment>
                                    );
                                  })}
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {predPreview.length > 0 && (
                    <ForecastChart
                      rows={predPreview}
                      seriesKeys={predSeriesKeys}
                      unitLabel={evalReport.target_unit}
                      powerCapLimit={overview?.config.thresholds.power_cap_limit}
                      coolingThreshold={overview?.config.thresholds.cooling_activation_threshold}
                    />
                  )}
                </div>
              )}
            </section>
          </div>
        )}

        {/* TAB 4: COOLING & POWER-CAP PROXY */}
        {activeTab === "cooling" && (
          <div className="space-y-8">
            <section className="bg-white border border-slate-200 rounded-md p-6 space-y-5">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <h2 className="text-lg font-semibold text-slate-900 flex items-center gap-2">
                    <ThermometerSnowflake className="w-4 h-4 text-slate-500" />
                    <span>Cooling &amp; Power-Cap Threshold Workbench</span>
                  </h2>
                  <p className="text-xs text-slate-600 mt-1 max-w-2xl">
                    <strong>Simulation / Power-Only Proxy Notice:</strong> Thresholds remain unset
                    by default until documented limits and verified units are supplied. When no
                    measured thermal column is configured, cooling events are labeled explicitly as
                    a power-only proxy simulation.
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-4 gap-4 items-end">
                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-700">
                    Power-Cap Limit ({overview?.config.dataset.target_unit || "unverified unit"})
                  </span>
                  <input
                    type="number"
                    step="any"
                    value={capInput}
                    onChange={(e) => setCapInput(e.target.value)}
                    placeholder="Unset"
                    className="w-full rounded-md border border-slate-300 px-3 py-2 text-xs font-mono focus:outline-none focus:ring-2 focus:ring-sky-500"
                  />
                </label>

                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-700">
                    Cooling Proxy Activation Threshold
                  </span>
                  <input
                    type="number"
                    step="any"
                    value={coolingInput}
                    onChange={(e) => setCoolingInput(e.target.value)}
                    placeholder="Unset"
                    className="w-full rounded-md border border-slate-300 px-3 py-2 text-xs font-mono focus:outline-none focus:ring-2 focus:ring-sky-500"
                  />
                </label>

                <div className="flex items-center gap-2 pb-2">
                  <input
                    id="units-verified-toggle"
                    type="checkbox"
                    checked={unitsVerifiedInput}
                    onChange={(e) => setUnitsVerifiedInput(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-300 text-sky-600"
                  />
                  <label htmlFor="units-verified-toggle" className="text-xs text-slate-700">
                    Documented units verified
                  </label>
                </div>

                <div className="flex items-center gap-2 justify-end">
                  <button
                    type="button"
                    onClick={() => handleSimulateCooling(false)}
                    disabled={busyAction !== null}
                    className="px-3 py-2 rounded-md border border-slate-300 bg-white text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
                  >
                    Preview Simulation
                  </button>
                  <button
                    type="button"
                    onClick={() => handleSimulateCooling(true)}
                    disabled={busyAction !== null}
                    className="px-4 py-2 rounded-md bg-slate-900 text-white text-xs font-medium hover:bg-slate-800 cursor-pointer"
                  >
                    Save &amp; Run
                  </button>
                </div>
              </div>

              {simResult && simResult.status === "unconfigured" && (
                <div className="border border-amber-200 bg-amber-50 rounded-md p-4 space-y-2 text-xs text-amber-900">
                  <div className="font-semibold">{simResult.simulation_label}</div>
                  <ul className="list-disc pl-5 space-y-1">
                    {(simResult.blocking_reasons || []).map((reason, idx) => (
                      <li key={idx}>{reason}</li>
                    ))}
                  </ul>
                </div>
              )}

              {simResult && simResult.status === "simulated" && (
                <div className="space-y-5">
                  <div className="border border-sky-200 bg-sky-50 rounded-md px-4 py-2.5 text-xs font-medium text-sky-900">
                    {simResult.simulation_label} · Model: {simResult.model_evaluated}
                  </div>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                    <div className="border border-slate-200 rounded-md p-4">
                      <div className="text-xs font-mono text-slate-500">Actual Cap Breaches</div>
                      <div className="text-xl font-semibold font-mono tabular-nums mt-1">
                        {simResult.actual_cap_breaches}
                      </div>
                    </div>
                    <div className="border border-slate-200 rounded-md p-4">
                      <div className="text-xs font-mono text-slate-500">Predicted Cap Breaches</div>
                      <div className="text-xl font-semibold font-mono tabular-nums mt-1">
                        {simResult.predicted_cap_breaches}
                      </div>
                    </div>
                    <div className="border border-slate-200 rounded-md p-4">
                      <div className="text-xs font-mono text-slate-500">Cap Detection Hits</div>
                      <div className="text-xl font-semibold font-mono tabular-nums mt-1">
                        {simResult.cap_breach_detection_hits}
                      </div>
                    </div>
                    <div className="border border-slate-200 rounded-md p-4">
                      <div className="text-xs font-mono text-slate-500">
                        Predicted Cooling Proxy Events
                      </div>
                      <div className="text-xl font-semibold font-mono tabular-nums mt-1">
                        {simResult.predicted_cooling_proxy_events}
                      </div>
                    </div>
                  </div>
                  {simResult.preview_series && simResult.preview_series.length > 0 && (
                    <ForecastChart
                      rows={simResult.preview_series}
                      seriesKeys={["actual", "predicted"]}
                      unitLabel={simResult.target_unit ?? null}
                      powerCapLimit={simResult.power_cap_limit}
                      coolingThreshold={simResult.cooling_activation_threshold}
                    />
                  )}
                </div>
              )}
            </section>
          </div>
        )}

        {/* TAB 5: OPTIONAL GENAI BRIEFING */}
        {activeTab === "briefing" && (
          <section className="bg-white border border-slate-200 rounded-md p-6 space-y-5">
            <div>
              <h2 className="text-lg font-semibold text-slate-900 flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-slate-500" />
                <span>Optional Research Briefing (Server-Side Gemini)</span>
              </h2>
              <p className="text-xs text-slate-600 mt-1">
                Uses <code className="font-mono">GEMINI_API_KEY</code> exclusively on the server.
                Summarizes only verified workspace JSON artifacts without fabricating missing data.
              </p>
            </div>

            <div className="border border-slate-200 bg-slate-50 rounded-md p-4 text-xs text-slate-700 space-y-1">
              <div className="font-semibold text-slate-900">Grounding status</div>
              {evalReport ? (
                <p>
                  Gemini will receive the recorded {evalReport.models.length}-model evaluation summary
                  ({evalReport.evaluated_sequences.toLocaleString()} held-out windows, target{" "}
                  <span className="font-mono">{evalReport.target_column}</span>) along with available dataset
                  inspection and split metadata. It is an explanation of the report, not a separate model test.
                </p>
              ) : (
                <p>No evaluation report is available yet, so Gemini cannot assess model performance. Run the test evaluation first.</p>
              )}
            </div>

            {!overview?.genai.configured ? (
              <div className="border border-slate-200 bg-slate-50 rounded-md p-5 space-y-2 text-xs text-slate-700">
                <div className="font-semibold text-slate-900">GenAI Feature Unavailable</div>
                <p>{overview?.genai.message}</p>
              </div>
            ) : (
              <form onSubmit={handleAskBriefing} className="space-y-4">
                <textarea
                  rows={3}
                  value={genaiPrompt}
                  onChange={(e) => setGenaiPrompt(e.target.value)}
                  className="w-full rounded-md border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-sky-500"
                />
                <button
                  type="submit"
                  disabled={busyAction !== null}
                  className="px-4 py-2 rounded-md bg-slate-900 text-white text-xs font-medium hover:bg-slate-800 disabled:opacity-60 cursor-pointer"
                >
                  {busyAction === "briefing" ? "Generating Briefing..." : "Generate Grounded Summary"}
                </button>
                {genaiResponse && (
                  <div className="border border-slate-200 bg-slate-50 rounded-md p-4 text-sm text-slate-800 whitespace-pre-wrap leading-relaxed">
                    {genaiResponse}
                  </div>
                )}
              </form>
            )}
          </section>
        )}
      </main>
    </div>
  );
}
