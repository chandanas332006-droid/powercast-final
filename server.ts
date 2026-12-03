import "dotenv/config";
import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
import express from "express";
import { GoogleGenAI } from "@google/genai";

const execFileAsync = promisify(execFile);
const PROJECT_ROOT = path.resolve(process.cwd());
const PORT = Number(process.env.PORT || 3000);
const PYTHON_BACKEND_URL = process.env.PYTHON_BACKEND_URL || "http://127.0.0.1:8000";

function resolveConfinedPath(rawRelativeOrSubpath: string, fallbackRelative: string): string {
  const candidate = rawRelativeOrSubpath && rawRelativeOrSubpath.trim()
    ? rawRelativeOrSubpath.trim()
    : fallbackRelative;
  const resolved = path.isAbsolute(candidate)
    ? path.resolve(candidate)
    : path.resolve(PROJECT_ROOT, candidate);
  if (resolved !== PROJECT_ROOT && !resolved.startsWith(PROJECT_ROOT + path.sep)) {
    throw new Error("Configured path must reside inside the PowerCast workspace root.");
  }
  return resolved;
}

function getPaths() {
  const configPath = resolveConfinedPath(
    process.env.POWERCAST_CONFIG_PATH || "config/powercast.config.json",
    "config/powercast.config.json"
  );
  const rawConfig = fs.existsSync(configPath)
    ? JSON.parse(fs.readFileSync(configPath, "utf-8"))
    : { paths: {}, dataset: {}, split: {}, training: {}, thresholds: {} };

  const cfgPaths = rawConfig.paths || {};
  return {
    configPath,
    rawConfig,
    rawDir: resolveConfinedPath(process.env.POWERCAST_RAW_DATA_DIR || cfgPaths.raw_data_dir || "data/raw", "data/raw"),
    processedDir: resolveConfinedPath(
      process.env.POWERCAST_PROCESSED_DATA_DIR || cfgPaths.processed_data_dir || "data/processed",
      "data/processed"
    ),
    reportsDir: resolveConfinedPath(process.env.POWERCAST_REPORTS_DIR || cfgPaths.reports_dir || "reports", "reports"),
    modelsDir: resolveConfinedPath(process.env.POWERCAST_MODELS_DIR || cfgPaths.models_dir || "models", "models"),
  };
}

function readJsonIfExists(filePath: string): Record<string, unknown> | null {
  if (!fs.existsSync(filePath)) return null;
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf-8"));
  } catch {
    return null;
  }
}

function listRawCsvFiles(rawDir: string): string[] {
  if (!fs.existsSync(rawDir)) return [];
  return fs
    .readdirSync(rawDir, { withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.toLowerCase().endsWith(".csv"))
    .map((entry) => entry.name)
    .sort((a, b) => a.localeCompare(b));
}

function parsePredictionPreview(csvPath: string, limit = 160): Array<Record<string, string | number>> {
  if (!fs.existsSync(csvPath)) return [];
  const raw = fs.readFileSync(csvPath, "utf-8").trim();
  if (!raw) return [];
  const lines = raw.split(/\r?\n/);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map((h) => h.trim());
  const rows: Array<Record<string, string | number>> = [];
  for (let i = 1; i < Math.min(lines.length, limit + 1); i++) {
    const parts = lines[i].split(",");
    if (parts.length !== headers.length) continue;
    const item: Record<string, string | number> = {};
    headers.forEach((h, idx) => {
      if (h === "timestamp") {
        item[h] = parts[idx];
      } else {
        const n = Number(parts[idx]);
        item[h] = Number.isFinite(n) ? n : parts[idx];
      }
    });
    rows.push(item);
  }
  return rows;
}

async function tryProxyPythonBackend(
  endpoint: string,
  method: "GET" | "POST" | "PUT",
  body?: unknown
): Promise<{ reachable: boolean; status: number; data: unknown }> {
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 1500);
    const response = await fetch(`${PYTHON_BACKEND_URL}${endpoint}`, {
      method,
      headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    clearTimeout(timeout);
    const data = await response.json().catch(() => ({}));
    return { reachable: true, status: response.status, data };
  } catch {
    return { reachable: false, status: 503, data: null };
  }
}

async function runPythonScript(moduleName: string, args: string[] = []): Promise<{ ok: boolean; stdout: string; stderr: string }> {
  const venvWin = path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe");
  const venvUnix = path.join(PROJECT_ROOT, ".venv", "bin", "python");
  const pythonBin = fs.existsSync(venvWin)
    ? venvWin
    : fs.existsSync(venvUnix)
      ? venvUnix
      : "python3";

  try {
    const { stdout, stderr } = await execFileAsync(pythonBin, ["-m", moduleName, ...args], {
      cwd: PROJECT_ROOT,
      timeout: 30000,
    });
    return { ok: true, stdout, stderr };
  } catch (error: unknown) {
    const err = error as { stdout?: string; stderr?: string; message?: string };
    return {
      ok: false,
      stdout: err.stdout || "",
      stderr: err.stderr || err.message || "Python command failed.",
    };
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "1mb" }));

  app.get("/api/overview", async (_req, res) => {
    const { rawConfig, rawDir, processedDir, reportsDir, modelsDir } = getPaths();
    const pyHealth = await tryProxyPythonBackend("/api/health", "GET");
    const csvFiles = listRawCsvFiles(rawDir);
    const inspectionReport = readJsonIfExists(path.join(reportsDir, "data_quality_report.json"));
    const splitManifest = readJsonIfExists(path.join(processedDir, "split_manifest.json"));
    const trainingSummary = readJsonIfExists(path.join(modelsDir, "training_summary.json"));
    const evaluationMetrics = readJsonIfExists(path.join(reportsDir, "evaluation_metrics.json"));
    const predictionPreview = parsePredictionPreview(path.join(reportsDir, "test_predictions.csv"));
    const zipExists = fs.existsSync(path.join(PROJECT_ROOT, "exports", "powercast-vscode-project.zip"));

    const geminiConfigured = Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim());

    res.json({
      projectName: rawConfig.project_name || "PowerCast",
      pythonBackendReachable: pyHealth.reachable,
      config: rawConfig,
      paths: {
        rawDataDir: path.relative(PROJECT_ROOT, rawDir) || "data/raw",
        processedDataDir: path.relative(PROJECT_ROOT, processedDir) || "data/processed",
        reportsDir: path.relative(PROJECT_ROOT, reportsDir) || "reports",
        modelsDir: path.relative(PROJECT_ROOT, modelsDir) || "models",
      },
      dataset: {
        expectedFileCount: rawConfig.dataset?.expected_file_count ?? 16,
        discoveredFiles: csvFiles,
        discoveredFileCount: csvFiles.length,
        inspectionReport,
        splitManifest,
      },
      models: {
        supported: ["persistence", "gru", "transformer", "hybrid_gru_transformer"],
        trainingSummary,
      },
      evaluation: {
        report: evaluationMetrics,
        predictionPreview,
      },
      genai: {
        configured: geminiConfigured,
        model: process.env.POWERCAST_GENAI_MODEL || "gemini-4-hydrogen",
        message: geminiConfigured
          ? "Server-side Gemini briefing is enabled via environment configuration."
          : "GEMINI_API_KEY is not configured. GenAI briefing is disabled, while all inspection, pipeline, training, and evaluation tools run normally.",
      },
      zipAvailable: zipExists,
    });
  });

  app.put("/api/config", async (req, res) => {
    const proxied = await tryProxyPythonBackend("/api/config", "PUT", req.body);
    if (proxied.reachable) {
      return res.status(proxied.status).json(proxied.data);
    }

    const { configPath, rawConfig } = getPaths();
    const body = req.body || {};
    if (body.dataset && typeof body.dataset === "object") {
      rawConfig.dataset = { ...(rawConfig.dataset || {}), ...body.dataset };
    }
    if (body.thresholds && typeof body.thresholds === "object") {
      rawConfig.thresholds = { ...(rawConfig.thresholds || {}), ...body.thresholds };
    }
    fs.writeFileSync(configPath, JSON.stringify(rawConfig, null, 2), "utf-8");
    return res.json(rawConfig);
  });

  app.post("/api/dataset/inspect", async (_req, res) => {
    const proxied = await tryProxyPythonBackend("/api/dataset/inspect", "POST");
    if (proxied.reachable) {
      return res.status(proxied.status).json(proxied.data);
    }

    await runPythonScript("backend.scripts.inspect_data");
    const { reportsDir } = getPaths();
    const report = readJsonIfExists(path.join(reportsDir, "data_quality_report.json"));
    if (!report) {
      return res.status(500).json({ error: "Inspection did not produce reports/data_quality_report.json." });
    }
    return res.json(report);
  });

  app.post("/api/dataset/prepare", async (_req, res) => {
    const proxied = await tryProxyPythonBackend("/api/dataset/prepare", "POST");
    if (proxied.reachable) {
      return res.status(proxied.status).json(proxied.data);
    }

    const result = await runPythonScript("backend.scripts.prepare_data");
    if (!result.ok) {
      return res.status(400).json({ detail: result.stderr || "Data preparation blocked." });
    }
    return res.json(JSON.parse(result.stdout));
  });

  app.post("/api/models/train", async (req, res) => {
    const proxied = await tryProxyPythonBackend("/api/models/train", "POST", req.body);
    if (proxied.reachable) {
      return res.status(proxied.status).json(proxied.data);
    }
    return res.status(503).json({
      detail:
        "PyTorch training requires the local Python FastAPI backend or VS Code CLI (`python -m backend.scripts.train --model all`) with PyTorch installed.",
    });
  });

  app.post("/api/evaluation/run", async (_req, res) => {
    const proxied = await tryProxyPythonBackend("/api/evaluation/run", "POST");
    if (proxied.reachable) {
      return res.status(proxied.status).json(proxied.data);
    }
    return res.status(503).json({
      detail:
        "Model evaluation runs via the Python backend (`uvicorn backend.app.main:app`) or CLI (`python -m backend.scripts.evaluate`).",
    });
  });

  app.post("/api/cooling/simulate", async (req, res) => {
    const proxied = await tryProxyPythonBackend("/api/cooling/simulate", "POST", req.body);
    if (proxied.reachable) {
      return res.status(proxied.status).json(proxied.data);
    }

    const { rawConfig, reportsDir } = getPaths();
    const th = rawConfig.thresholds || {};
    const powerCap = req.body?.power_cap_override ?? th.power_cap_limit ?? null;
    const coolingThr = req.body?.cooling_threshold_override ?? th.cooling_activation_threshold ?? null;
    const predPath = path.join(reportsDir, "test_predictions.csv");
    const blocking: string[] = [];

    if (!th.documented_units_verified && req.body?.power_cap_override == null && req.body?.cooling_threshold_override == null) {
      blocking.push("thresholds.documented_units_verified is false in config/powercast.config.json.");
    }
    if (powerCap == null) blocking.push("power_cap_limit is unset.");
    if (coolingThr == null) blocking.push("cooling_activation_threshold is unset.");
    if (!fs.existsSync(predPath)) {
      blocking.push("reports/test_predictions.csv is missing (run training and evaluation first).");
    }

    if (blocking.length > 0) {
      return res.json({
        status: "unconfigured",
        simulation_label: "Power-only proxy simulation (thresholds or predictions unavailable)",
        documented_units_verified: Boolean(th.documented_units_verified),
        target_unit: rawConfig.dataset?.target_unit ?? null,
        power_cap_limit: powerCap,
        cooling_activation_threshold: coolingThr,
        blocking_reasons: blocking,
      });
    }

    const rows = parsePredictionPreview(predPath, 5000);
    const firstRow = rows[0] || {};
    const availableModels = Object.keys(firstRow).filter((k) => k !== "timestamp" && k !== "actual");
    const chosen = availableModels.includes(req.body?.model_name)
      ? req.body.model_name
      : availableModels[availableModels.length - 1];

    let actualCap = 0;
    let predCap = 0;
    let hits = 0;
    let actualCool = 0;
    let predCool = 0;
    const previewSeries = rows.slice(0, 240).map((r) => {
      const a = Number(r.actual);
      const p = Number(r[chosen]);
      return {
        timestamp: String(r.timestamp),
        actual: a,
        predicted: p,
        exceeds_cap: p > Number(powerCap),
        cooling_proxy_active: p >= Number(coolingThr),
      };
    });

    for (const r of rows) {
      const a = Number(r.actual);
      const p = Number(r[chosen]);
      if (a > Number(powerCap)) actualCap++;
      if (p > Number(powerCap)) predCap++;
      if (a > Number(powerCap) && p > Number(powerCap)) hits++;
      if (a >= Number(coolingThr)) actualCool++;
      if (p >= Number(coolingThr)) predCool++;
    }

    return res.json({
      status: "simulated",
      simulation_label:
        "SIMULATION / POWER-ONLY PROXY — inferred from predicted power without direct thermal sensor verification",
      is_power_only_proxy: true,
      model_evaluated: chosen,
      available_models: availableModels,
      target_unit: rawConfig.dataset?.target_unit || "unverified_unit",
      power_cap_limit: Number(powerCap),
      cooling_activation_threshold: Number(coolingThr),
      total_steps: rows.length,
      actual_cap_breaches: actualCap,
      predicted_cap_breaches: predCap,
      cap_breach_detection_hits: hits,
      actual_cooling_proxy_events: actualCool,
      predicted_cooling_proxy_events: predCool,
      preview_series: previewSeries,
    });
  });

  app.get("/api/project/download-zip", async (_req, res) => {
    const zipPath = path.join(PROJECT_ROOT, "exports", "powercast-vscode-project.zip");
    if (!fs.existsSync(zipPath)) {
      const built = await runPythonScript("backend.scripts.create_zip");
      if (!built.ok || !fs.existsSync(zipPath)) {
        return res.status(500).json({ error: "Could not build PowerCast ZIP archive." });
      }
    }
    return res.download(zipPath, "powercast-vscode-project.zip");
  });

  app.get("/api/genai/status", (_req, res) => {
    const apiKey = process.env.GEMINI_API_KEY?.trim();
    const model = process.env.POWERCAST_GENAI_MODEL || "gemini-4-hydrogen";
    if (!apiKey) {
      return res.json({
        configured: false,
        model,
        message:
          "GenAI research briefing is unavailable because GEMINI_API_KEY is not set on the server. All PowerCast pipeline, model training, and evaluation features work normally without it.",
      });
    }
    return res.json({
      configured: true,
      model,
      message: "Gemini server-side briefing is ready.",
    });
  });

  app.post("/api/genai/briefing", async (req, res) => {
    const apiKey = process.env.GEMINI_API_KEY?.trim();
    const model = process.env.POWERCAST_GENAI_MODEL || "gemini-4-hydrogen";
    if (!apiKey) {
      return res.status(503).json({
        configured: false,
        error:
          "GEMINI_API_KEY is not configured in the server environment. Set GEMINI_API_KEY in .env (locally) or Secrets to enable AI research summaries.",
      });
    }

    const question = typeof req.body?.prompt === "string" && req.body.prompt.trim()
      ? req.body.prompt.trim()
      : "Summarize the current verified dataset inspection status, pipeline readiness, and any real evaluation metrics.";

    const { rawConfig, reportsDir, processedDir } = getPaths();
    const contextSnapshot = {
      datasetConfig: rawConfig.dataset,
      thresholdsConfig: rawConfig.thresholds,
      inspectionReport: readJsonIfExists(path.join(reportsDir, "data_quality_report.json")),
      splitManifest: readJsonIfExists(path.join(processedDir, "split_manifest.json")),
      evaluationMetrics: readJsonIfExists(path.join(reportsDir, "evaluation_metrics.json")),
    };

    try {
      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: {
          headers: {
            "User-Agent": "aistudio-build",
          },
        },
      });
      const response = await ai.models.generateContent({
        model,
        contents: `User question: ${question}\n\nVerified workspace JSON state:\n${JSON.stringify(contextSnapshot, null, 2)}`,
        config: {
          systemInstruction:
            "You are a factual research-engineering assistant for PowerCast. Only cite filenames, column names, row counts, units, thresholds, and model metrics that explicitly appear in the provided JSON state. If CSVs are missing, schema is unverified, or evaluation metrics are null, state that explicitly and never fabricate numbers.",
        },
      });
      return res.json({
        configured: true,
        model,
        text: response.text || "No response text returned by Gemini.",
      });
    } catch (error: unknown) {
      const err = error as { message?: string };
      return res.status(502).json({
        configured: true,
        error: err.message || "Upstream Gemini API request failed.",
      });
    }
  });

  if (process.env.NODE_ENV === "production") {
    const distDir = path.join(PROJECT_ROOT, "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  } else {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`PowerCast server listening on http://localhost:${PORT}`);
  });
}

startServer();
