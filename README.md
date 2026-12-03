# PowerCast — Reproducible Power Forecasting Workbench

PowerCast is a complete Python + React/TypeScript research workbench for inspecting multi-file power time-series CSV datasets, preparing leak-free chronological splits, training and comparing Persistence, GRU, Transformer, and Hybrid GRU–Transformer models, and running configurable cooling/power-cap proxy simulations.

---

## Current Project State (Honest Separation)

- **Implemented and runnable now:** Project structure, VS Code launch/task configs, configurable path loader (`config/powercast.config.json`), CSV discovery and data-quality inspection CLI, chronological data-cleaning pipeline, Persistence / GRU / Transformer / Hybrid GRU–Transformer architectures, evaluation metrics pipeline, FastAPI backend, Express/Vite dashboard, unit tests, and ZIP packager.
- **Requires your 16 CSV files:** Populating `data/raw/`, running dataset inspection to discover actual columns, row counts, timestamps, missingness, and sampling cadence, and generating chronological splits in `data/processed/`.
- **Requires documented units or thresholds:** Target power unit (`target_unit`), sampling interval (`expected_sampling_seconds`), `power_cap_limit`, and `cooling_activation_threshold` are intentionally left `null` until you verify them from your dataset and documentation.
- **Requires training or evaluation runs:** Saved model checkpoints (`models/`) and real test metrics (`reports/evaluation_metrics.json`, `reports/test_predictions.csv`) are produced only after you explicitly run training and evaluation.

---

## 1. Required Software and Versions

- **Windows 10 / 11** (or macOS / Linux; PowerShell examples below are for Windows)
- **Visual Studio Code** (latest) with recommended extensions:
  - Python (`ms-python.python`)
  - Pylance (`ms-python.vscode-pylance`)
  - Tailwind CSS IntelliSense (`bradlc.vscode-tailwindcss`)
- **Python 3.10, 3.11, or 3.12** (`python --version`)
- **Node.js 20+ (22 LTS recommended)** and `npm` (`node --version`)

---

## 2. Open the Project in VS Code

1. Download or extract the PowerCast project folder (or open the workspace folder directly).
2. In VS Code, click **File -> Open Folder...** and select the `powercast` root folder (the folder containing `package.json`, `requirements.txt`, and `config/`).
3. Open a new terminal in VS Code: **Terminal -> New Terminal** (choose **PowerShell** on Windows).

---

## 3. Create & Activate Python Virtual Environment (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(macOS/Linux bash equivalent: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)*

In VS Code, press `Ctrl+Shift+P` -> **Python: Select Interpreter** -> select `.venv\Scripts\python.exe`.

---

## 4. Install Node.js Dependencies & Optional Environment File

```powershell
npm install
Copy-Item .env.example .env
```

All dataset and artifact directories are configurable in `.env` or `config/powercast.config.json`:
- `POWERCAST_RAW_DATA_DIR="data/raw"`
- `POWERCAST_PROCESSED_DATA_DIR="data/processed"`
- `POWERCAST_REPORTS_DIR="reports"`
- `POWERCAST_MODELS_DIR="models"`
- `GEMINI_API_KEY=` *(optional — leave blank if you do not want AI briefing; all forecasting features work without it)*

---

## 5. Place Your 16 CSV Files

Copy your **16 original CSV files** into:

```text
data/raw/
```

Do **not** edit your raw files; PowerCast reads `data/raw/` strictly read-only.

---

## 6. Inspect the Dataset (Stage 2)

Run the inspection command to scan every `.csv` file in `data/raw/`, audit timestamps, detect candidate numeric/timestamp columns, check header consistency, and generate `reports/data_quality_report.json` and `reports/data_quality_report.md`:

```powershell
python -m backend.scripts.inspect_data
```

If your CSV files are very large (hundreds of MB or GB) and you want an instant schema and timestamp preview first, run with `--max-rows` and `--skip-hash`:

```powershell
python -m backend.scripts.inspect_data --max-rows 50000 --skip-hash
```

After inspecting the report, open `config/powercast.config.json` (or use the **Inspection** tab in the dashboard) and fill in the verified columns and units:
- `dataset.timestamp_column`
- `dataset.target_column`
- `dataset.feature_columns`
- `dataset.target_unit`
- `dataset.expected_sampling_seconds`
- `dataset.schema_verified`: set to `true`

---

## 7. Prepare Chronological Splits (Stage 3)

Once `schema_verified` is `true`, generate leak-free chronological `train.csv`, `val.csv`, `test.csv`, `scaler_params.json` (fitted on `train` only), and `split_manifest.json` in `data/processed/`:

```powershell
python -m backend.scripts.prepare_data
```

---

## 8. Train & Evaluate Models (Stages 4–5)

Training never starts automatically. Run training explicitly once splits are prepared:

```powershell
python -m backend.scripts.train --model all
```

*(Or train a subset: `python -m backend.scripts.train --model persistence gru hybrid_gru_transformer`)*

Evaluate all trained models on the identical chronological test split:

```powershell
python -m backend.scripts.evaluate
```

Saved outputs:
- Model checkpoints & metadata: `models/<model_name>/`
- Reproducible metrics & aligned predictions: `reports/evaluation_metrics.json`, `reports/evaluation_metrics.md`, `reports/test_predictions.csv`

---

## 9. Launch the Backend and Dashboard (Stages 6–8)

Open **two** terminals in VS Code:

**Terminal 1 — Python FastAPI backend (port 8000):**
```powershell
.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Web server & React dashboard (port 3000):**
```powershell
npm run dev
```

Open **http://localhost:3000** in your browser.

---

## 10. Run Tests

Run the full test suite (or the standard-library inspection/pipeline tests):

```powershell
.venv\Scripts\Activate.ps1
pytest
```

Standard-library test command (runs even without optional packages):

```powershell
python -m unittest discover -s tests -v
```

---

## 11. Common Setup Errors & Fixes

1. **PowerShell blocks `.venv\Scripts\Activate.ps1` (`ExecutionPolicy` error):**
   Run this once in PowerShell for your user account:
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   ```
2. **`ModuleNotFoundError: No module named 'backend'`:**
   Run commands from the project root folder using `python -m backend.scripts.inspect_data` rather than `python backend/scripts/inspect_data.py`.
3. **`PipelineConfigurationError: No CSV files found` or `schema_verified must be set to true`:**
   Verify your 16 CSVs are inside `data/raw/`, run `python -m backend.scripts.inspect_data`, and set `timestamp_column`, `target_column`, `feature_columns`, and `schema_verified: true` in `config/powercast.config.json`.
4. **PyTorch installation issues on Windows:**
   For CPU-only systems, install PyTorch CPU wheels first:
   ```powershell
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
5. **Port 3000 or 8000 already in use:**
   Change `PORT` in `.env` for the web server, or run uvicorn on another port and update `PYTHON_BACKEND_URL` in `.env`.
