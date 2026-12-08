export interface ColumnInspection {
  name: string;
  inferred_type: string;
  non_null_count: number;
  missing_count: number;
  missing_pct: number;
  unique_count_sampled: number;
  numeric_stats: {
    min: number;
    max: number;
    mean: number;
    std: number;
  } | null;
}

export interface FileInspection {
  filename: string;
  size_bytes: number;
  sha256: string;
  encoding: string;
  delimiter: string;
  empty_file: boolean;
  row_count: number;
  malformed_rows?: number;
  column_count: number;
  columns: ColumnInspection[];
  candidate_timestamp_columns: string[];
  candidate_numeric_columns: string[];
  timestamp_audit: {
    column: string;
    parsed_count: number;
    unparseable_count: number;
    duplicate_timestamp_count: number;
    monotonic_increasing: boolean;
    non_monotonic_transitions: number;
    min_timestamp: string;
    max_timestamp: string;
    median_sampling_seconds: number | null;
    min_sampling_seconds: number | null;
    max_sampling_seconds: number | null;
    irregular_gap_count: number;
  } | null;
}

export interface InspectionReport {
  status: "missing_raw_files" | "inspected";
  generated_at_utc: string;
  raw_data_dir: string;
  expected_file_count: number;
  discovered_file_count: number;
  total_rows?: number;
  message: string;
  files: FileInspection[];
  schema_consistency: {
    identical_headers: boolean;
    common_columns: string[];
    union_columns: string[];
    per_file_schema_diff: Array<{ filename: string; missing_columns: string[] }>;
  };
  readiness: {
    ready_for_pipeline: boolean;
    blocking_issues: string[];
  };
}

export interface SplitManifest {
  status: string;
  generated_at_utc: string;
  split_strategy: string;
  timestamp_column: string;
  target_column: string;
  target_unit: string | null;
  model_input_columns: string[];
  audit: {
    raw_files_processed: number;
    unparseable_timestamps_dropped: number;
    duplicate_timestamps_dropped: number;
    missing_cells_forward_filled: number;
    incomplete_rows_dropped: number;
    total_clean_rows: number;
  };
  splits: {
    train: { rows: number; start: string; end: string };
    val: { rows: number; start: string; end: string };
    test: { rows: number; start: string; end: string };
  };
}

export interface EvaluatedModelRow {
  model_name: string;
  parameter_count: number | null;
  training_seconds?: number;
  sample_count: number;
  mae: number;
  rmse: number;
  mape_pct: number | null;
  smape_pct: number | null;
  r2: number | null;
}

export interface EvaluationReport {
  status: string;
  generated_at_utc: string;
  random_seed: number;
  target_column: string;
  target_unit: string | null;
  sequence_length: number;
  forecast_horizon: number;
  test_split?: {
    rows: number;
    start: string;
    end: string;
  };
  evaluated_sequences: number;
  models: EvaluatedModelRow[];
  predictions_file: string;
}

export interface CoolingSimResult {
  status: "unconfigured" | "simulated";
  simulation_label: string;
  is_power_only_proxy?: boolean;
  documented_units_verified?: boolean;
  model_evaluated?: string;
  available_models?: string[];
  target_unit?: string | null;
  power_cap_limit?: number | null;
  cooling_activation_threshold?: number | null;
  total_steps?: number;
  actual_cap_breaches?: number;
  predicted_cap_breaches?: number;
  cap_breach_detection_hits?: number;
  actual_cooling_proxy_events?: number;
  predicted_cooling_proxy_events?: number;
  blocking_reasons?: string[];
  preview_series?: Array<{
    timestamp: string;
    actual: number;
    predicted: number;
    exceeds_cap: boolean;
    cooling_proxy_active: boolean;
  }>;
}

export interface PowerCastOverview {
  projectName: string;
  pythonBackendReachable: boolean;
  config: {
    project_name: string;
    paths: Record<string, string>;
    dataset: {
      expected_file_count: number;
      file_glob: string;
      timestamp_column: string | null;
      target_column: string | null;
      feature_columns: string[];
      group_column: string | null;
      expected_sampling_seconds: number | null;
      target_unit: string | null;
      missing_value_strategy: string;
      max_gap_fill_steps: number;
      schema_verified: boolean;
    };
    split: {
      strategy: string;
      train_ratio: number;
      val_ratio: number;
      test_ratio: number;
      sequence_length: number;
      forecast_horizon: number;
      stride: number;
    };
    training: {
      random_seed: number;
      batch_size: number;
      epochs: number;
      learning_rate: number;
      early_stopping_patience: number;
    };
    thresholds: {
      documented_units_verified: boolean;
      power_cap_limit: number | null;
      power_cap_unit: string | null;
      cooling_activation_threshold: number | null;
      cooling_critical_threshold: number | null;
      thermal_column: string | null;
      thermal_unit: string | null;
      power_only_proxy_mode: boolean;
      notes: string;
    };
  };
  paths: {
    rawDataDir: string;
    processedDataDir: string;
    reportsDir: string;
    modelsDir: string;
  };
  dataset: {
    expectedFileCount: number;
    discoveredFiles: string[];
    discoveredFileCount: number;
    inspectionReport: InspectionReport | null;
    splitManifest: SplitManifest | null;
  };
  models: {
    supported: string[];
    trainingSummary: {
      generated_at_utc: string;
      random_seed: number;
      trained_models: Record<string, { parameter_count?: number; training_seconds?: number; best_val_mse_scaled?: number; epochs_completed?: number }>;
    } | null;
  };
  evaluation: {
    report: EvaluationReport | null;
    predictionPreview: Array<Record<string, string | number>>;
  };
  genai: {
    configured: boolean;
    model: string;
    message: string;
  };
  zipAvailable: boolean;
}
