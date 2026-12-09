import React, { useMemo, useState } from "react";

interface ForecastChartProps {
  rows: Array<Record<string, string | number | boolean>>;
  seriesKeys: string[];
  unitLabel: string | null;
  powerCapLimit?: number | null;
  coolingThreshold?: number | null;
}

const SERIES_COLORS: Record<string, string> = {
  actual: "#16A34A",
  predicted: "#2563EB",
  persistence: "#64748B",
  gru: "#0284C7",
  transformer: "#D97706",
  hybrid_gru_transformer: "#0D9488",
};

const POWER_CAP_COLOR = "#DC2626";
const COOLING_THRESHOLD_COLOR = "#9333EA";

export const ForecastChart: React.FC<ForecastChartProps> = ({
  rows,
  seriesKeys,
  unitLabel,
  powerCapLimit,
  coolingThreshold,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 920;
  const height = 300;
  const padLeft = 64;
  const padRight = 24;
  const padTop = 20;
  const padBottom = 38;
  const innerW = width - padLeft - padRight;
  const innerH = height - padTop - padBottom;

  const { minY, maxY, paths } = useMemo(() => {
    const allVals: number[] = [];
    for (const row of rows) {
      for (const k of seriesKeys) {
        const val = Number(row[k]);
        if (Number.isFinite(val)) allVals.push(val);
      }
    }
    if (typeof powerCapLimit === "number" && Number.isFinite(powerCapLimit)) {
      allVals.push(powerCapLimit);
    }
    if (typeof coolingThreshold === "number" && Number.isFinite(coolingThreshold)) {
      allVals.push(coolingThreshold);
    }

    const rawMin = allVals.length ? Math.min(...allVals) : 0;
    const rawMax = allVals.length ? Math.max(...allVals) : 1;
    const span = rawMax - rawMin || 1;
    const y0 = rawMin - span * 0.08;
    const y1 = rawMax + span * 0.08;

    const toX = (idx: number) =>
      rows.length <= 1 ? padLeft : padLeft + (idx / (rows.length - 1)) * innerW;
    const toY = (val: number) =>
      padTop + innerH - ((val - y0) / (y1 - y0)) * innerH;

    const computedPaths = seriesKeys.map((key) => {
      let started = false;
      const d = rows
        .map((r, i) => {
          const val = Number(r[key]);
          if (!Number.isFinite(val)) {
            started = false;
            return "";
          }
          const command = started ? "L" : "M";
          started = true;
          return `${command} ${toX(i).toFixed(2)} ${toY(val).toFixed(2)}`;
        })
        .filter(Boolean)
        .join(" ");
      return { key, d };
    });

    return { minY: y0, maxY: y1, paths: computedPaths };
  }, [rows, seriesKeys, innerW, innerH, powerCapLimit, coolingThreshold]);

  const breachEvents = useMemo(() => {
    const events: Array<{
      timestamp: string;
      series: string;
      value: number;
      reasons: string[];
    }> = [];

    rows.forEach((row) => {
      seriesKeys.forEach((key) => {
        const value = Number(row[key]);
        if (!Number.isFinite(value)) return;

        const reasons: string[] = [];
        if (typeof powerCapLimit === "number" && value > powerCapLimit) {
          reasons.push(`Power cap > ${powerCapLimit}`);
        }
        if (typeof coolingThreshold === "number" && value >= coolingThreshold) {
          reasons.push(`Cooling threshold ≥ ${coolingThreshold}`);
        }
        if (reasons.length) {
          events.push({
            timestamp: String(row.timestamp ?? "unknown time"),
            series: key,
            value,
            reasons,
          });
        }
      });
    });

    return events;
  }, [rows, seriesKeys, powerCapLimit, coolingThreshold]);

  if (!rows.length) {
    return null;
  }

  const toX = (idx: number) =>
    rows.length <= 1 ? padLeft : padLeft + (idx / (rows.length - 1)) * innerW;
  const toY = (val: number) =>
    padTop + innerH - ((val - minY) / (maxY - minY || 1)) * innerH;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minY + (maxY - minY) * t);
  const activeRow = hoverIdx !== null ? rows[hoverIdx] : null;

  return (
    <div className="w-full">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-3">
        <div className="flex flex-wrap items-center gap-5 text-xs font-mono text-slate-600">
          {seriesKeys.map((key) => (
            <span key={key} className="inline-flex items-center gap-2">
              <span
                className="inline-block w-4 h-0.5"
                style={{
                  backgroundColor: SERIES_COLORS[key] || "#334155",
                  borderTop: key === "persistence" ? "2px dashed #64748B" : undefined,
                }}
              />
              <span>{key}</span>
            </span>
          ))}
          {typeof powerCapLimit === "number" && Number.isFinite(powerCapLimit) && (
            <span className="inline-flex items-center gap-2">
              <span className="inline-block w-4 border-t-2 border-dashed" style={{ borderColor: POWER_CAP_COLOR }} />
              <span>Power cap ({powerCapLimit})</span>
            </span>
          )}
          {typeof coolingThreshold === "number" && Number.isFinite(coolingThreshold) && (
            <span className="inline-flex items-center gap-2">
              <span className="inline-block w-4 border-t-2 border-dashed" style={{ borderColor: COOLING_THRESHOLD_COLOR }} />
              <span>Cooling threshold ({coolingThreshold})</span>
            </span>
          )}
        </div>
        <span className="text-xs font-mono text-slate-500">
          {unitLabel ? `Unit: ${unitLabel}` : "Unit: unverified"} · {rows.length} chronological steps
        </span>
      </div>

      <div className="relative border border-slate-200 bg-white rounded-md p-2 overflow-hidden">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto select-none cursor-crosshair"
          onMouseLeave={() => setHoverIdx(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * width - padLeft;
            const frac = Math.max(0, Math.min(1, relX / innerW));
            setHoverIdx(Math.round(frac * (rows.length - 1)));
          }}
        >
          {yTicks.map((val, idx) => {
            const y = toY(val);
            return (
              <g key={idx}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={width - padRight}
                  y2={y}
                  stroke="#E2E8F0"
                  strokeWidth="1"
                />
                <text
                  x={padLeft - 8}
                  y={y + 4}
                  textAnchor="end"
                  className="fill-slate-500 text-[10px] font-mono tabular-nums"
                >
                  {val.toFixed(2)}
                </text>
              </g>
            );
          })}

          {paths.map(({ key, d }) => (
            <path
              key={key}
              d={d}
              fill="none"
              stroke={SERIES_COLORS[key] || "#334155"}
              strokeWidth={key === "actual" ? 2 : 1.6}
              strokeDasharray={key === "persistence" ? "4 3" : undefined}
            />
          ))}

          {typeof powerCapLimit === "number" && Number.isFinite(powerCapLimit) && (
            <g>
              <line
                x1={padLeft}
                y1={toY(powerCapLimit)}
                x2={width - padRight}
                y2={toY(powerCapLimit)}
                stroke={POWER_CAP_COLOR}
                strokeWidth="1.5"
                strokeDasharray="7 4"
              />
              <text
                x={width - padRight - 4}
                y={toY(powerCapLimit) - 4}
                textAnchor="end"
                fill={POWER_CAP_COLOR}
                className="text-[10px] font-mono"
              >
                Power cap
              </text>
            </g>
          )}
          {typeof coolingThreshold === "number" && Number.isFinite(coolingThreshold) && (
            <g>
              <line
                x1={padLeft}
                y1={toY(coolingThreshold)}
                x2={width - padRight}
                y2={toY(coolingThreshold)}
                stroke={COOLING_THRESHOLD_COLOR}
                strokeWidth="1.5"
                strokeDasharray="3 4"
              />
              <text
                x={width - padRight - 4}
                y={toY(coolingThreshold) - 4}
                textAnchor="end"
                fill={COOLING_THRESHOLD_COLOR}
                className="text-[10px] font-mono"
              >
                Cooling threshold
              </text>
            </g>
          )}

          {hoverIdx !== null && (
            <line
              x1={toX(hoverIdx)}
              y1={padTop}
              x2={toX(hoverIdx)}
              y2={height - padBottom}
              stroke="#94A3B8"
              strokeWidth="1"
              strokeDasharray="2 2"
            />
          )}

          <text
            x={padLeft}
            y={height - 10}
            className="fill-slate-500 text-[10px] font-mono"
          >
            {String(rows[0]?.timestamp || "")}
          </text>
          <text
            x={width - padRight}
            y={height - 10}
            textAnchor="end"
            className="fill-slate-500 text-[10px] font-mono"
          >
            {String(rows[rows.length - 1]?.timestamp || "")}
          </text>
        </svg>

        {typeof powerCapLimit === "number" || typeof coolingThreshold === "number" ? (
          <section className="mt-3 border border-slate-200 rounded-md bg-slate-50 p-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2">
              <h3 className="text-xs font-semibold text-slate-800">
                Breaches in displayed graph preview
              </h3>
              <span className="text-[11px] text-slate-500">
                {breachEvents.length} series readings · counts below cover the full test set
              </span>
            </div>
            {breachEvents.length ? (
              <div className="max-h-48 overflow-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-slate-100 text-slate-600">
                    <tr>
                      <th className="px-2 py-1.5">Timestamp</th>
                      <th className="px-2 py-1.5">Series</th>
                      <th className="px-2 py-1.5 text-right">Value</th>
                      <th className="px-2 py-1.5">Threshold crossed</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 text-slate-700">
                    {breachEvents.map((event, index) => (
                      <tr key={`${event.timestamp}-${event.series}-${index}`}>
                        <td className="px-2 py-1.5 font-mono whitespace-nowrap">{event.timestamp}</td>
                        <td className="px-2 py-1.5">{event.series}</td>
                        <td className="px-2 py-1.5 font-mono text-right tabular-nums">
                          {event.value.toFixed(4)}
                        </td>
                        <td className="px-2 py-1.5">{event.reasons.join("; ")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-xs text-slate-600">
                No threshold breaches appear in the displayed graph preview.
              </p>
            )}
          </section>
        ) : null}

        {activeRow && (
          <div className="mt-2 border-t border-slate-100 pt-2 px-2 flex flex-wrap items-center gap-x-6 gap-y-1 text-xs font-mono tabular-nums text-slate-700">
            <span className="text-slate-500">t = {String(activeRow.timestamp)}</span>
            {seriesKeys.map((k) => (
              <span key={k}>
                <span className="text-slate-500">{k}:</span>{" "}
                <strong className="font-semibold text-slate-900">
                  {Number(activeRow[k]).toFixed(4)}
                </strong>
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
