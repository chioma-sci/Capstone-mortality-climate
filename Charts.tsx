import React, { useState } from 'react';
import type {
  CalibrationBin,
  DatasetSummary,
  FeatureContribution,
  FeatureImportanceItem,
  RocPoint,
} from '../types/ml.ts';

export function RocCurveChart({
  points,
  auc,
  optimalThreshold,
}: {
  points: RocPoint[];
  auc: number;
  optimalThreshold: number;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 440;
  const h = 270;
  const pad = { top: 18, right: 20, bottom: 38, left: 46 };
  const iw = w - pad.left - pad.right;
  const ih = h - pad.top - pad.bottom;

  const toX = (fpr: number) => pad.left + fpr * iw;
  const toY = (tpr: number) => pad.top + (1 - tpr) * ih;

  const pathD = points
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${toX(pt.fpr).toFixed(1)} ${toY(pt.tpr).toFixed(1)}`)
    .join(' ');
  const areaD = `${pathD} L ${toX(1).toFixed(1)} ${toY(0).toFixed(1)} L ${toX(0).toFixed(1)} ${toY(0).toFixed(1)} Z`;

  const optPt = points.reduce(
    (best, pt) =>
      Math.abs(pt.threshold - optimalThreshold) < Math.abs(best.threshold - optimalThreshold)
        ? pt
        : best,
    points[0] || { fpr: 0, tpr: 0, threshold: 0.5 },
  );

  const active = hoverIdx !== null ? points[hoverIdx] : null;

  return (
    <div className="relative">
      <div className="mb-2 flex items-baseline justify-between">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-500">
          Receiver Operating Characteristic
        </span>
        <span className="font-mono text-xs tabular-nums text-slate-700">
          AUC {auc.toFixed(4)} · Opt Threshold {optimalThreshold.toFixed(2)}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto select-none">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line
              x1={pad.left}
              y1={toY(t)}
              x2={w - pad.right}
              y2={toY(t)}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <line
              x1={toX(t)}
              y1={pad.top}
              x2={toX(t)}
              y2={h - pad.bottom}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <text
              x={pad.left - 8}
              y={toY(t) + 3}
              textAnchor="end"
              className="fill-slate-400 font-mono text-[10px]"
            >
              {t.toFixed(2)}
            </text>
            <text
              x={toX(t)}
              y={h - pad.bottom + 14}
              textAnchor="middle"
              className="fill-slate-400 font-mono text-[10px]"
            >
              {t.toFixed(2)}
            </text>
          </g>
        ))}

        {/* Diagonal baseline */}
        <line
          x1={toX(0)}
          y1={toY(0)}
          x2={toX(1)}
          y2={toY(1)}
          stroke="#94a3b8"
          strokeDasharray="4 4"
          strokeWidth="1.25"
        />

        {/* ROC Area & Line */}
        <path d={areaD} fill="#0d9488" fillOpacity="0.10" />
        <path d={pathD} fill="none" stroke="#0f766e" strokeWidth="2.25" />

        {/* Optimal operating point */}
        <circle cx={toX(optPt.fpr)} cy={toY(optPt.tpr)} r="4.5" fill="#d97706" stroke="#ffffff" strokeWidth="1.5" />

        {/* Interactive points */}
        {points.map((pt, i) => (
          <circle
            key={`${pt.fpr}-${pt.tpr}-${i}`}
            cx={toX(pt.fpr)}
            cy={toY(pt.tpr)}
            r="6"
            fill="transparent"
            className="cursor-crosshair"
            onMouseEnter={() => setHoverIdx(i)}
            onMouseLeave={() => setHoverIdx(null)}
          />
        ))}

        {active && (
          <g>
            <circle cx={toX(active.fpr)} cy={toY(active.tpr)} r="4.5" fill="#0f766e" stroke="#ffffff" strokeWidth="1.5" />
            <rect
              x={Math.min(w - 155, toX(active.fpr) + 8)}
              y={Math.max(pad.top, toY(active.tpr) - 38)}
              width="145"
              height="34"
              rx="4"
              fill="#0f172a"
            />
            <text
              x={Math.min(w - 147, toX(active.fpr) + 15)}
              y={Math.max(pad.top + 14, toY(active.tpr) - 23)}
              className="fill-white font-mono text-[10px]"
            >
              TPR {active.tpr.toFixed(3)} · FPR {active.fpr.toFixed(3)}
            </text>
            <text
              x={Math.min(w - 147, toX(active.fpr) + 15)}
              y={Math.max(pad.top + 27, toY(active.tpr) - 10)}
              className="fill-slate-300 font-mono text-[10px]"
            >
              Cutoff {active.threshold.toFixed(2)}
            </text>
          </g>
        )}

        <text
          x={pad.left + iw / 2}
          y={h - 6}
          textAnchor="middle"
          className="fill-slate-500 text-[10px] font-medium"
        >
          False Positive Rate (1 − Specificity)
        </text>
        <text
          x={12}
          y={pad.top + ih / 2}
          textAnchor="middle"
          transform={`rotate(-90 12 ${pad.top + ih / 2})`}
          className="fill-slate-500 text-[10px] font-medium"
        >
          True Positive Rate (Recall)
        </text>
      </svg>
    </div>
  );
}

export function CalibrationCurveChart({
  bins,
  brierScore,
}: {
  bins: CalibrationBin[];
  brierScore: number;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 440;
  const h = 270;
  const pad = { top: 18, right: 20, bottom: 38, left: 46 };
  const iw = w - pad.left - pad.right;
  const ih = h - pad.top - pad.bottom;

  const toX = (v: number) => pad.left + v * iw;
  const toY = (v: number) => pad.top + (1 - v) * ih;

  const pathD = bins
    .map(
      (b, i) =>
        `${i === 0 ? 'M' : 'L'} ${toX(b.meanPredicted).toFixed(1)} ${toY(b.observedRate).toFixed(1)}`,
    )
    .join(' ');

  const active = hoverIdx !== null ? bins[hoverIdx] : null;

  return (
    <div className="relative">
      <div className="mb-2 flex items-baseline justify-between">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-500">
          Probability Calibration Reliability
        </span>
        <span className="font-mono text-xs tabular-nums text-slate-700">
          Brier Score {brierScore.toFixed(4)}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto select-none">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line
              x1={pad.left}
              y1={toY(t)}
              x2={w - pad.right}
              y2={toY(t)}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <line
              x1={toX(t)}
              y1={pad.top}
              x2={toX(t)}
              y2={h - pad.bottom}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <text
              x={pad.left - 8}
              y={toY(t) + 3}
              textAnchor="end"
              className="fill-slate-400 font-mono text-[10px]"
            >
              {(t * 100).toFixed(0)}%
            </text>
            <text
              x={toX(t)}
              y={h - pad.bottom + 14}
              textAnchor="middle"
              className="fill-slate-400 font-mono text-[10px]"
            >
              {(t * 100).toFixed(0)}%
            </text>
          </g>
        ))}

        <line
          x1={toX(0)}
          y1={toY(0)}
          x2={toX(1)}
          y2={toY(1)}
          stroke="#94a3b8"
          strokeDasharray="4 4"
          strokeWidth="1.25"
        />

        {bins.length > 0 && <path d={pathD} fill="none" stroke="#2563eb" strokeWidth="2.25" />}

        {bins.map((b, i) => (
          <g key={b.binLabel}>
            <circle
              cx={toX(b.meanPredicted)}
              cy={toY(b.observedRate)}
              r="4.5"
              fill="#2563eb"
              stroke="#ffffff"
              strokeWidth="1.5"
              className="cursor-crosshair"
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx(null)}
            />
          </g>
        ))}

        {active && (
          <g>
            <rect
              x={Math.min(w - 165, Math.max(pad.left, toX(active.meanPredicted) - 70))}
              y={Math.max(pad.top, toY(active.observedRate) - 42)}
              width="160"
              height="34"
              rx="4"
              fill="#0f172a"
            />
            <text
              x={Math.min(w - 157, Math.max(pad.left + 8, toX(active.meanPredicted) - 62))}
              y={Math.max(pad.top + 14, toY(active.observedRate) - 27)}
              className="fill-white font-mono text-[10px]"
            >
              Pred {(active.meanPredicted * 100).toFixed(1)}% · Obs {(active.observedRate * 100).toFixed(1)}%
            </text>
            <text
              x={Math.min(w - 157, Math.max(pad.left + 8, toX(active.meanPredicted) - 62))}
              y={Math.max(pad.top + 27, toY(active.observedRate) - 14)}
              className="fill-slate-300 font-mono text-[10px]"
            >
              Bin {active.binLabel} (n={active.count})
            </text>
          </g>
        )}

        <text
          x={pad.left + iw / 2}
          y={h - 6}
          textAnchor="middle"
          className="fill-slate-500 text-[10px] font-medium"
        >
          Mean Predicted Probability
        </text>
        <text
          x={12}
          y={pad.top + ih / 2}
          textAnchor="middle"
          transform={`rotate(-90 12 ${pad.top + ih / 2})`}
          className="fill-slate-500 text-[10px] font-medium"
        >
          Observed Positive Fraction
        </text>
      </svg>
    </div>
  );
}

const GROUP_COLORS: Record<FeatureImportanceItem['group'], string> = {
  Demographics: '#0f766e',
  'Instant Weather': '#2563eb',
  'Rolling Climate': '#d97706',
  'Spatial & Temporal': '#475569',
  'Satellite & Terrain': '#7c3aed',
};

export function FeatureImportanceChart({
  items,
  limit = 12,
}: {
  items: FeatureImportanceItem[];
  limit?: number;
}) {
  const top = items.slice(0, limit);
  const maxImp = Math.max(0.01, ...top.map((i) => i.importance));
  const activeGroups = Array.from(new Set(top.map((i) => i.group)));

  return (
    <div className="space-y-2.5">
      {top.map((item) => {
        const widthPct = Math.max(2, (item.importance / maxImp) * 100);
        const color = GROUP_COLORS[item.group];
        return (
          <div key={item.feature} className="grid grid-cols-12 items-center gap-3 text-xs">
            <div className="col-span-5 truncate font-medium text-slate-700" title={item.label}>
              {item.label}
            </div>
            <div className="col-span-5 h-2.5 bg-slate-100 overflow-hidden">
              <div
                className="h-full transition-all duration-300"
                style={{ width: `${widthPct}%`, backgroundColor: color }}
              />
            </div>
            <div className="col-span-2 text-right font-mono tabular-nums text-slate-700">
              {(item.importance * 100).toFixed(1)}%
            </div>
          </div>
        );
      })}
      <div className="pt-2 flex flex-wrap gap-4 border-t border-slate-100 text-[11px] text-slate-500">
        {activeGroups.map((grp) => (
          <span key={grp} className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 inline-block" style={{ backgroundColor: GROUP_COLORS[grp] }} />
            {grp}
          </span>
        ))}
      </div>
    </div>
  );
}

export function ContributionChart({ contributions }: { contributions: FeatureContribution[] }) {
  const top = contributions.slice(0, 8);
  const maxAbs = Math.max(0.05, ...top.map((c) => Math.abs(c.contribution)));

  return (
    <div className="space-y-2">
      {top.map((c) => {
        const isPos = c.contribution >= 0;
        const pct = Math.min(100, (Math.abs(c.contribution) / maxAbs) * 100);
        return (
          <div key={c.feature} className="grid grid-cols-12 items-center gap-2 text-xs">
            <div className="col-span-5 truncate text-slate-700" title={`${c.label} (${c.value.toFixed(2)})`}>
              {c.label}
            </div>
            <div className="col-span-2 text-right font-mono tabular-nums text-[11px] text-slate-500">
              {Number.isInteger(c.value) ? c.value : c.value.toFixed(2)}
            </div>
            <div className="col-span-3 flex items-center h-2.5 bg-slate-100">
              <div
                className="h-full"
                style={{
                  width: `${Math.max(4, pct)}%`,
                  backgroundColor: isPos ? '#dc2626' : '#0f766e',
                }}
              />
            </div>
            <div
              className={`col-span-2 text-right font-mono tabular-nums text-[11px] font-medium ${
                isPos ? 'text-red-700' : 'text-teal-700'
              }`}
            >
              {isPos ? '+' : ''}
              {c.contribution.toFixed(3)}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function AgeRiskChart({ data }: { data: DatasetSummary['ageDistribution'] }) {
  const maxTotal = Math.max(1, ...data.map((d) => d.total));
  return (
    <div className="space-y-3">
      {data.map((d) => {
        const posW = (d.positive / maxTotal) * 100;
        const negW = (d.negative / maxTotal) * 100;
        return (
          <div key={d.bucket} className="space-y-1">
            <div className="flex items-baseline justify-between text-xs">
              <span className="font-medium text-slate-800">{d.bucket}</span>
              <span className="font-mono tabular-nums text-slate-600">
                {(d.rate * 100).toFixed(1)}% climate-sensitive · {d.positive}/{d.total} records
              </span>
            </div>
            <div className="h-3 w-full bg-slate-100 flex overflow-hidden">
              <div
                className="h-full bg-red-600"
                style={{ width: `${posW}%` }}
                title={`Climate-sensitive: ${d.positive}`}
              />
              <div
                className="h-full bg-slate-400"
                style={{ width: `${negW}%` }}
                title={`Non-climate-sensitive: ${d.negative}`}
              />
            </div>
          </div>
        );
      })}
      <div className="pt-2 flex gap-5 border-t border-slate-100 text-[11px] text-slate-500">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 bg-red-600 inline-block" /> Climate-Sensitive (1)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 bg-slate-400 inline-block" /> Non-Climate-Sensitive (0)
        </span>
      </div>
    </div>
  );
}

export function SeasonalityChart({ data }: { data: DatasetSummary['monthlySeasonality'] }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 560;
  const h = 235;
  const pad = { top: 20, right: 44, bottom: 32, left: 42 };
  const iw = w - pad.left - pad.right;
  const ih = h - pad.top - pad.bottom;

  const maxPrecip = Math.max(3, ...data.map((d) => d.meanPrecip));
  const minTemp = 20;
  const maxTemp = 25;

  const barW = iw / data.length;
  const tempPath = data
    .map((d, i) => {
      const x = pad.left + i * barW + barW / 2;
      const y = pad.top + (1 - (d.meanTemp - minTemp) / (maxTemp - minTemp)) * ih;
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');

  const ratePath = data
    .map((d, i) => {
      const x = pad.left + i * barW + barW / 2;
      const y = pad.top + (1 - d.positiveRate) * ih;
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');

  const active = hoverIdx !== null ? data[hoverIdx] : null;

  return (
    <div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto select-none">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y = pad.top + (1 - t) * ih;
          return (
            <g key={t}>
              <line x1={pad.left} y1={y} x2={w - pad.right} y2={y} stroke="#e2e8f0" strokeWidth="1" />
              <text x={pad.left - 6} y={y + 3} textAnchor="end" className="fill-slate-400 font-mono text-[10px]">
                {(t * 100).toFixed(0)}%
              </text>
              <text x={w - pad.right + 6} y={y + 3} textAnchor="start" className="fill-blue-600 font-mono text-[10px]">
                {(t * maxPrecip).toFixed(1)}
              </text>
            </g>
          );
        })}

        {data.map((d, i) => {
          const x = pad.left + i * barW + barW * 0.2;
          const bh = (d.meanPrecip / maxPrecip) * ih;
          const y = pad.top + ih - bh;
          return (
            <g key={d.month}>
              <rect
                x={x}
                y={y}
                width={barW * 0.6}
                height={bh}
                fill="#bfdbfe"
                className="cursor-crosshair"
                onMouseEnter={() => setHoverIdx(i)}
                onMouseLeave={() => setHoverIdx(null)}
              />
              <text
                x={pad.left + i * barW + barW / 2}
                y={h - 10}
                textAnchor="middle"
                className="fill-slate-500 font-mono text-[10px]"
              >
                {d.month}
              </text>
            </g>
          );
        })}

        <path d={ratePath} fill="none" stroke="#0f766e" strokeWidth="2" />
        <path d={tempPath} fill="none" stroke="#d97706" strokeWidth="1.75" strokeDasharray="3 3" />

        {data.map((d, i) => {
          const x = pad.left + i * barW + barW / 2;
          const yRate = pad.top + (1 - d.positiveRate) * ih;
          return (
            <circle
              key={`pt-${d.month}`}
              cx={x}
              cy={yRate}
              r={hoverIdx === i ? 4.5 : 3}
              fill="#0f766e"
              stroke="#ffffff"
              strokeWidth="1"
              className="cursor-crosshair"
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx(null)}
            />
          );
        })}
      </svg>

      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 border-t border-slate-100 pt-2">
        <div className="flex flex-wrap gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 bg-blue-200 inline-block" /> Mean Rainfall (mm, right axis)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-3 bg-teal-700 inline-block" /> Climate-Sensitive Rate (left axis)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-3 border-t-2 border-dashed border-amber-600 inline-block" /> Mean Temp (°C)
          </span>
        </div>
        {active && (
          <span className="font-mono tabular-nums text-slate-800">
            {active.month}: {(active.positiveRate * 100).toFixed(1)}% pos · {active.meanTemp.toFixed(1)}°C ·{' '}
            {active.meanPrecip.toFixed(2)} mm · n={active.records}
          </span>
        )}
      </div>
    </div>
  );
}

export function YearlyTrendChart({ data }: { data: DatasetSummary['yearlyTrend'] }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 620;
  const h = 235;
  const pad = { top: 20, right: 44, bottom: 32, left: 42 };
  const iw = w - pad.left - pad.right;
  const ih = h - pad.top - pad.bottom;

  const maxCount = Math.max(50, ...data.map((d) => d.trainCount + d.testCount));
  const barW = iw / Math.max(1, data.length);

  const trainPts = data.filter((d) => d.trainCount > 0);
  const ratePath = data
    .map((d, i) => {
      if (d.trainCount === 0) return null;
      const x = pad.left + i * barW + barW / 2;
      const y = pad.top + (1 - d.positiveRate) * ih;
      return { x, y, idx: i };
    })
    .filter((v): v is { x: number; y: number; idx: number } => v !== null)
    .map((pt, k) => `${k === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`)
    .join(' ');

  const active = hoverIdx !== null ? data[hoverIdx] : null;

  return (
    <div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto select-none">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y = pad.top + (1 - t) * ih;
          return (
            <g key={t}>
              <line x1={pad.left} y1={y} x2={w - pad.right} y2={y} stroke="#e2e8f0" strokeWidth="1" />
              <text x={pad.left - 6} y={y + 3} textAnchor="end" className="fill-slate-400 font-mono text-[10px]">
                {Math.round(t * maxCount)}
              </text>
              <text x={w - pad.right + 6} y={y + 3} textAnchor="start" className="fill-amber-700 font-mono text-[10px]">
                {(t * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}

        {data.map((d, i) => {
          const x = pad.left + i * barW + barW * 0.18;
          const bw = barW * 0.64;
          const trH = (d.trainCount / maxCount) * ih;
          const teH = (d.testCount / maxCount) * ih;
          const trY = pad.top + ih - trH;
          const teY = trY - teH;
          return (
            <g
              key={d.year}
              className="cursor-crosshair"
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx(null)}
            >
              <rect x={pad.left + i * barW} y={pad.top} width={barW} height={ih} fill="transparent" />
              {trH > 0 && <rect x={x} y={trY} width={bw} height={trH} fill="#0f766e" fillOpacity="0.82" />}
              {teH > 0 && <rect x={x} y={teY} width={bw} height={teH} fill="#dc2626" fillOpacity="0.82" />}
              <text
                x={pad.left + i * barW + barW / 2}
                y={h - 10}
                textAnchor="middle"
                className="fill-slate-500 font-mono text-[9px]"
              >
                {String(d.year).slice(2)}
              </text>
            </g>
          );
        })}

        {trainPts.length > 0 && (
          <path d={ratePath} fill="none" stroke="#d97706" strokeWidth="2" />
        )}

        {data.map((d, i) => {
          if (d.trainCount === 0) return null;
          const x = pad.left + i * barW + barW / 2;
          const y = pad.top + (1 - d.positiveRate) * ih;
          return (
            <circle
              key={`yr-${d.year}`}
              cx={x}
              cy={y}
              r={hoverIdx === i ? 4.5 : 2.8}
              fill="#d97706"
              stroke="#ffffff"
              strokeWidth="1"
              className="cursor-crosshair"
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx(null)}
            />
          );
        })}
      </svg>

      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 border-t border-slate-100 pt-2">
        <div className="flex flex-wrap gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 bg-teal-700 inline-block" /> Train Records (left axis)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 bg-red-600 inline-block" /> Test Records (left axis)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-3 bg-amber-600 inline-block" /> Climate-Sensitive Rate (right axis)
          </span>
        </div>
        {active ? (
          <span className="font-mono tabular-nums text-slate-800">
            {active.year}: Train {active.trainCount} ({(active.positiveRate * 100).toFixed(1)}% pos) · Test{' '}
            {active.testCount} · {active.meanTemp.toFixed(1)}°C
          </span>
        ) : (
          <span className="text-slate-400">2007–2022 surveillance volume &amp; positive rate shift</span>
        )}
      </div>
    </div>
  );
}

export function UgandaSpatialMap({ points }: { points: DatasetSummary['spatialPoints'] }) {
  const [hoverLoc, setHoverLoc] = useState<DatasetSummary['spatialPoints'][number] | null>(null);
  const w = 560;
  const h = 265;
  const pad = { top: 20, right: 20, bottom: 32, left: 52 };
  const iw = w - pad.left - pad.right;
  const ih = h - pad.top - pad.bottom;

  // Full bounding domain covering Mitooma (-0.59S, 30.06E) through Kalangala, Sembabule, Kikuube, Iganga & Mbale (1.19N, 34.23E)
  const minLon = 29.8;
  const maxLon = 34.5;
  const minLat = -0.75;
  const maxLat = 1.35;

  const toX = (lon: number) => pad.left + ((lon - minLon) / (maxLon - minLon)) * iw;
  const toY = (lat: number) => pad.top + (1 - (lat - minLat) / (maxLat - minLat)) * ih;

  const trainOnlyCount = points.filter((p) => p.dataset === 'Train').length;
  const testOnlyCount = points.filter((p) => p.dataset === 'Test').length;
  const overlapCount = points.filter((p) => p.dataset === 'Both').length;

  return (
    <div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto bg-slate-50/70 border border-slate-200 select-none">
        {[30, 31, 32, 33, 34].map((lon) => (
          <g key={lon}>
            <line x1={toX(lon)} y1={pad.top} x2={toX(lon)} y2={h - pad.bottom} stroke="#e2e8f0" />
            <text x={toX(lon)} y={h - 10} textAnchor="middle" className="fill-slate-400 font-mono text-[10px]">
              {lon}°E
            </text>
          </g>
        ))}
        {[-0.5, 0.0, 0.5, 1.0].map((lat) => (
          <g key={lat}>
            <line
              x1={pad.left}
              y1={toY(lat)}
              x2={w - pad.right}
              y2={toY(lat)}
              stroke={lat === 0 ? '#cbd5e1' : '#e2e8f0'}
              strokeDasharray={lat === 0 ? '4 3' : undefined}
            />
            <text x={pad.left - 6} y={toY(lat) + 3} textAnchor="end" className="fill-slate-400 font-mono text-[10px]">
              {lat === 0 ? '0.0° Eq' : `${Math.abs(lat).toFixed(1)}°${lat < 0 ? 'S' : 'N'}`}
            </text>
          </g>
        ))}

        {/* Busoga Core Cluster Box (Iganga / Mayuge / Bugweri) */}
        <rect
          x={toX(33.25)}
          y={toY(0.82)}
          width={toX(33.85) - toX(33.25)}
          height={toY(0.35) - toY(0.82)}
          fill="none"
          stroke="#94a3b8"
          strokeDasharray="3 3"
        />
        <text x={toX(33.1)} y={toY(0.87)} className="fill-slate-500 font-mono text-[9px]">
          Busoga Cluster (Iganga / Mayuge / Bugweri)
        </text>

        {/* Regional annotations for key out-of-basin Test sites */}
        <text x={toX(30.06) + 8} y={toY(-0.59) + 3} className="fill-slate-500 font-mono text-[8.5px]">
          Mitooma
        </text>
        <text x={toX(31.06) + 9} y={toY(0.20) + 3} className="fill-slate-500 font-mono text-[8.5px]">
          Sembabule
        </text>
        <text x={toX(32.30) + 9} y={toY(-0.39) + 3} className="fill-slate-500 font-mono text-[8.5px]">
          Kalangala
        </text>

        {points.map((pt) => {
          const r = Math.min(10.5, Math.max(3.5, Math.sqrt(pt.count) * 0.52));
          const fill =
            pt.dataset === 'Train' ? '#0f766e' : pt.dataset === 'Test' ? '#dc2626' : '#d97706';
          return (
            <circle
              key={pt.location}
              cx={toX(pt.longitude)}
              cy={toY(pt.latitude)}
              r={hoverLoc?.location === pt.location ? r + 2 : r}
              fill={fill}
              fillOpacity={0.76}
              stroke="#ffffff"
              strokeWidth="1"
              className="cursor-crosshair"
              onMouseEnter={() => setHoverLoc(pt)}
              onMouseLeave={() => setHoverLoc(null)}
            />
          );
        })}
      </svg>

      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
        <div className="flex gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-teal-700 inline-block" /> Train Only ({trainOnlyCount})
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-red-600 inline-block" /> Test Unseen ({testOnlyCount})
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-amber-600 inline-block" /> Overlap ({overlapCount})
          </span>
        </div>
        {hoverLoc ? (
          <span className="font-mono tabular-nums text-slate-800">
            {hoverLoc.location} · {Math.abs(hoverLoc.latitude).toFixed(3)}°
            {hoverLoc.latitude < 0 ? 'S' : 'N'}, {hoverLoc.longitude.toFixed(3)}°E · Tr:{hoverLoc.trainCount} / Te:
            {hoverLoc.testCount}
            {hoverLoc.positiveRate !== null
              ? ` · ${(hoverLoc.positiveRate * 100).toFixed(1)}% pos`
              : ' · Test Unlabeled'}
          </span>
        ) : (
          <span className="text-slate-400">
            All {points.length} surveillance locations (0.59°S–1.19°N, 30.06°E–34.23°E)
          </span>
        )}
      </div>
    </div>
  );
}
