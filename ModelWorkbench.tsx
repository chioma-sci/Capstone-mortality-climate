import React, { useState } from 'react';
import { Sliders, Play, Layers, CheckSquare, Square } from 'lucide-react';
import type {
  ModelAlgorithm,
  TrainConfig,
  TrainResponse,
  ValidationStrategy,
} from '../types/ml.ts';
import {
  CalibrationCurveChart,
  FeatureImportanceChart,
  RocCurveChart,
} from './Charts.tsx';

interface ModelWorkbenchProps {
  trainResult: TrainResponse;
  config: TrainConfig;
  isTraining: boolean;
  onChangeConfig: (next: TrainConfig) => void;
  onRetrain: (cfg: TrainConfig) => void;
}

export function ModelWorkbench({
  trainResult,
  config,
  isTraining,
  onChangeConfig,
  onRetrain,
}: ModelWorkbenchProps) {
  const [curveTab, setCurveTab] = useState<'roc' | 'calibration'>('roc');
  const { metrics, comparison, featureImportances, testSummary } = trainResult;
  const cm = metrics.confusionMatrix;

  const toggleFeature = (key: keyof TrainConfig['features']) => {
    const nextFeatures = { ...config.features, [key]: !config.features[key] };
    if (
      !nextFeatures.demographics &&
      !nextFeatures.instantWeather &&
      !nextFeatures.rollingClimate &&
      !nextFeatures.spatialTemporal
    ) {
      return; // Prevent empty feature matrix
    }
    onChangeConfig({ ...config, features: nextFeatures });
  };

  const kpis = [
    {
      label: 'Cross-Validated ROC-AUC',
      value: metrics.rocAuc.toFixed(4),
      sub: `PR-AUC ${metrics.prAuc.toFixed(4)}`,
      tone: 'text-teal-700',
    },
    {
      label: 'F1 Score (Climate-Sensitive)',
      value: `${(metrics.f1 * 100).toFixed(1)}%`,
      sub: `Precision ${(metrics.precision * 100).toFixed(1)}% · Recall ${(metrics.recall * 100).toFixed(1)}%`,
      tone: 'text-slate-900',
    },
    {
      label: 'Validation Accuracy',
      value: `${(metrics.accuracy * 100).toFixed(1)}%`,
      sub: `Specificity ${(metrics.specificity * 100).toFixed(1)}% · LogLoss ${metrics.logLoss.toFixed(4)}`,
      tone: 'text-slate-900',
    },
    {
      label: 'Scored Test Cohort',
      value: `${testSummary.predictedPositive} / ${testSummary.totalRecords}`,
      sub: `${(testSummary.predictedPositiveRate * 100).toFixed(1)}% flagged positive · Mean p=${testSummary.meanProbability.toFixed(3)}`,
      tone: 'text-amber-700',
    },
  ];

  return (
    <div className="space-y-6">
      {/* KPI Metric Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {kpis.map((kpi) => (
          <div key={kpi.label} className="bg-white border border-slate-200 p-4">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              {kpi.label}
            </div>
            <div className={`mt-1.5 text-2xl font-display font-bold font-mono tabular-nums ${kpi.tone}`}>
              {kpi.value}
            </div>
            <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">{kpi.sub}</div>
          </div>
        ))}
      </div>

      {/* Main Split Console: Left Hyperparameter & Feature Controls | Right Evaluation & Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Control Column */}
        <div className="lg:col-span-4 bg-white border border-slate-200 p-5 space-y-5">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <div className="flex items-center gap-2">
              <Sliders className="w-4 h-4 text-teal-700" />
              <h2 className="font-display text-sm font-semibold text-slate-900">
                Pipeline Configuration
              </h2>
            </div>
            <span className="font-mono text-[11px] tabular-nums text-slate-500">
              {trainResult.activeFeatureCount} active features
            </span>
          </div>

          {/* Algorithm */}
          <div className="space-y-1.5">
            <label className="block text-xs font-medium text-slate-700">Model Architecture</label>
            <div className="grid grid-cols-1 gap-1.5">
              {(
                [
                  ['gbdt', 'Gradient Boosted Trees (Newton GBDT)'],
                  ['random_forest', 'Random Forest (Bootstrap CART)'],
                  ['logistic_regression', 'L2-Regularized Logistic Regression'],
                ] as Array<[ModelAlgorithm, string]>
              ).map(([id, title]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => onChangeConfig({ ...config, algorithm: id })}
                  className={`text-left px-3 py-2 text-xs border transition-colors ${
                    config.algorithm === id
                      ? 'border-teal-700 bg-teal-50/70 text-teal-900 font-semibold'
                      : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  {title}
                </button>
              ))}
            </div>
          </div>

          {/* Validation Strategy */}
          <div className="space-y-1.5">
            <label className="block text-xs font-medium text-slate-700">
              Cross-Validation Split
            </label>
            <select
              value={config.validation}
              onChange={(e) =>
                onChangeConfig({ ...config, validation: e.target.value as ValidationStrategy })
              }
              className="w-full px-3 py-2 text-xs bg-white border border-slate-200 text-slate-800 focus:outline-none focus:border-teal-700"
            >
              <option value="stratified_5fold">Stratified 5-Fold CV (Balanced Records)</option>
              <option value="location_grouped_5fold">
                Location-Grouped 5-Fold CV (Unseen Villages)
              </option>
              <option value="temporal_holdout">Temporal Holdout (Train &lt;2020, Val ≥2020)</option>
            </select>
            <p className="text-[11px] text-slate-500 leading-relaxed">
              Location-Grouped CV tests spatial generalization because 10 of 11 Test locations do not appear in Train.
            </p>
          </div>

          {/* Hyperparameters */}
          <div className="space-y-3 pt-1 border-t border-slate-100">
            <div className="flex justify-between text-xs">
              <span className="text-slate-600">Decision Threshold</span>
              <span className="font-mono tabular-nums font-medium text-slate-900">
                {config.threshold.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min="0.20"
              max="0.80"
              step="0.02"
              value={config.threshold}
              onChange={(e) =>
                onChangeConfig({ ...config, threshold: Number.parseFloat(e.target.value) })
              }
              className="w-full accent-teal-700"
            />

            {config.algorithm !== 'logistic_regression' && (
              <>
                <div className="flex justify-between text-xs">
                  <span className="text-slate-600">Estimators (Trees)</span>
                  <span className="font-mono tabular-nums font-medium text-slate-900">
                    {config.nEstimators}
                  </span>
                </div>
                <input
                  type="range"
                  min="20"
                  max="120"
                  step="10"
                  value={config.nEstimators}
                  onChange={(e) =>
                    onChangeConfig({ ...config, nEstimators: Number.parseInt(e.target.value, 10) })
                  }
                  className="w-full accent-teal-700"
                />

                <div className="flex justify-between text-xs">
                  <span className="text-slate-600">Max Tree Depth</span>
                  <span className="font-mono tabular-nums font-medium text-slate-900">
                    {config.maxDepth}
                  </span>
                </div>
                <input
                  type="range"
                  min="2"
                  max="5"
                  step="1"
                  value={config.maxDepth}
                  onChange={(e) =>
                    onChangeConfig({ ...config, maxDepth: Number.parseInt(e.target.value, 10) })
                  }
                  className="w-full accent-teal-700"
                />
              </>
            )}

            {config.algorithm === 'gbdt' && (
              <>
                <div className="flex justify-between text-xs">
                  <span className="text-slate-600">Learning Rate</span>
                  <span className="font-mono tabular-nums font-medium text-slate-900">
                    {config.learningRate.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min="0.03"
                  max="0.25"
                  step="0.01"
                  value={config.learningRate}
                  onChange={(e) =>
                    onChangeConfig({ ...config, learningRate: Number.parseFloat(e.target.value) })
                  }
                  className="w-full accent-teal-700"
                />
              </>
            )}

            <div className="flex justify-between text-xs">
              <span className="text-slate-600">L2 Regularization</span>
              <span className="font-mono tabular-nums font-medium text-slate-900">
                {config.l2Regularization.toFixed(1)}
              </span>
            </div>
            <input
              type="range"
              min="0.5"
              max="10.0"
              step="0.5"
              value={config.l2Regularization}
              onChange={(e) =>
                onChangeConfig({
                  ...config,
                  l2Regularization: Number.parseFloat(e.target.value),
                })
              }
              className="w-full accent-teal-700"
            />
          </div>

          {/* Feature Ablation Toggles */}
          <div className="space-y-2 pt-2 border-t border-slate-100">
            <div className="flex items-center gap-1.5 text-xs font-medium text-slate-700">
              <Layers className="w-3.5 h-3.5 text-slate-500" />
              Feature Engineering Groups
            </div>
            {(
              [
                ['demographics', 'Demographics (Age, Infant/Elderly, Zone, Gender)'],
                ['instantWeather', 'Instantaneous Weather (Temp, Diurnal Range, Precip)'],
                ['rollingClimate', 'Rolling 7d/30d/90d CHIRPS & ERA5 Windows'],
                ['spatialTemporal', 'Geospatial & Ugandan Seasonality'],
              ] as Array<[keyof TrainConfig['features'], string]>
            ).map(([k, label]) => {
              const active = config.features[k];
              return (
                <button
                  key={k}
                  type="button"
                  onClick={() => toggleFeature(k)}
                  className="w-full flex items-start gap-2 text-left text-xs py-1 text-slate-700 hover:text-slate-950"
                >
                  {active ? (
                    <CheckSquare className="w-4 h-4 text-teal-700 shrink-0 mt-0.5" />
                  ) : (
                    <Square className="w-4 h-4 text-slate-300 shrink-0 mt-0.5" />
                  )}
                  <span>{label}</span>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            disabled={isTraining}
            onClick={() => onRetrain(config)}
            className="w-full flex items-center justify-center gap-2 py-2.5 px-4 bg-slate-900 hover:bg-slate-800 disabled:bg-slate-400 text-white text-xs font-semibold transition-colors cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" />
            {isTraining ? 'Training & Validating Ensemble...' : 'Retrain & Score Test Set'}
          </button>
          <div className="text-[11px] font-mono tabular-nums text-slate-400 text-center">
            Last run: {trainResult.trainTimeMs} ms · {trainResult.sampleCount} train rows
          </div>
        </div>

        {/* Right Diagnostics & Benchmark Column */}
        <div className="lg:col-span-8 space-y-6">
          {/* Curves + Confusion Matrix */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
            <div className="xl:col-span-7 bg-white border border-slate-200 p-5">
              <div className="flex items-center justify-between border-b border-slate-100 pb-3 mb-4">
                <h3 className="font-display text-sm font-semibold text-slate-900">
                  Discrimination & Calibration
                </h3>
                <div className="flex border border-slate-200 text-xs">
                  <button
                    type="button"
                    onClick={() => setCurveTab('roc')}
                    className={`px-2.5 py-1 font-medium ${
                      curveTab === 'roc'
                        ? 'bg-slate-900 text-white'
                        : 'bg-white text-slate-600 hover:bg-slate-50'
                    }`}
                  >
                    ROC Curve
                  </button>
                  <button
                    type="button"
                    onClick={() => setCurveTab('calibration')}
                    className={`px-2.5 py-1 font-medium ${
                      curveTab === 'calibration'
                        ? 'bg-slate-900 text-white'
                        : 'bg-white text-slate-600 hover:bg-slate-50'
                    }`}
                  >
                    Calibration
                  </button>
                </div>
              </div>
              {curveTab === 'roc' ? (
                <RocCurveChart
                  points={metrics.rocCurve}
                  auc={metrics.rocAuc}
                  optimalThreshold={metrics.optimalThreshold}
                />
              ) : (
                <CalibrationCurveChart
                  bins={metrics.calibrationCurve}
                  brierScore={metrics.brierScore}
                />
              )}
            </div>

            <div className="xl:col-span-5 bg-white border border-slate-200 p-5 flex flex-col justify-between">
              <div>
                <h3 className="font-display text-sm font-semibold text-slate-900 border-b border-slate-100 pb-3 mb-4">
                  Out-of-Fold Confusion Matrix
                </h3>
                <div className="grid grid-cols-2 gap-2 text-center">
                  <div className="border border-slate-200 bg-emerald-50/60 p-3">
                    <div className="text-[11px] uppercase tracking-wider text-slate-500">
                      True Negative (0→0)
                    </div>
                    <div className="mt-1 font-mono text-xl font-bold tabular-nums text-emerald-800">
                      {cm.tn}
                    </div>
                  </div>
                  <div className="border border-slate-200 bg-amber-50/60 p-3">
                    <div className="text-[11px] uppercase tracking-wider text-slate-500">
                      False Positive (0→1)
                    </div>
                    <div className="mt-1 font-mono text-xl font-bold tabular-nums text-amber-800">
                      {cm.fp}
                    </div>
                  </div>
                  <div className="border border-slate-200 bg-rose-50/60 p-3">
                    <div className="text-[11px] uppercase tracking-wider text-slate-500">
                      False Negative (1→0)
                    </div>
                    <div className="mt-1 font-mono text-xl font-bold tabular-nums text-rose-800">
                      {cm.fn}
                    </div>
                  </div>
                  <div className="border border-slate-200 bg-teal-50/70 p-3">
                    <div className="text-[11px] uppercase tracking-wider text-slate-500">
                      True Positive (1→1)
                    </div>
                    <div className="mt-1 font-mono text-xl font-bold tabular-nums text-teal-900">
                      {cm.tp}
                    </div>
                  </div>
                </div>
              </div>

              <div className="mt-4 pt-3 border-t border-slate-100 space-y-1.5 text-xs">
                <div className="flex justify-between">
                  <span className="text-slate-500">Test High Risk (p ≥ 0.70)</span>
                  <span className="font-mono tabular-nums font-medium text-red-700">
                    {testSummary.highRiskCount} records
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Test Moderate Risk (0.40–0.69)</span>
                  <span className="font-mono tabular-nums font-medium text-amber-700">
                    {testSummary.moderateRiskCount} records
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Test Low Risk (p &lt; 0.40)</span>
                  <span className="font-mono tabular-nums font-medium text-teal-700">
                    {testSummary.lowRiskCount} records
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* Algorithm Comparison Table */}
          <div className="bg-white border border-slate-200 p-5">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3 mb-3">
              <h3 className="font-display text-sm font-semibold text-slate-900">
                Cross-Model Benchmark (Identical CV Folds)
              </h3>
              <span className="text-xs text-slate-500">
                Split: {config.validation.replaceAll('_', ' ')}
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 uppercase tracking-wider text-[11px]">
                    <th className="py-2 text-left font-medium">Algorithm</th>
                    <th className="py-2 text-right font-medium">ROC-AUC</th>
                    <th className="py-2 text-right font-medium">PR-AUC</th>
                    <th className="py-2 text-right font-medium">F1 Score</th>
                    <th className="py-2 text-right font-medium">Accuracy</th>
                    <th className="py-2 text-right font-medium">Log Loss</th>
                    <th className="py-2 text-right font-medium">CV Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {comparison.map((row) => {
                    const isSelected = row.algorithm === config.algorithm;
                    return (
                      <tr
                        key={row.algorithm}
                        className={isSelected ? 'bg-teal-50/40 font-semibold' : 'hover:bg-slate-50'}
                      >
                        <td className="py-2.5 text-slate-900">
                          {isSelected ? `● ${row.name}` : row.name}
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-slate-900">
                          {row.rocAuc.toFixed(4)}
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-slate-700">
                          {row.prAuc.toFixed(4)}
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-slate-700">
                          {(row.f1 * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-slate-700">
                          {(row.accuracy * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-slate-700">
                          {row.logLoss.toFixed(4)}
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-slate-500">
                          {row.trainTimeMs} ms
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Feature Importances */}
          <div className="bg-white border border-slate-200 p-5">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3 mb-4">
              <h3 className="font-display text-sm font-semibold text-slate-900">
                Top Predictive Feature Importances (Gain / Weight Share)
              </h3>
              <span className="text-xs font-mono text-slate-500">
                Top 12 of {featureImportances.length}
              </span>
            </div>
            <FeatureImportanceChart items={featureImportances} limit={12} />
          </div>
        </div>
      </div>
    </div>
  );
}
