import React, { useEffect, useState } from 'react';
import { Search, Sparkles, Activity, ChevronLeft, ChevronRight } from 'lucide-react';
import type {
  DatasetSummary,
  SinglePredictInput,
  SinglePredictResult,
  TestPredictionRecord,
} from '../types/ml.ts';
import { ContributionChart } from './Charts.tsx';

interface PredictionLabProps {
  summary: DatasetSummary;
  modelVersionKey: string;
  onAskAiAboutRecord: (record: TestPredictionRecord) => void;
}

export function PredictionLab({ summary, modelVersionKey, onAskAiAboutRecord }: PredictionLabProps) {
  const [search, setSearch] = useState('');
  const [riskFilter, setRiskFilter] = useState('All');
  const [zoneFilter, setZoneFilter] = useState('All');
  const [page, setPage] = useState(1);
  const [sortBy, setSortBy] = useState<'probability' | 'age' | 'deathdate' | 'avg_temperature'>(
    'probability',
  );
  const [sortDir, setSortDir] = useState<'desc' | 'asc'>('desc');
  const [rows, setRows] = useState<TestPredictionRecord[]>([]);
  const [totalRows, setTotalRows] = useState(0);
  const [totalPages, setTotalPages] = useState(1);
  const [loadingTable, setLoadingTable] = useState(false);
  const [selectedRecord, setSelectedRecord] = useState<TestPredictionRecord | null>(null);

  // What-If Simulator State
  const defaultSite = summary.testLocations[0];
  const [selectedSite, setSelectedSite] = useState(defaultSite?.location || 'Buseyi, Iganga, Uganda');
  const [simInput, setSimInput] = useState<SinglePredictInput>({
    age: 2,
    zone: (defaultSite?.zone as 'Rural' | 'Peri_urban') || 'Rural',
    gender: 'Female',
    deathdate: '2019-04-15',
    avg_temperature: 23.4,
    max_temperature: 28.6,
    min_temperature: 18.8,
    precipitation: 4.5,
    latitude: defaultSite?.latitude ?? 0.6167,
    longitude: defaultSite?.longitude ?? 33.5,
    ndvi_30d: 0.55,
    ndvi_90d: 0.55,
    elevation: 1140,
    slope: 1.8,
  });
  const [simResult, setSimResult] = useState<SinglePredictResult | null>(null);
  const [simLoading, setSimLoading] = useState(false);

  const activeSupCols = new Set(summary.supplementalStatus.activeColumns);

  useEffect(() => {
    let cancelled = false;
    async function fetchPredictions() {
      setLoadingTable(true);
      try {
        const params = new URLSearchParams({
          search,
          risk: riskFilter,
          zone: zoneFilter,
          page: String(page),
          pageSize: '15',
          sortBy,
          sortDir,
        });
        const res = await fetch(`/api/ml/test-predictions?${params.toString()}`);
        if (!res.ok) return;
        const data = await res.json();
        if (!cancelled) {
          setRows(data.items || []);
          setTotalRows(data.total || 0);
          setTotalPages(data.totalPages || 1);
          if (data.items?.length > 0 && !selectedRecord) {
            setSelectedRecord(data.items[0]);
          }
        }
      } finally {
        if (!cancelled) setLoadingTable(false);
      }
    }
    fetchPredictions();
    return () => {
      cancelled = true;
    };
  }, [search, riskFilter, zoneFilter, page, sortBy, sortDir, modelVersionKey]);

  const runSimulation = async (input: SinglePredictInput) => {
    setSimLoading(true);
    try {
      const res = await fetch('/api/ml/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(input),
      });
      if (res.ok) {
        const data = (await res.json()) as SinglePredictResult;
        setSimResult(data);
      }
    } finally {
      setSimLoading(false);
    }
  };

  useEffect(() => {
    runSimulation(simInput);
  }, [modelVersionKey]);

  const toggleSort = (col: typeof sortBy) => {
    if (sortBy === col) setSortDir((d) => (d === 'desc' ? 'asc' : 'desc'));
    else {
      setSortBy(col);
      setSortDir('desc');
    }
    setPage(1);
  };

  const renderRiskText = (tier: TestPredictionRecord['riskTier']) => {
    if (tier === 'High') return <span className="font-medium text-red-700">● High</span>;
    if (tier === 'Moderate') return <span className="font-medium text-amber-700">▲ Moderate</span>;
    return <span className="font-medium text-teal-700">○ Low</span>;
  };

  return (
    <div className="space-y-6">
      {/* Top Interactive What-If Simulator */}
      <div className="bg-white border border-slate-200 p-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-100 pb-3 mb-4">
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-teal-700" />
            <h2 className="font-display text-sm font-semibold text-slate-900">
              Interactive Risk Simulator &amp; Local Feature Attribution
            </h2>
          </div>
          <span className="text-xs text-slate-500">
            Adjust patient demographics &amp; meteorological inputs to compute real-time inference + 7d/30d/90d climate windows
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Simulator Controls */}
          <div className="lg:col-span-6 space-y-3 text-xs">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-slate-600 mb-1">Test Site Preset (11 Districts/Villages)</label>
                <select
                  value={selectedSite}
                  onChange={(e) => {
                    const loc = e.target.value;
                    setSelectedSite(loc);
                    const found = summary.testLocations.find((s) => s.location === loc);
                    if (found) {
                      setSimInput({
                        ...simInput,
                        latitude: Number(found.latitude.toFixed(4)),
                        longitude: Number(found.longitude.toFixed(4)),
                        zone: found.zone === 'Peri_urban' ? 'Peri_urban' : 'Rural',
                      });
                    }
                  }}
                  className="w-full px-2.5 py-1.5 border border-slate-200 bg-white text-slate-800"
                >
                  {summary.testLocations.map((site) => (
                    <option key={site.location} value={site.location}>
                      {site.location} ({site.count} test)
                    </option>
                  ))}
                </select>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-slate-600 mb-1">Latitude</label>
                  <input
                    type="number"
                    step="0.01"
                    value={simInput.latitude}
                    onChange={(e) =>
                      setSimInput({ ...simInput, latitude: Number(e.target.value) || 0 })
                    }
                    className="w-full px-2.5 py-1.5 border border-slate-200 font-mono tabular-nums"
                  />
                </div>
                <div>
                  <label className="block text-slate-600 mb-1">Longitude</label>
                  <input
                    type="number"
                    step="0.01"
                    value={simInput.longitude}
                    onChange={(e) =>
                      setSimInput({ ...simInput, longitude: Number(e.target.value) || 33 })
                    }
                    className="w-full px-2.5 py-1.5 border border-slate-200 font-mono tabular-nums"
                  />
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
              <div>
                <label className="block text-slate-600 mb-1">Age (Years)</label>
                <input
                  type="number"
                  min="0"
                  max="110"
                  step="0.5"
                  value={simInput.age}
                  onChange={(e) =>
                    setSimInput({ ...simInput, age: Math.max(0, Number(e.target.value) || 0) })
                  }
                  className="w-full px-2.5 py-1.5 border border-slate-200 font-mono tabular-nums"
                />
              </div>

              <div>
                <label className="block text-slate-600 mb-1">Zone</label>
                <select
                  value={simInput.zone}
                  onChange={(e) =>
                    setSimInput({ ...simInput, zone: e.target.value as 'Rural' | 'Peri_urban' })
                  }
                  className="w-full px-2.5 py-1.5 border border-slate-200 bg-white"
                >
                  <option value="Rural">Rural</option>
                  <option value="Peri_urban">Peri_urban</option>
                </select>
              </div>

              <div>
                <label className="block text-slate-600 mb-1">Gender</label>
                <select
                  value={simInput.gender}
                  onChange={(e) =>
                    setSimInput({ ...simInput, gender: e.target.value as 'Male' | 'Female' })
                  }
                  className="w-full px-2.5 py-1.5 border border-slate-200 bg-white"
                >
                  <option value="Female">Female</option>
                  <option value="Male">Male</option>
                </select>
              </div>

            <div>
              <label className="block text-slate-600 mb-1">Avg Temp (°C)</label>
              <input
                type="number"
                step="0.2"
                min="15"
                max="32"
                value={simInput.avg_temperature}
                onChange={(e) =>
                  setSimInput({ ...simInput, avg_temperature: Number(e.target.value) || 22 })
                }
                className="w-full px-2.5 py-1.5 border border-slate-200 font-mono tabular-nums"
              />
            </div>

            <div>
              <label className="block text-slate-600 mb-1">Max Temp (°C)</label>
              <input
                type="number"
                step="0.2"
                min="18"
                max="38"
                value={simInput.max_temperature}
                onChange={(e) =>
                  setSimInput({ ...simInput, max_temperature: Number(e.target.value) || 26 })
                }
                className="w-full px-2.5 py-1.5 border border-slate-200 font-mono tabular-nums"
              />
            </div>

            <div>
              <label className="block text-slate-600 mb-1">Min Temp (°C)</label>
              <input
                type="number"
                step="0.2"
                min="12"
                max="26"
                value={simInput.min_temperature}
                onChange={(e) =>
                  setSimInput({ ...simInput, min_temperature: Number(e.target.value) || 18 })
                }
                className="w-full px-2.5 py-1.5 border border-slate-200 font-mono tabular-nums"
              />
            </div>

            <div>
              <label className="block text-slate-600 mb-1">Precipitation (mm)</label>
              <input
                type="number"
                step="0.5"
                min="0"
                max="40"
                value={simInput.precipitation}
                onChange={(e) =>
                  setSimInput({ ...simInput, precipitation: Math.max(0, Number(e.target.value) || 0) })
                }
                className="w-full px-2.5 py-1.5 border border-slate-200 font-mono tabular-nums"
              />
            </div>

            <div>
              <label className="block text-slate-600 mb-1">Date</label>
              <input
                type="date"
                value={simInput.deathdate}
                onChange={(e) => setSimInput({ ...simInput, deathdate: e.target.value })}
                className="w-full px-2.5 py-1.5 border border-slate-200 font-mono tabular-nums"
              />
            </div>

              <div className="flex items-end">
                <button
                  type="button"
                  disabled={simLoading}
                  onClick={() => runSimulation(simInput)}
                  className="w-full py-1.5 px-3 bg-teal-700 hover:bg-teal-800 text-white font-semibold transition-colors cursor-pointer"
                >
                  {simLoading ? 'Scoring...' : 'Score Scenario'}
                </button>
              </div>
            </div>

            {(activeSupCols.has('ndvi_30d') ||
              activeSupCols.has('ndvi_90d') ||
              activeSupCols.has('elevation') ||
              activeSupCols.has('slope')) && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 border-t border-slate-100">
                {activeSupCols.has('ndvi_30d') && (
                  <div>
                    <label className="block text-slate-600 mb-1">NDVI 30d</label>
                    <input
                      type="number"
                      step="0.05"
                      min="-1"
                      max="1"
                      value={simInput.ndvi_30d ?? 0.55}
                      onChange={(e) =>
                        setSimInput({ ...simInput, ndvi_30d: Number(e.target.value) || 0 })
                      }
                      className="w-full px-2 py-1 border border-slate-200 font-mono tabular-nums"
                    />
                  </div>
                )}
                {activeSupCols.has('ndvi_90d') && (
                  <div>
                    <label className="block text-slate-600 mb-1">NDVI 90d</label>
                    <input
                      type="number"
                      step="0.05"
                      min="-1"
                      max="1"
                      value={simInput.ndvi_90d ?? 0.55}
                      onChange={(e) =>
                        setSimInput({ ...simInput, ndvi_90d: Number(e.target.value) || 0 })
                      }
                      className="w-full px-2 py-1 border border-slate-200 font-mono tabular-nums"
                    />
                  </div>
                )}
                {activeSupCols.has('elevation') && (
                  <div>
                    <label className="block text-slate-600 mb-1">Elevation (m)</label>
                    <input
                      type="number"
                      step="10"
                      value={simInput.elevation ?? 1140}
                      onChange={(e) =>
                        setSimInput({ ...simInput, elevation: Number(e.target.value) || 1140 })
                      }
                      className="w-full px-2 py-1 border border-slate-200 font-mono tabular-nums"
                    />
                  </div>
                )}
                {activeSupCols.has('slope') && (
                  <div>
                    <label className="block text-slate-600 mb-1">Slope (deg)</label>
                    <input
                      type="number"
                      step="0.5"
                      value={simInput.slope ?? 1.8}
                      onChange={(e) =>
                        setSimInput({ ...simInput, slope: Number(e.target.value) || 0 })
                      }
                      className="w-full px-2 py-1 border border-slate-200 font-mono tabular-nums"
                    />
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Simulator Output */}
          <div className="lg:col-span-6 border-t lg:border-t-0 lg:border-l border-slate-100 pt-4 lg:pt-0 lg:pl-6">
            {simResult ? (
              <div className="space-y-4">
                <div className="flex items-baseline justify-between">
                  <div>
                    <div className="text-[11px] uppercase tracking-wider text-slate-500">
                      Predicted Climate-Sensitive Probability
                    </div>
                    <div className="mt-1 flex items-baseline gap-3">
                      <span className="text-3xl font-display font-bold font-mono tabular-nums text-slate-900">
                        {(simResult.probability * 100).toFixed(1)}%
                      </span>
                      <span className="text-xs font-mono">
                        {renderRiskText(simResult.riskTier)} · Class {simResult.predictedLabel} (cutoff{' '}
                        {simResult.threshold.toFixed(2)})
                      </span>
                    </div>
                  </div>
                  <div className="text-right text-[11px] font-mono tabular-nums text-slate-500 space-y-0.5">
                    <div>
                      30d Rain: {simResult.engineeredSummary.rain_sum_30d?.toFixed(1)} mm (
                      {simResult.engineeredSummary.rain_days_30d?.toFixed(0)} wet days)
                    </div>
                    <div>
                      30d Tavg: {simResult.engineeredSummary.tavg_30d?.toFixed(1)}°C (
                      {simResult.engineeredSummary.warm_days_30d?.toFixed(0)}d &gt;30°C)
                    </div>
                  </div>
                </div>
                <ContributionChart contributions={simResult.contributions} />
              </div>
            ) : (
              <div className="text-xs text-slate-400">Run scenario to view attribution.</div>
            )}
          </div>
        </div>
      </div>

      {/* Test Set Predictions Grid + Selected Row Inspector */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <div className="xl:col-span-8 bg-white border border-slate-200 p-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-100 pb-3 mb-4">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900">
                Test Set Inference Queue (1,030 Records)
              </h3>
              <p className="text-xs text-slate-500 mt-0.5 font-mono tabular-nums">
                Showing {rows.length} of {totalRows} filtered records
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => {
                    setSearch(e.target.value);
                    setPage(1);
                  }}
                  placeholder="Search ID, location, date..."
                  className="pl-8 pr-2.5 py-1.5 border border-slate-200 w-48 focus:outline-none focus:border-teal-700"
                />
              </div>
              <select
                value={riskFilter}
                onChange={(e) => {
                  setRiskFilter(e.target.value);
                  setPage(1);
                }}
                className="px-2.5 py-1.5 border border-slate-200 bg-white"
              >
                <option value="All">All Risk Tiers</option>
                <option value="High">High Risk</option>
                <option value="Moderate">Moderate Risk</option>
                <option value="Low">Low Risk</option>
              </select>
              <select
                value={zoneFilter}
                onChange={(e) => {
                  setZoneFilter(e.target.value);
                  setPage(1);
                }}
                className="px-2.5 py-1.5 border border-slate-200 bg-white"
              >
                <option value="All">All Zones</option>
                <option value="Rural">Rural</option>
                <option value="Peri_urban">Peri_urban</option>
              </select>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500">
                  <th className="py-2 text-left font-medium">ID</th>
                  <th className="py-2 text-left font-medium">Location · Zone</th>
                  <th
                    className="py-2 text-left font-medium cursor-pointer hover:text-slate-900"
                    onClick={() => toggleSort('deathdate')}
                  >
                    Date
                  </th>
                  <th
                    className="py-2 text-right font-medium cursor-pointer hover:text-slate-900"
                    onClick={() => toggleSort('age')}
                  >
                    Age
                  </th>
                  <th
                    className="py-2 text-right font-medium cursor-pointer hover:text-slate-900"
                    onClick={() => toggleSort('avg_temperature')}
                  >
                    Temp
                  </th>
                  <th
                    className="py-2 text-right font-medium cursor-pointer hover:text-slate-900"
                    onClick={() => toggleSort('probability')}
                  >
                    Prob
                  </th>
                  <th className="py-2 text-right font-medium">Risk Tier</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {loadingTable && rows.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="py-8 text-center text-slate-400">
                      Loading test predictions...
                    </td>
                  </tr>
                ) : rows.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="py-8 text-center text-slate-400">
                      No test records match current filters.
                    </td>
                  </tr>
                ) : (
                  rows.map((r) => {
                    const active = selectedRecord?.ID === r.ID;
                    return (
                      <tr
                        key={r.ID}
                        onClick={() => setSelectedRecord(r)}
                        className={`cursor-pointer transition-colors ${
                          active ? 'bg-teal-50/70' : 'hover:bg-slate-50'
                        }`}
                      >
                        <td className="py-2.5 pr-3 font-mono text-slate-800 whitespace-nowrap">
                          {r.ID}
                        </td>
                        <td className="py-2.5 pr-3 text-slate-700 max-w-[190px] truncate" title={r.location}>
                          {r.location} · <span className="text-slate-500">{r.zone}</span>
                        </td>
                        <td className="py-2.5 pr-3 font-mono tabular-nums text-slate-600 whitespace-nowrap">
                          {r.deathdate}
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-slate-800">
                          {r.age.toFixed(1)}
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-slate-600">
                          {r.avg_temperature.toFixed(1)}°C
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums font-semibold text-slate-900">
                          {(r.probability * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 text-right whitespace-nowrap">
                          {renderRiskText(r.riskTier)}
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-100 flex items-center justify-between text-xs text-slate-600">
            <span className="font-mono tabular-nums">
              Page {page} of {totalPages}
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="p-1.5 border border-slate-200 disabled:opacity-40 hover:bg-slate-50"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                disabled={page >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className="p-1.5 border border-slate-200 disabled:opacity-40 hover:bg-slate-50"
              >
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>

        {/* Selected Record Inspector */}
        <div className="xl:col-span-4 bg-white border border-slate-200 p-5">
          {selectedRecord ? (
            <div className="space-y-4">
              <div className="border-b border-slate-100 pb-3">
                <div className="flex items-baseline justify-between">
                  <span className="font-mono text-xs font-semibold text-slate-900">
                    {selectedRecord.ID}
                  </span>
                  <span className="text-xs">{renderRiskText(selectedRecord.riskTier)}</span>
                </div>
                <div className="mt-1 text-xs text-slate-600">
                  {selectedRecord.location} · {selectedRecord.zone} · {selectedRecord.gender} · Age{' '}
                  {selectedRecord.age.toFixed(1)} yr
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs font-mono tabular-nums">
                <div className="border border-slate-100 bg-slate-50/70 p-2.5">
                  <div className="text-[10px] uppercase text-slate-500 font-sans">
                    Climate-Sensitive Prob
                  </div>
                  <div className="mt-0.5 text-lg font-bold text-slate-900">
                    {(selectedRecord.probability * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="border border-slate-100 bg-slate-50/70 p-2.5">
                  <div className="text-[10px] uppercase text-slate-500 font-sans">
                    Daily Weather
                  </div>
                  <div className="mt-0.5 text-xs text-slate-800">
                    {selectedRecord.avg_temperature.toFixed(1)}°C ({selectedRecord.min_temperature.toFixed(1)}–
                    {selectedRecord.max_temperature.toFixed(1)})
                  </div>
                  <div className="text-xs text-slate-600">
                    Rain: {selectedRecord.precipitation.toFixed(2)} mm
                  </div>
                </div>
              </div>

              <div>
                <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 mb-2">
                  Top Local Model Drivers
                </div>
                <ContributionChart contributions={selectedRecord.topDrivers} />
              </div>

              <button
                type="button"
                onClick={() => onAskAiAboutRecord(selectedRecord)}
                className="w-full flex items-center justify-center gap-2 py-2 px-3 border border-teal-700 text-teal-800 hover:bg-teal-50 text-xs font-semibold transition-colors cursor-pointer"
              >
                <Sparkles className="w-3.5 h-3.5" />
                Explain Record with Gemini AI
              </button>
            </div>
          ) : (
            <div className="py-12 text-center text-xs text-slate-400">
              Select any record in the table to inspect local feature drivers.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
