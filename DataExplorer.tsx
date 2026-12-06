import React, { useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  Calendar,
  ChevronLeft,
  ChevronRight,
  Database,
  MapPin,
  RotateCcw,
  Search,
  TrendingUp,
  Upload,
} from 'lucide-react';
import type { DatasetSummary, TrainRecordItem, TrainResponse } from '../types/ml.ts';
import {
  AgeRiskChart,
  SeasonalityChart,
  UgandaSpatialMap,
  YearlyTrendChart,
} from './Charts.tsx';

interface DataExplorerProps {
  summary: DatasetSummary;
  onSupplementalUpdate: (summary: DatasetSummary, trainResult: TrainResponse) => void;
}

export function DataExplorer({ summary, onSupplementalUpdate }: DataExplorerProps) {
  const [dictTab, setDictTab] = useState<'climate' | 'core'>('climate');
  const [dictQuery, setDictQuery] = useState('');
  const [statsTab, setStatsTab] = useState<'core' | 'rolling'>('rolling');
  const [siteFilter, setSiteFilter] = useState<'All' | 'Train' | 'Test' | 'Both'>('All');

  // Labeled Training Cohort Browser State
  const [trainSearch, setTrainSearch] = useState('');
  const [trainLabelFilter, setTrainLabelFilter] = useState('All');
  const [trainZoneFilter, setTrainZoneFilter] = useState('All');
  const [trainGenderFilter, setTrainGenderFilter] = useState('All');
  const [trainPage, setTrainPage] = useState(1);
  const [trainRows, setTrainRows] = useState<TrainRecordItem[]>([]);
  const [trainTotal, setTrainTotal] = useState(0);
  const [trainTotalPages, setTrainTotalPages] = useState(1);
  const [trainLoading, setTrainLoading] = useState(false);

  // Supplemental CSV merge upload state
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [mergeBusy, setMergeBusy] = useState(false);
  const [mergeMessage, setMergeMessage] = useState<string | null>(null);
  const [mergeError, setMergeError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function fetchTrainRows() {
      setTrainLoading(true);
      try {
        const params = new URLSearchParams({
          search: trainSearch,
          label: trainLabelFilter,
          zone: trainZoneFilter,
          gender: trainGenderFilter,
          page: String(trainPage),
          pageSize: '12',
          sortBy: 'deathdate',
          sortDir: 'desc',
        });
        const res = await fetch(`/api/dataset/train-records?${params.toString()}`);
        if (!res.ok) return;
        const data = await res.json();
        if (!cancelled) {
          setTrainRows(data.items || []);
          setTrainTotal(data.total || 0);
          setTrainTotalPages(data.totalPages || 1);
        }
      } finally {
        if (!cancelled) setTrainLoading(false);
      }
    }
    fetchTrainRows();
    return () => {
      cancelled = true;
    };
  }, [
    trainSearch,
    trainLabelFilter,
    trainZoneFilter,
    trainGenderFilter,
    trainPage,
    summary.supplementalStatus.mergedRowCount,
  ]);

  const handleUploadSupplemental = async (file: File) => {
    setMergeBusy(true);
    setMergeError(null);
    setMergeMessage(null);
    try {
      const csvText = await file.text();
      const res = await fetch('/api/dataset/merge-climate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ csvText }),
      });
      const data = await res.json();
      if (!res.ok) {
        setMergeError(data.error || 'Failed to merge supplemental CSV.');
        return;
      }
      onSupplementalUpdate(data.summary, data.trainResult);
      setMergeMessage(
        `Merged ${data.status.mergedRowCount.toLocaleString()} IDs (${data.status.trainMatched} Train, ${data.status.testMatched} Test) across ${data.status.activeColumns.length} climate/satellite columns and retrained model.`,
      );
    } catch (err) {
      setMergeError(err instanceof Error ? err.message : 'Failed to upload supplemental CSV.');
    } finally {
      setMergeBusy(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleResetSupplemental = async () => {
    setMergeBusy(true);
    setMergeError(null);
    setMergeMessage(null);
    try {
      const res = await fetch('/api/dataset/reset-climate', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) {
        setMergeError(data.error || 'Failed to reset supplemental overrides.');
        return;
      }
      onSupplementalUpdate(data.summary, data.trainResult);
      setMergeMessage('Reverted to built-in CHIRPS/ERA5 rolling weather window pipeline.');
    } catch (err) {
      setMergeError(err instanceof Error ? err.message : 'Failed to reset overrides.');
    } finally {
      setMergeBusy(false);
    }
  };

  const q = dictQuery.trim().toLowerCase();
  const filteredCore = summary.coreDictionary.filter(
    (d) =>
      !q ||
      d.column_name.toLowerCase().includes(q) ||
      d.description.toLowerCase().includes(q),
  );
  const filteredClimate = summary.climateDictionary.filter(
    (d) =>
      !q ||
      d.feature_name.toLowerCase().includes(q) ||
      d.description.toLowerCase().includes(q) ||
      d.source_dataset.toLowerCase().includes(q),
  );

  const visibleStats = statsTab === 'core' ? summary.featureStats : summary.rollingFeatureStats;
  const filteredSites = summary.spatialPoints.filter(
    (s) => siteFilter === 'All' || s.dataset === siteFilter,
  );

  return (
    <div className="space-y-6">
      {/* Dataset Telemetry Summary Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
            Labeled Training Cohort
          </div>
          <div className="mt-1.5 text-2xl font-display font-bold font-mono tabular-nums text-slate-900">
            {summary.trainCount.toLocaleString()}
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            {(summary.trainPositiveRate * 100).toFixed(1)}% climate-sensitive ({summary.trainPositiveCount} pos · {summary.trainNegativeCount} neg)
          </div>
        </div>

        <div className="bg-white border border-slate-200 p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
            Evaluation Test Set
          </div>
          <div className="mt-1.5 text-2xl font-display font-bold font-mono tabular-nums text-slate-900">
            {summary.testCount.toLocaleString()}
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            {summary.testDateRange[0]} to {summary.testDateRange[1]}
          </div>
        </div>

        <div className="bg-white border border-slate-200 p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
            Spatial Generalization Split
          </div>
          <div className="mt-1.5 text-2xl font-display font-bold font-mono tabular-nums text-amber-700">
            {summary.overlappingLocations} / {summary.uniqueTestLocations} Overlap
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            {summary.uniqueTrainLocations} Train sites · {summary.uniqueTestLocations} Test sites
          </div>
        </div>

        <div className="bg-white border border-slate-200 p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
            Geographic Extent (Uganda)
          </div>
          <div className="mt-1.5 text-xl font-display font-bold font-mono tabular-nums text-teal-700">
            {Math.abs(summary.spatialBounds.minLat).toFixed(2)}°S – {summary.spatialBounds.maxLat.toFixed(2)}°N
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            {summary.spatialBounds.minLon.toFixed(2)}°E – {summary.spatialBounds.maxLon.toFixed(2)}°E ·{' '}
            {summary.trainDateRange[0].slice(0, 4)}–{summary.trainDateRange[1].slice(0, 4)}
          </div>
        </div>
      </div>

      {/* Age Vulnerability + Monthly Seasonality */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 bg-white border border-slate-200 p-5">
          <div className="border-b border-slate-100 pb-3 mb-4">
            <h3 className="font-display text-sm font-semibold text-slate-900">
              Mortality Vulnerability by Age Cohort
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Under-5 pediatric cohorts exhibit 81.8%–90.6% climate-sensitive incidence vs 29.2% in ages 65+.
            </p>
          </div>
          <AgeRiskChart data={summary.ageDistribution} />

          <div className="mt-5 pt-4 border-t border-slate-100 grid grid-cols-2 gap-4 text-xs">
            <div>
              <div className="text-[11px] uppercase tracking-wider text-slate-500 mb-1.5">
                Zone Breakdown
              </div>
              {summary.zoneBreakdown.map((z) => (
                <div key={z.zone} className="flex justify-between py-0.5 font-mono tabular-nums">
                  <span className="text-slate-700">{z.zone}</span>
                  <span className="text-slate-900">
                    {(z.trainPositiveRate * 100).toFixed(1)}% · n={z.trainTotal}
                  </span>
                </div>
              ))}
            </div>
            <div>
              <div className="text-[11px] uppercase tracking-wider text-slate-500 mb-1.5">
                Gender Breakdown
              </div>
              {summary.genderBreakdown.map((g) => (
                <div key={g.gender} className="flex justify-between py-0.5 font-mono tabular-nums">
                  <span className="text-slate-700">{g.gender}</span>
                  <span className="text-slate-900">
                    {(g.trainPositiveRate * 100).toFixed(1)}% · n={g.trainTotal}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="lg:col-span-7 bg-white border border-slate-200 p-5">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3 mb-4">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900 flex items-center gap-2">
                <Calendar className="w-4 h-4 text-teal-700" />
                Monthly Ugandan Climate &amp; Mortality Seasonality
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Bimodal rainfall peaks (Mar–May, Sep–Nov) overlaid with mean temperature and climate-sensitive share.
              </p>
            </div>
          </div>
          <SeasonalityChart data={summary.monthlySeasonality} />
        </div>
      </div>

      {/* Yearly Temporal Trend (2007-2022) + Train vs Test Distribution Drift */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 bg-white border border-slate-200 p-5">
          <div className="border-b border-slate-100 pb-3 mb-4">
            <h3 className="font-display text-sm font-semibold text-slate-900 flex items-center gap-2">
              <TrendingUp className="w-4 h-4 text-teal-700" />
              Annual Surveillance Volume &amp; Positive Rate (2007–2022)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Post-2020 training records shift toward lower positive rates (55.0% vs 67.0% pre-2020) while Test records span 2010–2022 across 11 districts.
            </p>
          </div>
          <YearlyTrendChart data={summary.yearlyTrend} />
        </div>

        <div className="lg:col-span-5 bg-white border border-slate-200 p-5">
          <div className="border-b border-slate-100 pb-3 mb-3">
            <h3 className="font-display text-sm font-semibold text-slate-900">
              Train vs. Test Cohort Distribution Drift
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Comparing 3,146 labeled Train records against 1,030 unlabeled Test records.
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500">
                  <th className="py-1.5 text-left font-medium">Metric</th>
                  <th className="py-1.5 text-right font-medium">Train</th>
                  <th className="py-1.5 text-right font-medium">Test</th>
                  <th className="py-1.5 text-right font-medium">Shift</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {summary.trainVsTestDrift.map((row) => (
                  <tr key={row.metric} className="hover:bg-slate-50">
                    <td className="py-1.5 font-sans text-slate-800">{row.metric}</td>
                    <td className="py-1.5 text-right text-slate-700">{row.trainValue}</td>
                    <td className="py-1.5 text-right text-slate-900 font-medium">{row.testValue}</td>
                    <td className="py-1.5 text-right text-amber-700 text-[11px]">{row.delta}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Spatial Surveillance Map + Variable Distributions */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 bg-white border border-slate-200 p-5">
          <div className="border-b border-slate-100 pb-3 mb-4">
            <h3 className="font-display text-sm font-semibold text-slate-900 flex items-center gap-2">
              <MapPin className="w-4 h-4 text-teal-700" />
              Ugandan Surveillance Site Coordinates (Train vs Unseen Test)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Full national span covering Mitooma (-0.59°S), Kalangala (-0.39°S), Sembabule, Kikuube, and Busoga core hubs.
            </p>
          </div>
          <UgandaSpatialMap points={summary.spatialPoints} />
        </div>

        <div className="lg:col-span-5 bg-white border border-slate-200 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3 mb-3">
            <h3 className="font-display text-sm font-semibold text-slate-900">
              Continuous &amp; Rolling Feature Stats
            </h3>
            <div className="flex border border-slate-200 text-[11px]">
              <button
                type="button"
                onClick={() => setStatsTab('rolling')}
                className={`px-2.5 py-1 font-medium cursor-pointer ${
                  statsTab === 'rolling'
                    ? 'bg-slate-900 text-white'
                    : 'bg-white text-slate-600 hover:bg-slate-50'
                }`}
              >
                Rolling ({summary.rollingFeatureStats.length})
              </button>
              <button
                type="button"
                onClick={() => setStatsTab('core')}
                className={`px-2.5 py-1 font-medium cursor-pointer ${
                  statsTab === 'core'
                    ? 'bg-slate-900 text-white'
                    : 'bg-white text-slate-600 hover:bg-slate-50'
                }`}
              >
                Core ({summary.featureStats.length})
              </button>
            </div>
          </div>
          <div className="overflow-x-auto max-h-[300px] overflow-y-auto">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-white">
                <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500">
                  <th className="py-2 text-left font-medium">Variable</th>
                  <th className="py-2 text-right font-medium">Pos Mean</th>
                  <th className="py-2 text-right font-medium">Neg Mean</th>
                  <th className="py-2 text-right font-medium">Range</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {visibleStats.map((st) => (
                  <tr key={st.feature} className="hover:bg-slate-50">
                    <td className="py-1.5 text-left font-medium text-slate-800">{st.feature}</td>
                    <td className="py-1.5 text-right text-red-700">{st.posMean.toFixed(2)}</td>
                    <td className="py-1.5 text-right text-slate-700">{st.negMean.toFixed(2)}</td>
                    <td className="py-1.5 text-right text-slate-500">
                      {st.min.toFixed(1)}–{st.max.toFixed(1)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Surveillance Locations Table + Labeled Training Records Explorer */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <div className="xl:col-span-5 bg-white border border-slate-200 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3 mb-3">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900">
                All {summary.spatialPoints.length} Surveillance Locations
              </h3>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Train sites (39) vs Test sites (11), 1 overlapping village.
              </p>
            </div>
            <div className="flex border border-slate-200 text-[11px]">
              {(['All', 'Test', 'Train', 'Both'] as const).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setSiteFilter(tab)}
                  className={`px-2 py-1 font-medium cursor-pointer ${
                    siteFilter === tab
                      ? 'bg-slate-900 text-white'
                      : 'bg-white text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  {tab}
                </button>
              ))}
            </div>
          </div>
          <div className="overflow-x-auto max-h-[360px] overflow-y-auto">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-white">
                <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500">
                  <th className="py-2 text-left font-medium">Location</th>
                  <th className="py-2 text-left font-medium">Split</th>
                  <th className="py-2 text-right font-medium">Tr / Te</th>
                  <th className="py-2 text-right font-medium">Pos %</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredSites.map((s) => (
                  <tr key={s.location} className="hover:bg-slate-50">
                    <td className="py-2 pr-2 text-slate-800 max-w-[190px] truncate" title={s.location}>
                      {s.location}
                    </td>
                    <td className="py-2 pr-2 font-mono text-[11px]">
                      <span
                        className={
                          s.dataset === 'Test'
                            ? 'text-red-700 font-medium'
                            : s.dataset === 'Both'
                              ? 'text-amber-700 font-medium'
                              : 'text-teal-700'
                        }
                      >
                        {s.dataset}
                      </span>
                    </td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-700">
                      {s.trainCount} / {s.testCount}
                    </td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-700">
                      {s.positiveRate !== null ? `${(s.positiveRate * 100).toFixed(0)}%` : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Labeled Training Cohort Explorer */}
        <div className="xl:col-span-7 bg-white border border-slate-200 p-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-100 pb-3 mb-3">
            <div className="flex items-center gap-2">
              <Database className="w-4 h-4 text-teal-700" />
              <div>
                <h3 className="font-display text-sm font-semibold text-slate-900">
                  Labeled Training Dataset Browser ({trainTotal.toLocaleString()} Records)
                </h3>
                <p className="text-[11px] text-slate-500">
                  Inspect ground-truth mortality labels with computed 30-day rolling rainfall &amp; temperature.
                </p>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2 top-2" />
                <input
                  type="text"
                  value={trainSearch}
                  onChange={(e) => {
                    setTrainSearch(e.target.value);
                    setTrainPage(1);
                  }}
                  placeholder="ID, location, year..."
                  className="pl-7 pr-2 py-1 border border-slate-200 w-36 focus:outline-none focus:border-teal-700"
                />
              </div>
              <select
                value={trainLabelFilter}
                onChange={(e) => {
                  setTrainLabelFilter(e.target.value);
                  setTrainPage(1);
                }}
                className="px-2 py-1 border border-slate-200 bg-white"
              >
                <option value="All">All Targets</option>
                <option value="1">Target = 1 (Pos)</option>
                <option value="0">Target = 0 (Neg)</option>
              </select>
              <select
                value={trainZoneFilter}
                onChange={(e) => {
                  setTrainZoneFilter(e.target.value);
                  setTrainPage(1);
                }}
                className="px-2 py-1 border border-slate-200 bg-white"
              >
                <option value="All">All Zones</option>
                <option value="Rural">Rural</option>
                <option value="Peri_urban">Peri_urban</option>
              </select>
              <select
                value={trainGenderFilter}
                onChange={(e) => {
                  setTrainGenderFilter(e.target.value);
                  setTrainPage(1);
                }}
                className="px-2 py-1 border border-slate-200 bg-white"
              >
                <option value="All">All Genders</option>
                <option value="Male">Male</option>
                <option value="Female">Female</option>
              </select>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500">
                  <th className="py-2 text-left font-medium">ID</th>
                  <th className="py-2 text-left font-medium">Location · Zone</th>
                  <th className="py-2 text-left font-medium">Date</th>
                  <th className="py-2 text-right font-medium">Age</th>
                  <th className="py-2 text-right font-medium">30d Tavg</th>
                  <th className="py-2 text-right font-medium">30d Rain</th>
                  <th className="py-2 text-right font-medium">Label</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {trainLoading && trainRows.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="py-8 text-center text-slate-400">
                      Loading training cohort...
                    </td>
                  </tr>
                ) : trainRows.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="py-8 text-center text-slate-400">
                      No training records match filters.
                    </td>
                  </tr>
                ) : (
                  trainRows.map((r) => (
                    <tr key={r.ID} className="hover:bg-slate-50">
                      <td className="py-2 pr-2 font-mono text-slate-800 whitespace-nowrap">{r.ID}</td>
                      <td className="py-2 pr-2 text-slate-700 max-w-[165px] truncate" title={r.location}>
                        {r.location} · <span className="text-slate-400">{r.zone}</span>
                      </td>
                      <td className="py-2 pr-2 font-mono tabular-nums text-slate-600 whitespace-nowrap">
                        {r.deathdate}
                      </td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-800">
                        {r.age.toFixed(1)}
                      </td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                        {r.tavg_30d.toFixed(1)}°C
                      </td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                        {r.rain_sum_30d.toFixed(0)}mm
                      </td>
                      <td className="py-2 text-right font-mono font-semibold whitespace-nowrap">
                        {r.is_climate_sensitive === 1 ? (
                          <span className="text-red-700">● 1 (Pos)</span>
                        ) : (
                          <span className="text-slate-500">○ 0 (Neg)</span>
                        )}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>

          <div className="mt-3 pt-3 border-t border-slate-100 flex items-center justify-between text-xs text-slate-600">
            <span className="font-mono tabular-nums">
              Page {trainPage} of {trainTotalPages}
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={trainPage <= 1}
                onClick={() => setTrainPage((p) => Math.max(1, p - 1))}
                className="p-1.5 border border-slate-200 disabled:opacity-40 hover:bg-slate-50 cursor-pointer"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                disabled={trainPage >= trainTotalPages}
                onClick={() => setTrainPage((p) => Math.min(trainTotalPages, p + 1))}
                className="p-1.5 border border-slate-200 disabled:opacity-40 hover:bg-slate-50 cursor-pointer"
              >
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Unified Data Dictionaries Explorer + Supplemental CSV-by-ID Merger */}
      <div className="bg-white border border-slate-200 p-5">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3 border-b border-slate-100 pb-3 mb-4">
          <div className="flex items-center gap-2">
            <BookOpen className="w-4 h-4 text-teal-700" />
            <h3 className="font-display text-sm font-semibold text-slate-900">
              Dataset &amp; Environmental Feature Dictionaries
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleUploadSupplemental(file);
              }}
            />
            <button
              type="button"
              disabled={mergeBusy}
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 border border-teal-700 text-teal-800 hover:bg-teal-50 text-xs font-medium cursor-pointer"
            >
              <Upload className="w-3.5 h-3.5" />
              {mergeBusy ? 'Merging...' : 'Merge Supplemental Climate CSV (by ID)'}
            </button>
            {summary.supplementalStatus.mergedRowCount > 0 && (
              <button
                type="button"
                disabled={mergeBusy}
                onClick={handleResetSupplemental}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 border border-slate-200 text-slate-700 hover:bg-slate-50 text-xs cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" />
                Reset Merge ({summary.supplementalStatus.mergedRowCount})
              </button>
            )}
            <input
              type="text"
              value={dictQuery}
              onChange={(e) => setDictQuery(e.target.value)}
              placeholder="Filter features or sources..."
              className="px-3 py-1.5 text-xs border border-slate-200 bg-white text-slate-800 focus:outline-none focus:border-teal-700 w-48"
            />
            <div className="flex border border-slate-200 text-xs">
              <button
                type="button"
                onClick={() => setDictTab('climate')}
                className={`px-3 py-1.5 font-medium cursor-pointer ${
                  dictTab === 'climate'
                    ? 'bg-slate-900 text-white'
                    : 'bg-white text-slate-600 hover:bg-slate-50'
                }`}
              >
                Climate &amp; Satellite ({summary.climateDictionary.length})
              </button>
              <button
                type="button"
                onClick={() => setDictTab('core')}
                className={`px-3 py-1.5 font-medium cursor-pointer ${
                  dictTab === 'core'
                    ? 'bg-slate-900 text-white'
                    : 'bg-white text-slate-600 hover:bg-slate-50'
                }`}
              >
                Core Schema ({summary.coreDictionary.length})
              </button>
            </div>
          </div>
        </div>

        {(mergeMessage || mergeError) && (
          <div
            className={`mb-4 px-3 py-2 text-xs border ${
              mergeError
                ? 'border-red-200 bg-red-50 text-red-800'
                : 'border-teal-200 bg-teal-50/70 text-teal-900'
            }`}
          >
            {mergeError || mergeMessage}
          </div>
        )}

        {dictTab === 'climate' ? (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500">
                  <th className="py-2 text-left font-medium">Feature</th>
                  <th className="py-2 text-left font-medium">Source Dataset</th>
                  <th className="py-2 text-left font-medium">Unit</th>
                  <th className="py-2 text-left font-medium">Pipeline Status</th>
                  <th className="py-2 text-left font-medium">Definition</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredClimate.map((item) => (
                  <tr key={item.feature_name} className="hover:bg-slate-50">
                    <td className="py-2.5 pr-4 font-mono font-medium text-slate-900">
                      {item.feature_name}
                    </td>
                    <td className="py-2.5 pr-4 text-slate-700 whitespace-nowrap">
                      {item.source_dataset}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-slate-500 whitespace-nowrap">
                      {item.unit}
                    </td>
                    <td className="py-2.5 pr-4 whitespace-nowrap">
                      {item.merged_from_csv ? (
                        <span className="text-violet-700 font-medium">● Merged from CSV</span>
                      ) : item.computed_in_pipeline ? (
                        <span className="text-teal-700 font-medium">
                          ● Computed (Rolling Window)
                        </span>
                      ) : item.feature_name === 'ID' ? (
                        <span className="text-slate-600">● Primary Join Key</span>
                      ) : (
                        <span className="text-slate-400">○ Awaiting CSV Merge by ID</span>
                      )}
                    </td>
                    <td className="py-2.5 text-slate-600">{item.description}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500">
                  <th className="py-2 text-left font-medium">Column Name</th>
                  <th className="py-2 text-left font-medium">Definition</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredCore.map((item) => (
                  <tr key={item.column_name} className="hover:bg-slate-50">
                    <td className="py-2.5 pr-6 font-mono font-medium text-slate-900 whitespace-nowrap">
                      {item.column_name}
                    </td>
                    <td className="py-2.5 text-slate-600">{item.description}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
