import React, { useEffect, useState } from 'react';
import { Download, Activity, AlertCircle } from 'lucide-react';
import type {
  DatasetSummary,
  TestPredictionRecord,
  TrainConfig,
  TrainResponse,
} from './types/ml.ts';
import { ModelWorkbench } from './components/ModelWorkbench.tsx';
import { DataExplorer } from './components/DataExplorer.tsx';
import { PredictionLab } from './components/PredictionLab.tsx';
import { AiAnalystPanel } from './components/AiAnalystPanel.tsx';

type ActiveTab = 'model' | 'data' | 'predictions' | 'ai';

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('model');
  const [summary, setSummary] = useState<DatasetSummary | null>(null);
  const [trainResult, setTrainResult] = useState<TrainResponse | null>(null);
  const [config, setConfig] = useState<TrainConfig | null>(null);
  const [isTraining, setIsTraining] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [focusRecord, setFocusRecord] = useState<TestPredictionRecord | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function init() {
      try {
        const [sumRes, modRes] = await Promise.all([
          fetch('/api/dataset/summary'),
          fetch('/api/ml/status'),
        ]);
        if (!sumRes.ok || !modRes.ok) {
          throw new Error('Failed to load dataset summary or ML model status.');
        }
        const [sumJson, modJson] = (await Promise.all([
          sumRes.json(),
          modRes.json(),
        ])) as [DatasetSummary, TrainResponse];
        if (!cancelled) {
          setSummary(sumJson);
          setTrainResult(modJson);
          setConfig(modJson.config);
        }
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : 'Initialization error.');
        }
      }
    }
    init();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleRetrain = async (nextConfig: TrainConfig) => {
    setIsTraining(true);
    setLoadError(null);
    try {
      const res = await fetch('/api/ml/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(nextConfig),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Training request failed.');
      }
      setTrainResult(data as TrainResponse);
      setConfig((data as TrainResponse).config);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Failed to retrain model.');
    } finally {
      setIsTraining(false);
    }
  };

  const handleAskAiAboutRecord = (record: TestPredictionRecord) => {
    setFocusRecord(record);
    setActiveTab('ai');
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 h-14 bg-white border-b border-slate-200 px-4 sm:px-6">
        <div className="max-w-[1440px] mx-auto h-full flex items-center justify-between gap-8">
          {/* Zone 1: Brand Title */}
          <div className="flex items-center gap-2.5 shrink-0">
            <Activity className="w-5 h-5 text-teal-700" />
            <span className="font-display font-bold text-base tracking-tight text-slate-900 whitespace-nowrap">
              ClimaSens ML
            </span>
          </div>

          {/* Zone 2: Horizontal Navigation Links */}
          <nav className="flex items-center gap-6 overflow-x-auto no-scrollbar">
            {(
              [
                ['model', 'Model & Evaluation'],
                ['data', 'Data & Climate Atlas'],
                ['predictions', 'Test Predictions & Lab'],
                ['ai', 'AI Epidemiologist'],
              ] as Array<[ActiveTab, string]>
            ).map(([id, label]) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setActiveTab(id)}
                  className={`h-14 px-1 text-xs sm:text-[13px] font-medium whitespace-nowrap shrink-0 border-b-2 transition-colors cursor-pointer ${
                    active
                      ? 'border-teal-700 text-slate-950 font-semibold'
                      : 'border-transparent text-slate-500 hover:text-slate-900'
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Single Primary Action */}
          <a
            href="/api/ml/export-csv"
            download
            className="inline-flex items-center gap-1.5 px-3.5 py-2 bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold whitespace-nowrap shrink-0 transition-colors"
          >
            <Download className="w-3.5 h-3.5" />
            Export Test CSV
          </a>
        </div>
      </header>

      {/* Main Content Stage */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6">
        {loadError && (
          <div className="mb-6 border border-red-200 bg-red-50 p-3 flex items-center gap-2 text-xs text-red-800">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{loadError}</span>
          </div>
        )}

        {!summary || !trainResult || !config ? (
          <div className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
              {[0, 1, 2, 3].map((i) => (
                <div key={i} className="h-24 bg-white border border-slate-200 p-4 animate-pulse" />
              ))}
            </div>
            <div className="h-96 bg-white border border-slate-200 animate-pulse" />
          </div>
        ) : (
          <>
            {activeTab === 'model' && (
              <ModelWorkbench
                trainResult={trainResult}
                config={config}
                isTraining={isTraining}
                onChangeConfig={setConfig}
                onRetrain={handleRetrain}
              />
            )}
            {activeTab === 'data' && (
              <DataExplorer
                summary={summary}
                onSupplementalUpdate={(nextSummary, nextTrain) => {
                  setSummary(nextSummary);
                  setTrainResult(nextTrain);
                  setConfig(nextTrain.config);
                }}
              />
            )}
            {activeTab === 'predictions' && (
              <PredictionLab
                summary={summary}
                modelVersionKey={trainResult.trainedAt}
                onAskAiAboutRecord={handleAskAiAboutRecord}
              />
            )}
            {activeTab === 'ai' && (
              <AiAnalystPanel
                summary={summary}
                trainResult={trainResult}
                focusRecord={focusRecord}
                onClearFocusRecord={() => setFocusRecord(null)}
              />
            )}
          </>
        )}
      </main>
    </div>
  );
}
