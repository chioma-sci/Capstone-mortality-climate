import React, { useEffect, useRef, useState } from 'react';
import { AlertCircle, FileText, Send, Sparkles, Square } from 'lucide-react';
import type { DatasetSummary, TestPredictionRecord, TrainResponse } from '../types/ml.ts';

interface AiAnalystPanelProps {
  summary: DatasetSummary;
  trainResult: TrainResponse;
  focusRecord: TestPredictionRecord | null;
  onClearFocusRecord: () => void;
}

const PRESET_PROMPTS = [
  'Synthesize the strongest demographic and meteorological predictors of climate-sensitive mortality across the 3,146 training records.',
  'Why does Location-Grouped 5-Fold CV matter for evaluating our 1,030 Test predictions given only 1 overlapping location between Train and Test?',
  'Explain how the CHIRPS and ERA5-Land rolling 7d/30d/90d windows perform vs. unmaterialized MODIS NDVI and SRTM terrain dictionary features.',
  'Recommend targeted public-health early warning thresholds for rural and peri-urban Busoga sub-counties based on the model calibration.',
];

// Preserve generated synthesis across tab switches within the session
let sessionCachedAnalysis: string | null = null;
let sessionCachedModel: string | null = null;

function renderInlineFormatting(text: string): React.ReactNode[] {
  const parts: React.ReactNode[] = [];
  const regex = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let keyIdx = 0;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith('**') && token.endsWith('**')) {
      parts.push(
        <strong key={`b-${keyIdx++}`} className="font-semibold text-slate-950">
          {token.slice(2, -2)}
        </strong>,
      );
    } else if (token.startsWith('`') && token.endsWith('`')) {
      parts.push(
        <code
          key={`c-${keyIdx++}`}
          className="px-1 py-0.5 bg-slate-100 text-slate-800 font-mono text-[11px]"
        >
          {token.slice(1, -1)}
        </code>,
      );
    }
    lastIndex = regex.lastIndex;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }
  return parts;
}

function FormattedAnalysis({ content }: { content: string }) {
  const lines = content.split(/\r?\n/);
  const blocks: React.ReactNode[] = [];
  let listItems: Array<{ ordered: boolean; text: string }> = [];
  let blockKey = 0;

  const flushList = () => {
    if (listItems.length === 0) return;
    const isOrdered = listItems[0].ordered;
    const Tag = isOrdered ? 'ol' : 'ul';
    blocks.push(
      <Tag
        key={`list-${blockKey++}`}
        className={`space-y-1.5 pl-5 text-xs sm:text-[13px] text-slate-800 leading-relaxed ${
          isOrdered ? 'list-decimal' : 'list-disc'
        }`}
      >
        {listItems.map((item, idx) => (
          <li key={idx}>{renderInlineFormatting(item.text)}</li>
        ))}
      </Tag>,
    );
    listItems = [];
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flushList();
      continue;
    }

    const headingMatch = line.match(/^(#{1,4})\s+(.*)$/);
    if (headingMatch) {
      flushList();
      const level = headingMatch[1].length;
      const headingText = headingMatch[2];
      blocks.push(
        <h3
          key={`h-${blockKey++}`}
          className={`font-display font-semibold text-slate-950 ${
            level <= 2
              ? 'text-sm sm:text-[15px] pt-3 pb-1 border-b border-slate-100'
              : 'text-xs sm:text-[13px] pt-2 text-teal-800'
          }`}
        >
          {renderInlineFormatting(headingText)}
        </h3>,
      );
      continue;
    }

    const bulletMatch = line.match(/^[-*•]\s+(.*)$/);
    if (bulletMatch) {
      if (listItems.length > 0 && listItems[0].ordered) flushList();
      listItems.push({ ordered: false, text: bulletMatch[1] });
      continue;
    }

    const orderedMatch = line.match(/^\d+\.\s+(.*)$/);
    if (orderedMatch) {
      if (listItems.length > 0 && !listItems[0].ordered) flushList();
      listItems.push({ ordered: true, text: orderedMatch[1] });
      continue;
    }

    flushList();
    blocks.push(
      <p key={`p-${blockKey++}`} className="text-xs sm:text-[13px] text-slate-800 leading-relaxed">
        {renderInlineFormatting(line)}
      </p>,
    );
  }
  flushList();

  return <div className="space-y-2.5">{blocks}</div>;
}

export function AiAnalystPanel({
  summary,
  trainResult,
  focusRecord,
  onClearFocusRecord,
}: AiAnalystPanelProps) {
  const [question, setQuestion] = useState('');
  const [analysis, setAnalysis] = useState<string | null>(sessionCachedAnalysis);
  const [activeModel, setActiveModel] = useState<string | null>(sessionCachedModel);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const autoTriggeredRef = useRef(false);

  const stopGeneration = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setLoading(false);
  };

  const runAnalysis = async (promptText: string, record: TestPredictionRecord | null) => {
    if (abortRef.current) {
      abortRef.current.abort();
    }
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError(null);
    setAnalysis('');
    setActiveModel(null);

    try {
      const res = await fetch('/api/ai/analyze-stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: promptText,
          focusRecord: record,
        }),
        signal: controller.signal,
      });

      if (!res.ok) {
        const errText = await res.text();
        let parsedMsg = `Request failed with status ${res.status}`;
        try {
          const parsed = JSON.parse(errText);
          if (parsed?.error) parsedMsg = parsed.error;
        } catch {
          if (errText.trim()) parsedMsg = errText.slice(0, 200);
        }
        setError(parsedMsg);
        setAnalysis(null);
        return;
      }

      const reader = res.body?.getReader();
      if (!reader) {
        throw new Error('Streaming response body is unavailable.');
      }

      const decoder = new TextDecoder();
      let buffer = '';
      let accumulated = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const events = buffer.split('\n\n');
        buffer = events.pop() ?? '';

        for (const evt of events) {
          const line = evt
            .split('\n')
            .find((l) => l.startsWith('data:'));
          if (!line) continue;
          const payloadStr = line.slice(5).trim();
          if (!payloadStr) continue;

          try {
            const evtData = JSON.parse(payloadStr) as {
              chunk?: string;
              done?: boolean;
              model?: string;
              error?: string;
            };
            if (evtData.model) {
              setActiveModel(evtData.model);
              sessionCachedModel = evtData.model;
            }
            if (evtData.error) {
              setError(evtData.error);
              if (!accumulated) setAnalysis(null);
              return;
            }
            if (evtData.chunk) {
              accumulated += evtData.chunk;
              setAnalysis(accumulated);
              sessionCachedAnalysis = accumulated;
            }
          } catch {
            // Ignore malformed keepalive chunks
          }
        }
      }

      if (!accumulated.trim()) {
        setAnalysis(null);
        setError('No synthesis output was received. Please try again.');
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      setError(err instanceof Error ? err.message : 'Network error reaching AI analyst.');
      setAnalysis((prev) => (prev && prev.trim().length > 0 ? prev : null));
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setLoading(false);
      }
    }
  };

  useEffect(() => {
    return () => {
      if (abortRef.current) abortRef.current.abort();
    };
  }, []);

  useEffect(() => {
    if (focusRecord) {
      autoTriggeredRef.current = true;
      const q = `Provide a clinical and climate-epidemiological risk assessment for test record ${focusRecord.ID} (${focusRecord.location}, ${focusRecord.zone}, ${focusRecord.gender}, age ${focusRecord.age} yr, date ${focusRecord.deathdate}, predicted probability ${(focusRecord.probability * 100).toFixed(1)}%). Interpret its top local feature drivers and climate context.`;
      setQuestion(q);
      runAnalysis(q, focusRecord);
    }
  }, [focusRecord?.ID]);

  // Auto-stream Executive Synthesis on first visit when server Gemini key is active
  useEffect(() => {
    if (focusRecord || sessionCachedAnalysis || autoTriggeredRef.current) return;
    autoTriggeredRef.current = true;
    let cancelled = false;
    fetch('/api/health')
      .then((r) => (r.ok ? r.json() : null))
      .then((health) => {
        if (!cancelled && health?.geminiConfigured) {
          runAnalysis('', null);
        }
      })
      .catch(() => {
        // Ignore silent auto-check errors; user can manually trigger synthesis
      });
    return () => {
      cancelled = true;
    };
  }, [focusRecord]);

  const peakAgeBucket = summary.ageDistribution.reduce(
    (best, cur) => (cur.rate > best.rate ? cur : best),
    summary.ageDistribution[0],
  );
  const topDriver = trainResult.featureImportances[0];

  return (
    <div className="space-y-6">
      {/* Quantitative Epidemiological Briefing Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
            Highest-Risk Age Cohort
          </div>
          <div className="mt-1.5 text-xl font-display font-bold font-mono tabular-nums text-red-700">
            {peakAgeBucket ? `${(peakAgeBucket.rate * 100).toFixed(1)}%` : '—'}
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            {peakAgeBucket?.bucket} ({peakAgeBucket?.positive}/{peakAgeBucket?.total} climate-sensitive)
          </div>
        </div>

        <div className="bg-white border border-slate-200 p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
            Active Model Validation
          </div>
          <div className="mt-1.5 text-xl font-display font-bold font-mono tabular-nums text-teal-700">
            ROC-AUC {trainResult.metrics.rocAuc.toFixed(4)}
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            {trainResult.config.algorithm.toUpperCase()} · {trainResult.config.validation.replaceAll('_', ' ')}
          </div>
        </div>

        <div className="bg-white border border-slate-200 p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
            Test High-Risk Alert Load
          </div>
          <div className="mt-1.5 text-xl font-display font-bold font-mono tabular-nums text-amber-700">
            {trainResult.testSummary.highRiskCount} / {trainResult.testSummary.totalRecords}
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            p ≥ 0.70 · {trainResult.testSummary.predictedPositive} predicted positive
          </div>
        </div>

        <div className="bg-white border border-slate-200 p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
            Primary Predictive Driver
          </div>
          <div className="mt-1.5 text-lg font-display font-bold text-slate-900 truncate" title={topDriver?.label}>
            {topDriver?.label || '—'}
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            {topDriver ? `${(topDriver.importance * 100).toFixed(1)}% gain share` : '—'} ·{' '}
            {summary.overlappingLocations}/{summary.uniqueTestLocations} site overlap
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Context & Prompt Controls */}
        <div className="lg:col-span-4 bg-white border border-slate-200 p-5 space-y-4">
          <div className="border-b border-slate-100 pb-3">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-teal-700" />
              <h2 className="font-display text-sm font-semibold text-slate-900">
                AI Epidemiological Synthesis
              </h2>
            </div>
            <p className="text-xs text-slate-500 mt-1">
              Grounded directly in active {trainResult.config.algorithm.toUpperCase()} CV metrics (ROC-AUC{' '}
              {trainResult.metrics.rocAuc.toFixed(4)}), {summary.trainCount.toLocaleString()} Train /{' '}
              {summary.testCount.toLocaleString()} Test telemetry, and both data dictionaries.
            </p>
          </div>

          <button
            type="button"
            disabled={loading}
            onClick={() => {
              setQuestion('');
              runAnalysis('', focusRecord);
            }}
            className="w-full flex items-center justify-center gap-2 py-2.5 px-4 bg-teal-700 hover:bg-teal-800 disabled:bg-slate-400 text-white text-xs font-semibold transition-colors cursor-pointer"
          >
            <FileText className="w-3.5 h-3.5" />
            Generate Full Executive Synthesis
          </button>

          {focusRecord && (
            <div className="border border-teal-200 bg-teal-50/50 p-3 text-xs space-y-1">
              <div className="flex justify-between items-center font-medium text-teal-900">
                <span className="font-mono">Inspecting {focusRecord.ID}</span>
                <button
                  type="button"
                  onClick={onClearFocusRecord}
                  className="text-[11px] text-teal-700 underline cursor-pointer"
                >
                  Clear
                </button>
              </div>
              <div className="text-slate-600">
                {focusRecord.location} · Age {focusRecord.age} · {(focusRecord.probability * 100).toFixed(1)}% prob
              </div>
            </div>
          )}

          <div className="space-y-2">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Research Prompts
            </div>
            {PRESET_PROMPTS.map((p) => (
              <button
                key={p}
                type="button"
                disabled={loading}
                onClick={() => {
                  setQuestion(p);
                  runAnalysis(p, focusRecord);
                }}
                className="w-full text-left px-3 py-2 text-xs border border-slate-200 hover:border-teal-700 hover:bg-slate-50 disabled:opacity-60 text-slate-700 transition-colors cursor-pointer"
              >
                {p}
              </button>
            ))}
          </div>
        </div>

        {/* Right Report & Custom Query */}
        <div className="lg:col-span-8 bg-white border border-slate-200 p-5 space-y-4">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              runAnalysis(question, focusRecord);
            }}
            className="flex gap-2"
          >
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a question about climate features, model generalization, or Ugandan district risk..."
              className="flex-1 px-3 py-2 text-xs border border-slate-200 focus:outline-none focus:border-teal-700"
            />
            {loading ? (
              <button
                type="button"
                onClick={stopGeneration}
                className="flex items-center gap-1.5 px-4 py-2 bg-red-700 hover:bg-red-800 text-white text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Square className="w-3 h-3" />
                Stop
              </button>
            ) : (
              <button
                type="submit"
                className="flex items-center gap-1.5 px-4 py-2 bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Send className="w-3.5 h-3.5" />
                Run AI Analysis
              </button>
            )}
          </form>

          {error && (
            <div className="border border-red-200 bg-red-50 p-3 flex items-start gap-2 text-xs text-red-800">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <div>{error}</div>
            </div>
          )}

          {loading && (!analysis || analysis.trim().length === 0) ? (
            <div className="py-10 space-y-3">
              <div className="text-xs font-mono text-slate-500">
                Streaming epidemiological synthesis from Gemini...
              </div>
              <div className="h-3 bg-slate-100 w-3/4 animate-pulse" />
              <div className="h-3 bg-slate-100 w-full animate-pulse" />
              <div className="h-3 bg-slate-100 w-5/6 animate-pulse" />
              <div className="h-3 bg-slate-100 w-2/3 animate-pulse" />
            </div>
          ) : analysis && analysis.trim().length > 0 ? (
            <div className="border-t border-slate-100 pt-4 space-y-3">
              <div className="flex items-center justify-between text-[11px] font-mono text-slate-500">
                <span>
                  {activeModel ? `Model: ${activeModel}` : 'Model: gemini-4-hydrogen'} ·{' '}
                  {loading ? 'Streaming...' : 'Grounded in Active Model & Datasets'}
                </span>
              </div>
              <FormattedAnalysis content={analysis} />
            </div>
          ) : (
            <div className="py-12 text-center border border-dashed border-slate-200 text-xs text-slate-500 space-y-3">
              <p>Select a research prompt, enter a custom question, or generate a full executive synthesis.</p>
              <button
                type="button"
                onClick={() => {
                  setQuestion('');
                  runAnalysis('', focusRecord);
                }}
                className="px-4 py-2 bg-teal-700 text-white font-semibold hover:bg-teal-800 transition-colors cursor-pointer"
              >
                Generate Full Executive Synthesis
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
