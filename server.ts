import { GoogleGenAI, ThinkingLevel } from '@google/genai';
import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import {
  mergeSupplementalClimateCSV,
  resetSupplementalClimate,
} from './src/ml/dataLoader.ts';
import {
  getDatasetSummary,
  invalidateFeatureCaches,
  queryTrainRecords,
} from './src/ml/features.ts';
import {
  clearSavedSupplementalCsv,
  getStateDir,
  loadSavedModelConfig,
  loadSavedSupplementalCsv,
  saveModelConfig,
  saveSupplementalCsv,
} from './src/ml/localState.ts';
import {
  DEFAULT_TRAIN_CONFIG,
  getActivePipeline,
  invalidateModelCache,
  predictSingleRecord,
  trainAndEvaluatePipeline,
} from './src/ml/models.ts';
import type { SinglePredictInput, TrainConfig } from './src/types/ml.ts';

const PORT = Number.parseInt(process.env.PORT || '3000', 10) || 3000;
const HOST = process.env.HOST || '0.0.0.0';
const SERVICE_STARTED_AT = Date.now();

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured in server environment.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function extractReadableGeminiError(err: unknown): { status: number; message: string; transient: boolean } {
  const raw = err instanceof Error ? err.message : String(err || 'Gemini request failed.');
  let status = 500;
  let message = raw;

  try {
    const parsed = JSON.parse(raw);
    const inner = parsed?.error || parsed;
    if (typeof inner?.code === 'number') status = inner.code;
    if (typeof inner?.message === 'string') message = inner.message;
  } catch {
    if (raw.includes('"code":503') || raw.includes('UNAVAILABLE')) status = 503;
    else if (raw.includes('"code":429') || raw.includes('RESOURCE_EXHAUSTED')) status = 429;
    else if (raw.includes('"code":403') || raw.includes('PERMISSION_DENIED')) status = 403;
    else if (raw.includes('"code":400') || raw.includes('INVALID_ARGUMENT')) status = 400;
  }

  const transient =
    status === 503 ||
    status === 429 ||
    status === 502 ||
    status === 504 ||
    /high demand|unavailable|overloaded|timeout|econnreset|fetch failed/i.test(message);

  return { status, message, transient };
}

function buildAiAnalysisPayload(question?: string, focusRecord?: Record<string, unknown>) {
  const summary = getDatasetSummary();
  const pipeline = getActivePipeline();
  const tr = pipeline.trainResult;

  const contextSnapshot = {
    dataset: {
      trainRecords: summary.trainCount,
      testRecords: summary.testCount,
      positiveRate: Number((summary.trainPositiveRate * 100).toFixed(2)),
      trainDates: summary.trainDateRange,
      testDates: summary.testDateRange,
      spatialBounds: summary.spatialBounds,
      locationGeneralization: {
        trainLocations: summary.uniqueTrainLocations,
        testLocations: summary.uniqueTestLocations,
        overlappingLocations: summary.overlappingLocations,
        testSiteBreakdown: summary.testLocations,
      },
      supplementalMergeStatus: summary.supplementalStatus,
      trainVsTestDrift: summary.trainVsTestDrift,
      ageDistribution: summary.ageDistribution.map((a) => ({
        bucket: a.bucket,
        total: a.total,
        positiveRatePct: Number((a.rate * 100).toFixed(1)),
      })),
      zoneBreakdown: summary.zoneBreakdown,
      yearlyTrend: summary.yearlyTrend.map((y) => ({
        year: y.year,
        trainCount: y.trainCount,
        testCount: y.testCount,
        positiveRatePct: Number((y.positiveRate * 100).toFixed(1)),
        meanTempC: Number(y.meanTemp.toFixed(2)),
        meanPrecipMm: Number(y.meanPrecip.toFixed(2)),
      })),
      monthlySeasonality: summary.monthlySeasonality.map((m) => ({
        month: m.month,
        positiveRatePct: Number((m.positiveRate * 100).toFixed(1)),
        meanTempC: Number(m.meanTemp.toFixed(2)),
        meanPrecipMm: Number(m.meanPrecip.toFixed(2)),
      })),
      rollingWindowStats: summary.rollingFeatureStats.map((s) => ({
        feature: s.feature,
        posMean: Number(s.posMean.toFixed(2)),
        negMean: Number(s.negMean.toFixed(2)),
      })),
    },
    activeModel: {
      algorithm: tr.config.algorithm,
      validationStrategy: tr.config.validation,
      rocAuc: Number(tr.metrics.rocAuc.toFixed(4)),
      prAuc: Number(tr.metrics.prAuc.toFixed(4)),
      f1: Number(tr.metrics.f1.toFixed(4)),
      accuracy: Number(tr.metrics.accuracy.toFixed(4)),
      logLoss: Number(tr.metrics.logLoss.toFixed(4)),
      topFeatures: tr.featureImportances.slice(0, 10).map((f) => ({
        feature: f.feature,
        label: f.label,
        importancePct: Number((f.importance * 100).toFixed(2)),
        direction: f.direction,
      })),
      algorithmComparison: tr.comparison.map((c) => ({
        algorithm: c.algorithm,
        rocAuc: Number(c.rocAuc.toFixed(4)),
        f1: Number(c.f1.toFixed(4)),
      })),
      testPredictionsSummary: tr.testSummary,
    },
    climateDictionaryReference: summary.climateDictionary.map((d) => ({
      feature: d.feature_name,
      source: d.source_dataset,
      unit: d.unit,
      computedInPipeline: d.computed_in_pipeline,
      mergedFromCsv: d.merged_from_csv,
    })),
    focusRecord: focusRecord || null,
  };

  const userPrompt =
    question && question.trim().length > 0
      ? question.trim()
      : 'Produce a concise Executive Synthesis covering: (1) Key Demographic & Climate Drivers of mortality sensitivity across the 3,146 training records, (2) Temporal & Spatial Generalization across unseen districts (1 of 11 Test overlap, post-2020 rate shift, Mitooma/Kalangala/Sembabule expansion), (3) Rolling CHIRPS/ERA5 vs. MODIS NDVI & SRTM Elevation dictionary insights, and (4) Recommended Public-Health Early Warning Thresholds & Next ML Steps.';

  const systemInstruction = `You are a senior climate-health epidemiologist and machine learning scientist analyzing a Ugandan mortality surveillance dataset (Iganga/Mayuge/Busoga and surrounding districts).
Ground every statement strictly in the quantitative JSON telemetry provided below. Never invent metrics or records not present in the context.
Format your response with clear Markdown headings (##), concise bullet points, and bolded exact metrics (percentages, ROC-AUC, feature importances, and CHIRPS/ERA5/MODIS/SRTM sources). Keep the full synthesis crisp, actionable, and around 350–500 words.`;

  const contents = `CONTEXT DATA:\n${JSON.stringify(contextSnapshot)}\n\nANALYSIS REQUEST:\n${userPrompt}`;
  return { systemInstruction, contents };
}

async function callGeminiWithRetry(
  ai: GoogleGenAI,
  systemInstruction: string,
  contents: string,
): Promise<{ text: string; model: string }> {
  const attempts: Array<{ model: string; thinkingLevel: ThinkingLevel; delayMs: number }> = [
    { model: 'gemini-4-hydrogen', thinkingLevel: ThinkingLevel.LOW, delayMs: 0 },
    { model: 'gemini-4-hydrogen', thinkingLevel: ThinkingLevel.LOW, delayMs: 900 },
    { model: 'gemini-3.1-flash-lite', thinkingLevel: ThinkingLevel.MINIMAL, delayMs: 1200 },
  ];

  let lastErr: unknown = null;
  for (const attempt of attempts) {
    if (attempt.delayMs > 0) await sleep(attempt.delayMs);
    try {
      const response = await ai.models.generateContent({
        model: attempt.model,
        contents,
        config: {
          systemInstruction,
          thinkingConfig: { thinkingLevel: attempt.thinkingLevel },
        },
      });
      const text = response.text?.trim();
      if (text) return { text, model: attempt.model };
      lastErr = new Error('Gemini returned an empty response.');
    } catch (err) {
      lastErr = err;
      const info = extractReadableGeminiError(err);
      if (!info.transient) {
        throw err;
      }
    }
  }
  throw lastErr;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '10mb' }));

  // Restore persisted local service state (supplemental CSV + model config) if present
  const savedCsv = loadSavedSupplementalCsv();
  if (savedCsv) {
    try {
      mergeSupplementalClimateCSV(savedCsv);
    } catch (err) {
      console.warn('Ignored invalid persisted supplemental CSV:', err);
    }
  }
  const savedConfig = loadSavedModelConfig();

  // Warm up dataset summary and initial ML pipeline on startup
  getDatasetSummary();
  if (savedConfig) {
    trainAndEvaluatePipeline(savedConfig);
  } else {
    getActivePipeline();
  }

  // 0. Local Service Healthcheck & Readiness Endpoint
  app.get('/api/health', (_req, res) => {
    try {
      const summary = getDatasetSummary();
      const pipeline = getActivePipeline();
      res.json({
        status: 'ok',
        service: 'climasens-ml-service',
        mode: process.env.NODE_ENV === 'production' ? 'production' : 'development',
        host: HOST,
        port: PORT,
        uptimeSeconds: Math.round((Date.now() - SERVICE_STARTED_AT) / 1000),
        stateDir: getStateDir(),
        geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
        dataset: {
          trainCount: summary.trainCount,
          testCount: summary.testCount,
          supplementalMergedRows: summary.supplementalStatus.mergedRowCount,
        },
        model: {
          algorithm: pipeline.config.algorithm,
          validation: pipeline.config.validation,
          rocAuc: Number(pipeline.trainResult.metrics.rocAuc.toFixed(4)),
          activeFeatures: pipeline.trainResult.activeFeatureCount,
          trainedAt: pipeline.trainResult.trainedAt,
        },
      });
    } catch (err) {
      res.status(503).json({
        status: 'error',
        error: err instanceof Error ? err.message : 'Service not ready.',
      });
    }
  });

  // 1. Dataset & Dictionaries Summary
  app.get('/api/dataset/summary', (_req, res) => {
    try {
      const summary = getDatasetSummary();
      res.json(summary);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to summarize dataset.',
      });
    }
  });

  // 1b. Paginated & Filterable Labeled Training Records (3,146 records)
  app.get('/api/dataset/train-records', (req, res) => {
    try {
      const result = queryTrainRecords({
        search: String(req.query.search || ''),
        label: String(req.query.label || 'All'),
        zone: String(req.query.zone || 'All'),
        gender: String(req.query.gender || 'All'),
        page: Number.parseInt(String(req.query.page || '1'), 10) || 1,
        pageSize: Number.parseInt(String(req.query.pageSize || '15'), 10) || 15,
        sortBy: String(req.query.sortBy || 'deathdate'),
        sortDir: String(req.query.sortDir || 'desc') === 'asc' ? 'asc' : 'desc',
      });
      res.json(result);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to query training records.',
      });
    }
  });

  // 1c. Merge Supplemental Climate & Satellite CSV by ID & Retrain
  app.post('/api/dataset/merge-climate', (req, res) => {
    try {
      const { csvText } = (req.body || {}) as { csvText?: string };
      if (!csvText || typeof csvText !== 'string') {
        res.status(400).json({ error: 'Request body must include csvText string.' });
        return;
      }
      const currentConfig = getActivePipeline().config;
      const status = mergeSupplementalClimateCSV(csvText);
      saveSupplementalCsv(csvText);
      invalidateFeatureCaches();
      invalidateModelCache();
      const summary = getDatasetSummary();
      const pipeline = trainAndEvaluatePipeline(currentConfig);
      res.json({
        status,
        summary,
        trainResult: pipeline.trainResult,
      });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Failed to merge supplemental climate CSV.',
      });
    }
  });

  // 1d. Reset Supplemental Climate Overrides
  app.post('/api/dataset/reset-climate', (_req, res) => {
    try {
      const currentConfig = getActivePipeline().config;
      resetSupplementalClimate();
      clearSavedSupplementalCsv();
      invalidateFeatureCaches();
      invalidateModelCache();
      const summary = getDatasetSummary();
      const pipeline = trainAndEvaluatePipeline(currentConfig);
      res.json({
        summary,
        trainResult: pipeline.trainResult,
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to reset supplemental climate data.',
      });
    }
  });

  // 2. Current Active Model State
  app.get('/api/ml/status', (_req, res) => {
    try {
      const pipeline = getActivePipeline();
      res.json(pipeline.trainResult);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to load model state.',
      });
    }
  });

  // 3. Train & Cross-Validate Pipeline with Custom Config
  app.post('/api/ml/train', (req, res) => {
    try {
      const body = (req.body || {}) as Partial<TrainConfig>;
      const config: Partial<TrainConfig> = {
        algorithm: body.algorithm || DEFAULT_TRAIN_CONFIG.algorithm,
        validation: body.validation || DEFAULT_TRAIN_CONFIG.validation,
        nEstimators:
          typeof body.nEstimators === 'number'
            ? Math.min(150, Math.max(10, body.nEstimators))
            : DEFAULT_TRAIN_CONFIG.nEstimators,
        maxDepth:
          typeof body.maxDepth === 'number'
            ? Math.min(6, Math.max(1, body.maxDepth))
            : DEFAULT_TRAIN_CONFIG.maxDepth,
        learningRate:
          typeof body.learningRate === 'number'
            ? Math.min(0.4, Math.max(0.01, body.learningRate))
            : DEFAULT_TRAIN_CONFIG.learningRate,
        l2Regularization:
          typeof body.l2Regularization === 'number'
            ? Math.min(20, Math.max(0.05, body.l2Regularization))
            : DEFAULT_TRAIN_CONFIG.l2Regularization,
        threshold:
          typeof body.threshold === 'number'
            ? Math.min(0.95, Math.max(0.05, body.threshold))
            : DEFAULT_TRAIN_CONFIG.threshold,
        features: {
          ...DEFAULT_TRAIN_CONFIG.features,
          ...(body.features || {}),
        },
      };
      const result = trainAndEvaluatePipeline(config);
      saveModelConfig(result.config);
      res.json(result.trainResult);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to train ML pipeline.',
      });
    }
  });

  // 4. Paginated & Filterable Test Set Predictions (1,030 records)
  app.get('/api/ml/test-predictions', (req, res) => {
    try {
      const pipeline = getActivePipeline();
      const search = String(req.query.search || '').trim().toLowerCase();
      const risk = String(req.query.risk || 'All');
      const zone = String(req.query.zone || 'All');
      const page = Math.max(1, Number.parseInt(String(req.query.page || '1'), 10) || 1);
      const pageSize = Math.min(
        100,
        Math.max(10, Number.parseInt(String(req.query.pageSize || '25'), 10) || 25),
      );
      const sortBy = String(req.query.sortBy || 'probability');
      const sortDir = String(req.query.sortDir || 'desc') === 'asc' ? 1 : -1;

      let filtered = pipeline.testPredictions;
      if (search) {
        filtered = filtered.filter(
          (r) =>
            r.ID.toLowerCase().includes(search) ||
            r.location.toLowerCase().includes(search) ||
            r.deathdate.includes(search),
        );
      }
      if (risk !== 'All') {
        filtered = filtered.filter((r) => r.riskTier === risk);
      }
      if (zone !== 'All') {
        filtered = filtered.filter((r) => r.zone === zone);
      }

      const sorted = [...filtered].sort((a, b) => {
        if (sortBy === 'age') return (a.age - b.age) * sortDir;
        if (sortBy === 'deathdate') return a.deathdate.localeCompare(b.deathdate) * sortDir;
        if (sortBy === 'avg_temperature') return (a.avg_temperature - b.avg_temperature) * sortDir;
        if (sortBy === 'precipitation') return (a.precipitation - b.precipitation) * sortDir;
        return (a.probability - b.probability) * sortDir;
      });

      const total = sorted.length;
      const offset = (page - 1) * pageSize;
      const items = sorted.slice(offset, offset + pageSize);

      res.json({
        total,
        page,
        pageSize,
        totalPages: Math.max(1, Math.ceil(total / pageSize)),
        items,
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to fetch test predictions.',
      });
    }
  });

  // 5. Export Test Set Submission CSV
  app.get('/api/ml/export-csv', (req, res) => {
    try {
      const pipeline = getActivePipeline();
      const mode = String(req.query.mode || 'probabilities');
      const lines = [
        mode === 'binary'
          ? 'ID,is_climate_sensitive'
          : 'ID,is_climate_sensitive,predicted_probability,risk_tier,location,deathdate',
      ];
      for (const r of pipeline.testPredictions) {
        if (mode === 'binary') {
          lines.push(`${r.ID},${r.predictedLabel}`);
        } else {
          const safeLoc = `"${r.location.replace(/"/g, '""')}"`;
          lines.push(
            `${r.ID},${r.predictedLabel},${r.probability.toFixed(6)},${r.riskTier},${safeLoc},${r.deathdate}`,
          );
        }
      }
      res.setHeader('Content-Type', 'text/csv; charset=utf-8');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="climasens_test_predictions_${pipeline.config.algorithm}.csv"`,
      );
      res.send(lines.join('\n'));
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to export CSV.',
      });
    }
  });

  // 6. Single-Record What-If Prediction + Feature Attribution
  app.post('/api/ml/predict', (req, res) => {
    try {
      const input = req.body as SinglePredictInput;
      if (
        typeof input?.age !== 'number' ||
        typeof input?.avg_temperature !== 'number' ||
        typeof input?.max_temperature !== 'number' ||
        typeof input?.min_temperature !== 'number' ||
        typeof input?.precipitation !== 'number'
      ) {
        res.status(400).json({ error: 'Invalid numeric input parameters for prediction.' });
        return;
      }
      const prediction = predictSingleRecord(input);
      res.json(prediction);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Prediction failed.',
      });
    }
  });

  // 6b. Batch Record Prediction Endpoint for Local Service Integrations (up to 500 records)
  app.post('/api/ml/batch-predict', (req, res) => {
    try {
      const body = (req.body || {}) as { records?: SinglePredictInput[] };
      if (!Array.isArray(body.records) || body.records.length === 0) {
        res.status(400).json({ error: 'Request body must provide a non-empty "records" array.' });
        return;
      }
      if (body.records.length > 500) {
        res.status(400).json({ error: 'Batch limit is 500 records per request.' });
        return;
      }
      const predictions = body.records.map((rec, index) => {
        if (
          typeof rec?.age !== 'number' ||
          typeof rec?.avg_temperature !== 'number' ||
          typeof rec?.max_temperature !== 'number' ||
          typeof rec?.min_temperature !== 'number' ||
          typeof rec?.precipitation !== 'number'
        ) {
          throw new Error(`Invalid numeric fields at record index ${index}.`);
        }
        return predictSingleRecord(rec);
      });
      res.json({ count: predictions.length, predictions });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Batch prediction failed.',
      });
    }
  });

  // 7. Server-Side Gemini AI Epidemiological & Climate Analysis (JSON + Retries)
  app.post('/api/ai/analyze', async (req, res) => {
    try {
      const { question, focusRecord } = (req.body || {}) as {
        question?: string;
        focusRecord?: Record<string, unknown>;
      };

      const ai = getGeminiClient();
      const { systemInstruction, contents } = buildAiAnalysisPayload(question, focusRecord);
      const result = await callGeminiWithRetry(ai, systemInstruction, contents);
      res.json({ analysis: result.text, model: result.model });
    } catch (err) {
      const info = extractReadableGeminiError(err);
      res.status(info.status >= 400 && info.status < 600 ? info.status : 500).json({
        error: info.message,
      });
    }
  });

  // 7b. Streaming SSE Gemini AI Analysis for Immediate Progressive Output
  app.post('/api/ai/analyze-stream', async (req, res) => {
    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');

    const sendEvent = (payload: Record<string, unknown>) => {
      if (!res.writableEnded) {
        res.write(`data: ${JSON.stringify(payload)}\n\n`);
      }
    };

    try {
      const { question, focusRecord } = (req.body || {}) as {
        question?: string;
        focusRecord?: Record<string, unknown>;
      };
      const ai = getGeminiClient();
      const { systemInstruction, contents } = buildAiAnalysisPayload(question, focusRecord);

      const attempts: Array<{ model: string; thinkingLevel: ThinkingLevel; delayMs: number }> = [
        { model: 'gemini-4-hydrogen', thinkingLevel: ThinkingLevel.LOW, delayMs: 0 },
        { model: 'gemini-4-hydrogen', thinkingLevel: ThinkingLevel.LOW, delayMs: 900 },
        { model: 'gemini-3.1-flash-lite', thinkingLevel: ThinkingLevel.MINIMAL, delayMs: 1200 },
      ];

      let streamedText = '';
      let usedModel = 'gemini-4-hydrogen';
      let lastErr: unknown = null;

      for (const attempt of attempts) {
        if (attempt.delayMs > 0) await sleep(attempt.delayMs);
        try {
          const stream = await ai.models.generateContentStream({
            model: attempt.model,
            contents,
            config: {
              systemInstruction,
              thinkingConfig: { thinkingLevel: attempt.thinkingLevel },
            },
          });
          usedModel = attempt.model;
          for await (const chunk of stream) {
            const delta = chunk.text || '';
            if (delta) {
              streamedText += delta;
              sendEvent({ chunk: delta, model: usedModel });
            }
          }
          if (streamedText.trim().length > 0) {
            sendEvent({ done: true, model: usedModel });
            res.end();
            return;
          }
          lastErr = new Error('Gemini returned an empty stream.');
        } catch (err) {
          lastErr = err;
          if (streamedText.trim().length > 0) {
            // Partial stream already delivered; close cleanly
            sendEvent({ done: true, model: usedModel });
            res.end();
            return;
          }
          const info = extractReadableGeminiError(err);
          if (!info.transient) {
            throw err;
          }
        }
      }

      throw lastErr || new Error('Gemini AI service unavailable after retries.');
    } catch (err) {
      const info = extractReadableGeminiError(err);
      sendEvent({ error: info.message, status: info.status });
      res.end();
    }
  });

  // Vite dev middleware vs production static serving
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(process.cwd(), 'dist');
    const publicAssetsPath = path.resolve(process.cwd(), 'public/assets');
    if (fs.existsSync(publicAssetsPath)) {
      app.use('/assets', express.static(publicAssetsPath));
    }
    if (fs.existsSync(distPath)) {
      app.use(express.static(distPath));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distPath, 'index.html'));
      });
    } else {
      app.get('*', (_req, res) => {
        res.status(503).send(
          'Production build directory (dist/) not found. Run "npm run build" before starting in production mode.',
        );
      });
    }
  }

  const server = app.listen(PORT, HOST, () => {
    const modeLabel = process.env.NODE_ENV === 'production' ? 'production' : 'development';
    console.log(`ClimaSens ML local service (${modeLabel}) listening on http://${HOST}:${PORT}`);
  });

  const shutdown = (signal: string) => {
    console.log(`Received ${signal}; shutting down ClimaSens ML service gracefully...`);
    server.close(() => {
      process.exit(0);
    });
    setTimeout(() => process.exit(0), 5000).unref();
  };

  process.on('SIGINT', () => shutdown('SIGINT'));
  process.on('SIGTERM', () => shutdown('SIGTERM'));
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
