# ClimaSens ML — Local Deployment Service

Self-contained climate-sensitive mortality modeling, risk simulation, and epidemiological surveillance service built on Node.js 22+ and React. All datasets (`Train__1__2a7534c1.csv`, `Test_95d616ac.csv`, `data_dictionary_ae25d6af.csv`, `downloaded_climate_features_data_dictionary_e9b7730d.csv`) are bundled locally under `public/assets/aistudio/` so every machine learning and analytics feature runs 100% locally offline.

## Requirements

- **Node.js 22.18+** (uses native TypeScript stripping for `node server.ts`, verified on `v22.23.5`)
- Or **Docker + Docker Compose**
- Optional: `GEMINI_API_KEY` in `.env` if you want to enable the Gemini AI Epidemiologist synthesis endpoints (`/api/ai/analyze`, `/api/ai/analyze-stream`).

## Option 1: Direct Local Node Service

```bash
cp .env.example .env
npm install
npm run build
npm run start:local
```

Or run the one-step launcher script:

```bash
chmod +x scripts/start-local.sh
./scripts/start-local.sh
```

The service listens on `http://0.0.0.0:3000` (override `PORT` or `HOST` in `.env`).

## Option 2: Docker Compose Service

```bash
docker compose up -d --build
```

Check container readiness:

```bash
curl http://localhost:3000/api/health
```

Persisted model settings (`model-config.json`) and uploaded supplemental climate CSVs (`supplemental-climate.csv`) are saved in `./local_state` and automatically restored across restarts.

## Option 3: Linux `systemd` Background Service

```ini
[Unit]
Description=ClimaSens ML Local Service
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/climasens-ml
Environment=NODE_ENV=production
Environment=PORT=3000
EnvironmentFile=/opt/climasens-ml/.env
ExecStart=/usr/bin/node /opt/climasens-ml/server.ts
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

## Service Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Readiness check returning active model ROC-AUC, dataset counts, uptime, and state directory |
| `GET` | `/api/dataset/summary` | Full cohort distributions, spatial bounds, Train-vs-Test drift, rolling weather stats, and dictionaries |
| `GET` | `/api/dataset/train-records` | Paginated search & filter over all 3,146 labeled training records |
| `POST` | `/api/dataset/merge-climate` | Merge supplemental climate/satellite CSV keyed by `ID` (`ndvi_30d`, `elevation`, etc.) & retrain |
| `POST` | `/api/dataset/reset-climate` | Revert supplemental climate overrides back to built-in rolling windows |
| `GET` | `/api/ml/status` | Active cross-validated model metrics, feature importances, and test summary |
| `POST` | `/api/ml/train` | Retrain GBDT / Random Forest / Logistic Regression with custom hyperparameters & CV strategy |
| `GET` | `/api/ml/test-predictions` | Paginated scored predictions across all 1,030 test records |
| `GET` | `/api/ml/export-csv` | Download scored test predictions CSV |
| `POST` | `/api/ml/predict` | Single-record real-time risk inference & local feature attributions |
| `POST` | `/api/ml/batch-predict` | Batch JSON inference endpoint (up to 500 records per request) |
| `POST` | `/api/ai/analyze-stream` | Streaming SSE epidemiological synthesis (requires `GEMINI_API_KEY`) |
