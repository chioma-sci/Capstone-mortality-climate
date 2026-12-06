import fs from 'fs';
import path from 'path';
import type {
  ClimateDictionaryEntry,
  CoreDictionaryEntry,
  RawMortalityRecord,
} from '../types/ml.ts';

export function parseCSVText(rawText: string): Array<Record<string, string>> {
  const raw = rawText.trim();
  if (!raw) return [];
  const lines = raw.split(/\r?\n/);
  if (lines.length === 0) return [];

  const parseRow = (line: string): string[] => {
    const out: string[] = [];
    let current = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          current += '"';
          i++;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === ',' && !inQuotes) {
        out.push(current.trim());
        current = '';
      } else {
        current += ch;
      }
    }
    out.push(current.trim());
    return out;
  };

  const headers = parseRow(lines[0]).map((h) => h.replace(/^\uFEFF/, '').trim());
  const rows: Array<Record<string, string>> = [];
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const values = parseRow(lines[i]);
    const record: Record<string, string> = {};
    for (let j = 0; j < headers.length; j++) {
      record[headers[j]] = values[j] ?? '';
    }
    rows.push(record);
  }
  return rows;
}

function parseCSVLines(filePath: string): Array<Record<string, string>> {
  return parseCSVText(fs.readFileSync(filePath, 'utf8'));
}

function toRecord(row: Record<string, string>, isTrain: boolean): RawMortalityRecord {
  const rec: RawMortalityRecord = {
    ID: row.ID,
    zone: row.zone || 'Rural',
    gender: row.gender || 'Male',
    deathdate: row.deathdate,
    age: Number.parseFloat(row.age) || 0,
    avg_temperature: Number.parseFloat(row.avg_temperature) || 22,
    max_temperature: Number.parseFloat(row.max_temperature) || 26,
    min_temperature: Number.parseFloat(row.min_temperature) || 18,
    precipitation: Number.parseFloat(row.precipitation) || 0,
    latitude: Number.parseFloat(row.latitude) || 0.6,
    longitude: Number.parseFloat(row.longitude) || 33.4,
    location: row.location || 'Unknown, Uganda',
  };
  if (isTrain && row.is_climate_sensitive !== undefined && row.is_climate_sensitive !== '') {
    rec.is_climate_sensitive = Number.parseInt(row.is_climate_sensitive, 10);
  }
  return rec;
}

export interface LoadedDatasets {
  train: RawMortalityRecord[];
  test: RawMortalityRecord[];
  coreDictionary: CoreDictionaryEntry[];
  climateDictionary: ClimateDictionaryEntry[];
}

export const SUPPLEMENTAL_CLIMATE_FEATURES = [
  'rain_sum_7d',
  'rain_sum_30d',
  'rain_sum_90d',
  'rain_days_30d',
  'max_daily_rain_30d',
  'tavg_7d',
  'tavg_30d',
  'tavg_90d',
  'tmax_30d',
  'tmin_30d',
  'hot_days_30d',
  'temp_range_mean_30d',
  'ndvi_30d',
  'ndvi_90d',
  'elevation',
  'slope',
] as const;

export type SupplementalClimateKey = (typeof SUPPLEMENTAL_CLIMATE_FEATURES)[number];

const COMPUTED_ROLLING_FEATURES = new Set<string>([
  'rain_sum_7d',
  'rain_sum_30d',
  'rain_sum_90d',
  'rain_days_30d',
  'max_daily_rain_30d',
  'tavg_7d',
  'tavg_30d',
  'tavg_90d',
  'tmax_30d',
  'tmin_30d',
  'hot_days_30d',
  'temp_range_mean_30d',
]);

let cachedDatasets: LoadedDatasets | null = null;
let supplementalById = new Map<string, Partial<Record<SupplementalClimateKey, number>>>();
let supplementalColumns = new Set<string>();

export function loadDatasets(): LoadedDatasets {
  if (cachedDatasets) {
    // Keep climateDictionary synced with live supplemental merge flags
    return {
      ...cachedDatasets,
      climateDictionary: cachedDatasets.climateDictionary.map((entry) => ({
        ...entry,
        merged_from_csv: supplementalColumns.has(entry.feature_name),
      })),
    };
  }

  const baseDir = path.resolve(process.cwd(), 'public/assets/aistudio');
  const trainRows = parseCSVLines(path.join(baseDir, 'Train__1__2a7534c1.csv'));
  const testRows = parseCSVLines(path.join(baseDir, 'Test_95d616ac.csv'));
  const coreDictRows = parseCSVLines(path.join(baseDir, 'data_dictionary_ae25d6af.csv'));
  const climateDictRows = parseCSVLines(
    path.join(baseDir, 'downloaded_climate_features_data_dictionary_e9b7730d.csv'),
  );

  const train = trainRows.map((r) => toRecord(r, true));
  const test = testRows.map((r) => toRecord(r, false));

  const coreDictionary: CoreDictionaryEntry[] = coreDictRows.map((r) => ({
    column_name: r.column_name,
    description: r.description,
  }));

  const climateDictionary: ClimateDictionaryEntry[] = climateDictRows.map((r) => ({
    feature_name: r.feature_name,
    description: r.description,
    unit: r.unit,
    source_dataset: r.source_dataset,
    computed_in_pipeline: COMPUTED_ROLLING_FEATURES.has(r.feature_name),
    merged_from_csv: supplementalColumns.has(r.feature_name),
  }));

  cachedDatasets = { train, test, coreDictionary, climateDictionary };
  return cachedDatasets;
}

export function getSupplementalClimateRecord(
  id: string,
): Partial<Record<SupplementalClimateKey, number>> | undefined {
  return supplementalById.get(id);
}

export function getSupplementalStatus(): {
  mergedRowCount: number;
  trainMatched: number;
  testMatched: number;
  activeColumns: string[];
} {
  const { train, test } = loadDatasets();
  let trainMatched = 0;
  let testMatched = 0;
  for (const r of train) {
    if (supplementalById.has(r.ID)) trainMatched++;
  }
  for (const r of test) {
    if (supplementalById.has(r.ID)) testMatched++;
  }
  return {
    mergedRowCount: supplementalById.size,
    trainMatched,
    testMatched,
    activeColumns: Array.from(supplementalColumns),
  };
}

export function mergeSupplementalClimateCSV(csvText: string): {
  mergedRowCount: number;
  trainMatched: number;
  testMatched: number;
  activeColumns: string[];
} {
  const rows = parseCSVText(csvText);
  if (rows.length === 0) {
    throw new Error('Uploaded CSV contains no data rows.');
  }
  if (!('ID' in rows[0])) {
    throw new Error('Supplemental climate CSV must include an "ID" column matching Train/Test IDs.');
  }

  const allowedSet = new Set<string>(SUPPLEMENTAL_CLIMATE_FEATURES);
  const foundCols = Object.keys(rows[0]).filter((k) => allowedSet.has(k));
  if (foundCols.length === 0) {
    throw new Error(
      'CSV does not contain any recognized features from downloaded_climate_features_data_dictionary.csv.',
    );
  }

  const nextMap = new Map<string, Partial<Record<SupplementalClimateKey, number>>>();
  for (const row of rows) {
    const id = (row.ID || '').trim();
    if (!id) continue;
    const obj: Partial<Record<SupplementalClimateKey, number>> = {};
    for (const col of foundCols) {
      const val = Number.parseFloat(row[col]);
      if (Number.isFinite(val)) {
        obj[col as SupplementalClimateKey] = val;
      }
    }
    if (Object.keys(obj).length > 0) {
      nextMap.set(id, obj);
    }
  }

  if (nextMap.size === 0) {
    throw new Error('No valid numeric climate rows were found in the uploaded CSV.');
  }

  supplementalById = nextMap;
  supplementalColumns = new Set(foundCols);
  return getSupplementalStatus();
}

export function resetSupplementalClimate(): void {
  supplementalById = new Map();
  supplementalColumns = new Set();
}
