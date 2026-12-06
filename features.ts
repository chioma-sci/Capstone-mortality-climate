import type {
  DatasetSummary,
  FeatureGroupConfig,
  FeatureGroupName,
  FeatureStatRow,
  RawMortalityRecord,
  SinglePredictInput,
  TrainRecordItem,
} from '../types/ml.ts';
import {
  getSupplementalClimateRecord,
  getSupplementalStatus,
  loadDatasets,
} from './dataLoader.ts';

export interface FeatureSpec {
  key: string;
  label: string;
  group: FeatureGroupName;
  requiresSupplementalColumn?: string;
}

export const ALL_FEATURE_SPECS: FeatureSpec[] = [
  // Demographics
  { key: 'age', label: 'Age (Years)', group: 'Demographics' },
  { key: 'age_log1p', label: 'Log Age ln(1 + Age)', group: 'Demographics' },
  { key: 'is_infant', label: 'Infant Indicator (Age <= 1)', group: 'Demographics' },
  { key: 'is_under5', label: 'Under-5 Indicator (Age <= 5)', group: 'Demographics' },
  { key: 'is_elderly', label: 'Elderly Indicator (Age >= 65)', group: 'Demographics' },
  { key: 'is_rural', label: 'Rural Zone Indicator', group: 'Demographics' },
  { key: 'is_female', label: 'Female Gender Indicator', group: 'Demographics' },
  // Instant Weather
  { key: 'avg_temperature', label: 'Daily Avg Temperature (°C)', group: 'Instant Weather' },
  { key: 'max_temperature', label: 'Daily Max Temperature (°C)', group: 'Instant Weather' },
  { key: 'min_temperature', label: 'Daily Min Temperature (°C)', group: 'Instant Weather' },
  { key: 'precipitation', label: 'Daily Precipitation (mm)', group: 'Instant Weather' },
  { key: 'precip_log1p', label: 'Log Precipitation ln(1 + mm)', group: 'Instant Weather' },
  { key: 'temp_range', label: 'Diurnal Temp Range (°C)', group: 'Instant Weather' },
  { key: 'heat_stress_index', label: 'Thermal Stress Index', group: 'Instant Weather' },
  // Rolling Climate (CHIRPS / ERA5-aligned 7d/30d/90d windows)
  { key: 'rain_sum_7d', label: 'Rolling 7d Rainfall Sum (mm)', group: 'Rolling Climate' },
  { key: 'rain_sum_30d', label: 'Rolling 30d Rainfall Sum (mm)', group: 'Rolling Climate' },
  { key: 'rain_sum_90d', label: 'Rolling 90d Rainfall Sum (mm)', group: 'Rolling Climate' },
  { key: 'rain_days_30d', label: 'Wet Days >1mm (30d)', group: 'Rolling Climate' },
  { key: 'max_daily_rain_30d', label: 'Peak Daily Rainfall (30d mm)', group: 'Rolling Climate' },
  { key: 'tavg_7d', label: 'Rolling 7d Mean Temp (°C)', group: 'Rolling Climate' },
  { key: 'tavg_30d', label: 'Rolling 30d Mean Temp (°C)', group: 'Rolling Climate' },
  { key: 'tavg_90d', label: 'Rolling 90d Mean Temp (°C)', group: 'Rolling Climate' },
  { key: 'tmax_30d', label: 'Rolling 30d Max Temp (°C)', group: 'Rolling Climate' },
  { key: 'tmin_30d', label: 'Rolling 30d Min Temp (°C)', group: 'Rolling Climate' },
  { key: 'hot_days_30d', label: 'Hot Days >35°C (30d)', group: 'Rolling Climate' },
  { key: 'warm_days_30d', label: 'Warm Days >30°C (30d)', group: 'Rolling Climate' },
  { key: 'temp_range_mean_30d', label: '30d Mean Diurnal Range (°C)', group: 'Rolling Climate' },
  // Spatial & Temporal
  { key: 'latitude', label: 'Latitude (°N)', group: 'Spatial & Temporal' },
  { key: 'longitude', label: 'Longitude (°E)', group: 'Spatial & Temporal' },
  { key: 'dist_lake_victoria', label: 'Dist. to Lake Basin (deg)', group: 'Spatial & Temporal' },
  { key: 'month_sin', label: 'Seasonal Month (sin)', group: 'Spatial & Temporal' },
  { key: 'month_cos', label: 'Seasonal Month (cos)', group: 'Spatial & Temporal' },
  { key: 'year_norm', label: 'Observation Year (Normalized)', group: 'Spatial & Temporal' },
  // Optional Satellite & Terrain (Activated automatically when merged by ID)
  {
    key: 'ndvi_30d',
    label: 'MODIS NDVI Median (30d)',
    group: 'Satellite & Terrain',
    requiresSupplementalColumn: 'ndvi_30d',
  },
  {
    key: 'ndvi_90d',
    label: 'MODIS NDVI Median (90d)',
    group: 'Satellite & Terrain',
    requiresSupplementalColumn: 'ndvi_90d',
  },
  {
    key: 'elevation',
    label: 'SRTM Elevation (m ASL)',
    group: 'Satellite & Terrain',
    requiresSupplementalColumn: 'elevation',
  },
  {
    key: 'slope',
    label: 'SRTM Terrain Slope (deg)',
    group: 'Satellite & Terrain',
    requiresSupplementalColumn: 'slope',
  },
];

interface DailyWeatherObs {
  dayNum: number;
  avgTemp: number;
  maxTemp: number;
  minTemp: number;
  precip: number;
  tempRange: number;
}

const MS_PER_DAY = 86_400_000;

export function dateToDayNumber(dateStr: string): number {
  const parsed = Date.parse(dateStr);
  if (Number.isNaN(parsed)) return Math.floor(Date.parse('2015-01-01') / MS_PER_DAY);
  return Math.floor(parsed / MS_PER_DAY);
}

let cachedTimeline: DailyWeatherObs[] | null = null;
let cachedTrainFeatureMaps: Array<Record<string, number>> | null = null;
let cachedTestFeatureMaps: Array<Record<string, number>> | null = null;
let cachedSummary: DatasetSummary | null = null;

export function invalidateFeatureCaches(): void {
  cachedTrainFeatureMaps = null;
  cachedTestFeatureMaps = null;
  cachedSummary = null;
}

function getWeatherTimeline(): DailyWeatherObs[] {
  if (cachedTimeline) return cachedTimeline;
  const { train, test } = loadDatasets();
  const byDay = new Map<
    number,
    { sumAvg: number; sumMax: number; sumMin: number; sumPrecip: number; count: number }
  >();

  for (const r of [...train, ...test]) {
    const d = dateToDayNumber(r.deathdate);
    const cur = byDay.get(d) || {
      sumAvg: 0,
      sumMax: 0,
      sumMin: 0,
      sumPrecip: 0,
      count: 0,
    };
    cur.sumAvg += r.avg_temperature;
    cur.sumMax += r.max_temperature;
    cur.sumMin += r.min_temperature;
    cur.sumPrecip += r.precipitation;
    cur.count += 1;
    byDay.set(d, cur);
  }

  const timeline: DailyWeatherObs[] = [];
  for (const [dayNum, agg] of byDay.entries()) {
    const avgTemp = agg.sumAvg / agg.count;
    const maxTemp = agg.sumMax / agg.count;
    const minTemp = agg.sumMin / agg.count;
    const precip = agg.sumPrecip / agg.count;
    timeline.push({
      dayNum,
      avgTemp,
      maxTemp,
      minTemp,
      precip,
      tempRange: maxTemp - minTemp,
    });
  }
  timeline.sort((a, b) => a.dayNum - b.dayNum);
  cachedTimeline = timeline;
  return timeline;
}

function lowerBound(timeline: DailyWeatherObs[], targetDay: number): number {
  let lo = 0;
  let hi = timeline.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (timeline[mid].dayNum < targetDay) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function computeRollingWindowStats(
  dayNum: number,
  fallbackAvg: number,
  fallbackMax: number,
  fallbackMin: number,
  fallbackPrecip: number,
) {
  const timeline = getWeatherTimeline();
  const endIdx = lowerBound(timeline, dayNum + 1); // exclusive index of <= dayNum

  const aggregateWindow = (windowDays: number) => {
    const startDay = dayNum - windowDays;
    const startIdx = lowerBound(timeline, startDay);
    let count = 0;
    let sumAvg = 0;
    let sumPrecip = 0;
    let sumRange = 0;
    let wetDays = 0;
    let hotDays35 = 0;
    let warmDays30 = 0;
    let maxRain = fallbackPrecip;
    let maxT = fallbackMax;
    let minT = fallbackMin;

    for (let i = startIdx; i < endIdx; i++) {
      const obs = timeline[i];
      count++;
      sumAvg += obs.avgTemp;
      sumPrecip += obs.precip;
      sumRange += obs.tempRange;
      if (obs.precip > 1.0) wetDays++;
      if (obs.maxTemp > 35.0) hotDays35++;
      if (obs.maxTemp > 30.0) warmDays30++;
      if (obs.precip > maxRain) maxRain = obs.precip;
      if (obs.maxTemp > maxT) maxT = obs.maxTemp;
      if (obs.minTemp < minT) minT = obs.minTemp;
    }

    if (count === 0) {
      return {
        meanTemp: fallbackAvg,
        rainSum: fallbackPrecip * windowDays,
        wetDaysProp: fallbackPrecip > 1 ? windowDays : 0,
        hotDaysProp: fallbackMax > 35 ? windowDays : 0,
        warmDaysProp: fallbackMax > 30 ? windowDays : 0,
        maxRain: fallbackPrecip,
        maxTemp: fallbackMax,
        minTemp: fallbackMin,
        meanRange: fallbackMax - fallbackMin,
      };
    }

    return {
      meanTemp: sumAvg / count,
      rainSum: (sumPrecip / count) * windowDays,
      wetDaysProp: (wetDays / count) * windowDays,
      hotDaysProp: (hotDays35 / count) * windowDays,
      warmDaysProp: (warmDays30 / count) * windowDays,
      maxRain,
      maxTemp: maxT,
      minTemp: minT,
      meanRange: sumRange / count,
    };
  };

  const w7 = aggregateWindow(7);
  const w30 = aggregateWindow(30);
  const w90 = aggregateWindow(90);

  return {
    rain_sum_7d: w7.rainSum,
    rain_sum_30d: w30.rainSum,
    rain_sum_90d: w90.rainSum,
    rain_days_30d: w30.wetDaysProp,
    max_daily_rain_30d: w30.maxRain,
    tavg_7d: w7.meanTemp,
    tavg_30d: w30.meanTemp,
    tavg_90d: w90.meanTemp,
    tmax_30d: w30.maxTemp,
    tmin_30d: w30.minTemp,
    hot_days_30d: w30.hotDaysProp,
    warm_days_30d: w30.warmDaysProp,
    temp_range_mean_30d: w30.meanRange,
  };
}

export function extractFeatureMap(
  record: Pick<
    RawMortalityRecord,
    | 'age'
    | 'zone'
    | 'gender'
    | 'deathdate'
    | 'avg_temperature'
    | 'max_temperature'
    | 'min_temperature'
    | 'precipitation'
    | 'latitude'
    | 'longitude'
  > & {
    ID?: string;
    ndvi_30d?: number;
    ndvi_90d?: number;
    elevation?: number;
    slope?: number;
  },
): Record<string, number> {
  const age = Math.max(0, record.age);
  const tempRange = Math.max(0, record.max_temperature - record.min_temperature);
  const dayNum = dateToDayNumber(record.deathdate);

  const parts = record.deathdate.split('-');
  const year = Number.parseInt(parts[0] || '2015', 10) || 2015;
  const month = Number.parseInt(parts[1] || '6', 10) || 6;
  const angle = ((month - 1) / 12) * Math.PI * 2;

  const rolling = computeRollingWindowStats(
    dayNum,
    record.avg_temperature,
    record.max_temperature,
    record.min_temperature,
    record.precipitation,
  );

  // Merge exact external CSV features by ID if provided
  const sup = record.ID ? getSupplementalClimateRecord(record.ID) : undefined;

  // Approximate distance from Jinja / Lake Victoria northern shore (0.42N, 33.20E)
  const dLat = record.latitude - 0.42;
  const dLon = record.longitude - 33.20;
  const distLake = Math.sqrt(dLat * dLat + dLon * dLon);

  return {
    age,
    age_log1p: Math.log1p(age),
    is_infant: age <= 1 ? 1 : 0,
    is_under5: age <= 5 ? 1 : 0,
    is_elderly: age >= 65 ? 1 : 0,
    is_rural: record.zone === 'Rural' ? 1 : 0,
    is_female: record.gender === 'Female' ? 1 : 0,
    avg_temperature: record.avg_temperature,
    max_temperature: record.max_temperature,
    min_temperature: record.min_temperature,
    precipitation: record.precipitation,
    precip_log1p: Math.log1p(Math.max(0, record.precipitation)),
    temp_range: tempRange,
    heat_stress_index: record.avg_temperature + 0.35 * tempRange,
    rain_sum_7d: sup?.rain_sum_7d ?? rolling.rain_sum_7d,
    rain_sum_30d: sup?.rain_sum_30d ?? rolling.rain_sum_30d,
    rain_sum_90d: sup?.rain_sum_90d ?? rolling.rain_sum_90d,
    rain_days_30d: sup?.rain_days_30d ?? rolling.rain_days_30d,
    max_daily_rain_30d: sup?.max_daily_rain_30d ?? rolling.max_daily_rain_30d,
    tavg_7d: sup?.tavg_7d ?? rolling.tavg_7d,
    tavg_30d: sup?.tavg_30d ?? rolling.tavg_30d,
    tavg_90d: sup?.tavg_90d ?? rolling.tavg_90d,
    tmax_30d: sup?.tmax_30d ?? rolling.tmax_30d,
    tmin_30d: sup?.tmin_30d ?? rolling.tmin_30d,
    hot_days_30d: sup?.hot_days_30d ?? rolling.hot_days_30d,
    warm_days_30d: rolling.warm_days_30d,
    temp_range_mean_30d: sup?.temp_range_mean_30d ?? rolling.temp_range_mean_30d,
    latitude: record.latitude,
    longitude: record.longitude,
    dist_lake_victoria: distLake,
    month_sin: Math.sin(angle),
    month_cos: Math.cos(angle),
    year_norm: (year - 2007) / 15,
    ndvi_30d: record.ndvi_30d ?? sup?.ndvi_30d ?? 0.55,
    ndvi_90d: record.ndvi_90d ?? sup?.ndvi_90d ?? 0.55,
    elevation: record.elevation ?? sup?.elevation ?? 1140,
    slope: record.slope ?? sup?.slope ?? 1.8,
  };
}

export function getActiveFeatureSpecs(groups: FeatureGroupConfig): FeatureSpec[] {
  const supCols = new Set(getSupplementalStatus().activeColumns);
  return ALL_FEATURE_SPECS.filter((spec) => {
    if (spec.requiresSupplementalColumn && !supCols.has(spec.requiresSupplementalColumn)) {
      return false;
    }
    if (spec.group === 'Demographics') return groups.demographics;
    if (spec.group === 'Instant Weather') return groups.instantWeather;
    if (spec.group === 'Rolling Climate') return groups.rollingClimate;
    if (spec.group === 'Spatial & Temporal') return groups.spatialTemporal;
    if (spec.group === 'Satellite & Terrain') {
      return groups.rollingClimate || groups.spatialTemporal;
    }
    return true;
  });
}

export interface PreparedMatrix {
  X: Float64Array[];
  y: Uint8Array;
  locations: string[];
  years: number[];
  featureSpecs: FeatureSpec[];
  rawRecords: RawMortalityRecord[];
}

export function getCachedFeatureMaps() {
  const { train, test } = loadDatasets();
  if (!cachedTrainFeatureMaps) {
    cachedTrainFeatureMaps = train.map((r) => extractFeatureMap(r));
  }
  if (!cachedTestFeatureMaps) {
    cachedTestFeatureMaps = test.map((r) => extractFeatureMap(r));
  }
  return {
    train,
    test,
    trainMaps: cachedTrainFeatureMaps,
    testMaps: cachedTestFeatureMaps,
  };
}

export function buildFeatureMatrix(groups: FeatureGroupConfig): {
  train: PreparedMatrix;
  testX: Float64Array[];
  testRecords: RawMortalityRecord[];
} {
  let specs = getActiveFeatureSpecs(groups);
  if (specs.length === 0) {
    specs = ALL_FEATURE_SPECS.filter((s) => s.group === 'Demographics');
  }

  const { train, test, trainMaps, testMaps } = getCachedFeatureMaps();

  const X: Float64Array[] = new Array(train.length);
  const y = new Uint8Array(train.length);
  const locations: string[] = new Array(train.length);
  const years: number[] = new Array(train.length);

  for (let i = 0; i < train.length; i++) {
    const map = trainMaps[i];
    const row = new Float64Array(specs.length);
    for (let j = 0; j < specs.length; j++) {
      row[j] = map[specs[j].key] ?? 0;
    }
    X[i] = row;
    y[i] = train[i].is_climate_sensitive === 1 ? 1 : 0;
    locations[i] = train[i].location;
    years[i] = Number.parseInt(train[i].deathdate.slice(0, 4), 10) || 2015;
  }

  const testX: Float64Array[] = new Array(test.length);
  for (let i = 0; i < test.length; i++) {
    const map = testMaps[i];
    const row = new Float64Array(specs.length);
    for (let j = 0; j < specs.length; j++) {
      row[j] = map[specs[j].key] ?? 0;
    }
    testX[i] = row;
  }

  return {
    train: { X, y, locations, years, featureSpecs: specs, rawRecords: train },
    testX,
    testRecords: test,
  };
}

export function buildSingleVector(
  input: SinglePredictInput,
  specs: FeatureSpec[],
): { vector: Float64Array; featureMap: Record<string, number> } {
  const map = extractFeatureMap({
    age: input.age,
    zone: input.zone,
    gender: input.gender,
    deathdate: input.deathdate,
    avg_temperature: input.avg_temperature,
    max_temperature: input.max_temperature,
    min_temperature: input.min_temperature,
    precipitation: input.precipitation,
    latitude: input.latitude,
    longitude: input.longitude,
    ndvi_30d: input.ndvi_30d,
    ndvi_90d: input.ndvi_90d,
    elevation: input.elevation,
    slope: input.slope,
  });
  const vector = new Float64Array(specs.length);
  for (let j = 0; j < specs.length; j++) {
    vector[j] = map[specs[j].key] ?? 0;
  }
  return { vector, featureMap: map };
}

function computeStatsFromMaps(
  keys: string[],
  train: RawMortalityRecord[],
  trainMaps: Array<Record<string, number>>,
): FeatureStatRow[] {
  return keys.map((key) => {
    const allVals: number[] = [];
    const posVals: number[] = [];
    const negVals: number[] = [];
    for (let i = 0; i < train.length; i++) {
      const val = trainMaps[i][key] ?? 0;
      allVals.push(val);
      if (train[i].is_climate_sensitive === 1) posVals.push(val);
      else negVals.push(val);
    }
    const mean = allVals.reduce((s, v) => s + v, 0) / Math.max(1, allVals.length);
    const variance =
      allVals.reduce((s, v) => s + (v - mean) * (v - mean), 0) / Math.max(1, allVals.length);
    return {
      feature: key,
      posMean: posVals.reduce((s, v) => s + v, 0) / Math.max(1, posVals.length),
      negMean: negVals.reduce((s, v) => s + v, 0) / Math.max(1, negVals.length),
      min: Math.min(...allVals),
      max: Math.max(...allVals),
      std: Math.sqrt(variance),
    };
  });
}

export function getDatasetSummary(): DatasetSummary {
  if (cachedSummary) return cachedSummary;
  const { coreDictionary, climateDictionary } = loadDatasets();
  const { train, test, trainMaps } = getCachedFeatureMaps();
  const supplementalStatus = getSupplementalStatus();

  const trainPos = train.filter((r) => r.is_climate_sensitive === 1).length;
  const trainNeg = train.length - trainPos;

  const trainDates = train.map((r) => r.deathdate).sort();
  const testDates = test.map((r) => r.deathdate).sort();

  const trainLocSet = new Set(train.map((r) => r.location));
  const testLocSet = new Set(test.map((r) => r.location));
  let overlapLocs = 0;
  for (const loc of testLocSet) {
    if (trainLocSet.has(loc)) overlapLocs++;
  }

  // Exact spatial bounding box across Train + Test
  const allCombined = [...train, ...test];
  let minLat = Infinity;
  let maxLat = -Infinity;
  let minLon = Infinity;
  let maxLon = -Infinity;
  for (const r of allCombined) {
    if (r.latitude < minLat) minLat = r.latitude;
    if (r.latitude > maxLat) maxLat = r.latitude;
    if (r.longitude < minLon) minLon = r.longitude;
    if (r.longitude > maxLon) maxLon = r.longitude;
  }

  // Age buckets
  const ageLabels = ['0–1 yr', '1–5 yr', '5–18 yr', '18–45 yr', '45–65 yr', '65+ yr'];
  const ageMap = new Map<string, { total: number; positive: number }>();
  for (const b of ageLabels) ageMap.set(b, { total: 0, positive: 0 });
  for (const r of train) {
    const a = r.age;
    const b =
      a <= 1
        ? '0–1 yr'
        : a <= 5
          ? '1–5 yr'
          : a <= 18
            ? '5–18 yr'
            : a <= 45
              ? '18–45 yr'
              : a <= 65
                ? '45–65 yr'
                : '65+ yr';
    const cur = ageMap.get(b)!;
    cur.total++;
    if (r.is_climate_sensitive === 1) cur.positive++;
  }
  const ageDistribution = ageLabels.map((bucket) => {
    const d = ageMap.get(bucket)!;
    return {
      bucket,
      total: d.total,
      positive: d.positive,
      negative: d.total - d.positive,
      rate: d.total > 0 ? d.positive / d.total : 0,
    };
  });

  // Zone breakdown
  const zones = Array.from(new Set([...train.map((r) => r.zone), ...test.map((r) => r.zone)]));
  const zoneBreakdown = zones.map((zone) => {
    const tr = train.filter((r) => r.zone === zone);
    const te = test.filter((r) => r.zone === zone);
    const pos = tr.filter((r) => r.is_climate_sensitive === 1).length;
    return {
      zone,
      trainTotal: tr.length,
      trainPositiveRate: tr.length > 0 ? pos / tr.length : 0,
      testTotal: te.length,
    };
  });

  // Gender breakdown
  const genders = Array.from(
    new Set([...train.map((r) => r.gender), ...test.map((r) => r.gender)]),
  );
  const genderBreakdown = genders.map((gender) => {
    const tr = train.filter((r) => r.gender === gender);
    const te = test.filter((r) => r.gender === gender);
    const pos = tr.filter((r) => r.is_climate_sensitive === 1).length;
    return {
      gender,
      trainTotal: tr.length,
      trainPositiveRate: tr.length > 0 ? pos / tr.length : 0,
      testTotal: te.length,
    };
  });

  // Train vs Test Distribution Drift
  const meanOf = (arr: RawMortalityRecord[], fn: (r: RawMortalityRecord) => number) =>
    arr.reduce((s, r) => s + fn(r), 0) / Math.max(1, arr.length);
  const pctOf = (arr: RawMortalityRecord[], fn: (r: RawMortalityRecord) => boolean) =>
    (arr.filter(fn).length / Math.max(1, arr.length)) * 100;

  const trMeanAge = meanOf(train, (r) => r.age);
  const teMeanAge = meanOf(test, (r) => r.age);
  const trInfant = pctOf(train, (r) => r.age <= 1);
  const teInfant = pctOf(test, (r) => r.age <= 1);
  const trUnder5 = pctOf(train, (r) => r.age <= 5);
  const teUnder5 = pctOf(test, (r) => r.age <= 5);
  const trElderly = pctOf(train, (r) => r.age >= 65);
  const teElderly = pctOf(test, (r) => r.age >= 65);
  const trRural = pctOf(train, (r) => r.zone === 'Rural');
  const teRural = pctOf(test, (r) => r.zone === 'Rural');
  const trFemale = pctOf(train, (r) => r.gender === 'Female');
  const teFemale = pctOf(test, (r) => r.gender === 'Female');
  const trTemp = meanOf(train, (r) => r.avg_temperature);
  const teTemp = meanOf(test, (r) => r.avg_temperature);
  const trRain = meanOf(train, (r) => r.precipitation);
  const teRain = meanOf(test, (r) => r.precipitation);

  const fmtSigned = (v: number, digits = 1, unit = '') =>
    `${v >= 0 ? '+' : ''}${v.toFixed(digits)}${unit}`;

  const trMinLat = Math.min(...train.map((r) => r.latitude));
  const trMaxLat = Math.max(...train.map((r) => r.latitude));
  const teMinLat = Math.min(...test.map((r) => r.latitude));
  const teMaxLat = Math.max(...test.map((r) => r.latitude));
  const trMinLon = Math.min(...train.map((r) => r.longitude));
  const trMaxLon = Math.max(...train.map((r) => r.longitude));
  const teMinLon = Math.min(...test.map((r) => r.longitude));
  const teMaxLon = Math.max(...test.map((r) => r.longitude));

  const trainVsTestDrift = [
    {
      metric: 'Mean Age (Years)',
      trainValue: `${trMeanAge.toFixed(1)} yr`,
      testValue: `${teMeanAge.toFixed(1)} yr`,
      delta: fmtSigned(teMeanAge - trMeanAge, 1, ' yr'),
    },
    {
      metric: 'Infant Share (Age ≤ 1 yr)',
      trainValue: `${trInfant.toFixed(1)}%`,
      testValue: `${teInfant.toFixed(1)}%`,
      delta: fmtSigned(teInfant - trInfant, 1, ' pp'),
    },
    {
      metric: 'Under-5 Pediatric Share (≤ 5 yr)',
      trainValue: `${trUnder5.toFixed(1)}%`,
      testValue: `${teUnder5.toFixed(1)}%`,
      delta: fmtSigned(teUnder5 - trUnder5, 1, ' pp'),
    },
    {
      metric: 'Elderly Share (Age ≥ 65 yr)',
      trainValue: `${trElderly.toFixed(1)}%`,
      testValue: `${teElderly.toFixed(1)}%`,
      delta: fmtSigned(teElderly - trElderly, 1, ' pp'),
    },
    {
      metric: 'Rural Zone Share',
      trainValue: `${trRural.toFixed(1)}%`,
      testValue: `${teRural.toFixed(1)}%`,
      delta: fmtSigned(teRural - trRural, 1, ' pp'),
    },
    {
      metric: 'Female Share',
      trainValue: `${trFemale.toFixed(1)}%`,
      testValue: `${teFemale.toFixed(1)}%`,
      delta: fmtSigned(teFemale - trFemale, 1, ' pp'),
    },
    {
      metric: 'Mean Avg Temperature',
      trainValue: `${trTemp.toFixed(2)}°C`,
      testValue: `${teTemp.toFixed(2)}°C`,
      delta: fmtSigned(teTemp - trTemp, 2, '°C'),
    },
    {
      metric: 'Mean Daily Precipitation',
      trainValue: `${trRain.toFixed(2)} mm`,
      testValue: `${teRain.toFixed(2)} mm`,
      delta: fmtSigned(teRain - trRain, 2, ' mm'),
    },
    {
      metric: 'Latitude Span',
      trainValue: `${trMinLat.toFixed(2)}° to ${trMaxLat.toFixed(2)}°`,
      testValue: `${teMinLat.toFixed(2)}° to ${teMaxLat.toFixed(2)}°`,
      delta: 'Extends South (−0.59°S)',
    },
    {
      metric: 'Longitude Span',
      trainValue: `${trMinLon.toFixed(2)}° to ${trMaxLon.toFixed(2)}°`,
      testValue: `${teMinLon.toFixed(2)}° to ${teMaxLon.toFixed(2)}°`,
      delta: 'Extends West (30.06°E)',
    },
  ];

  // Monthly seasonality
  const monthNames = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const monthlySeasonality = monthNames.map((month, idx) => {
    const mNum = idx + 1;
    const rows = train.filter((r) => Number.parseInt(r.deathdate.slice(5, 7), 10) === mNum);
    const pos = rows.filter((r) => r.is_climate_sensitive === 1).length;
    const meanTemp =
      rows.length > 0 ? rows.reduce((s, r) => s + r.avg_temperature, 0) / rows.length : 0;
    const meanPrecip =
      rows.length > 0 ? rows.reduce((s, r) => s + r.precipitation, 0) / rows.length : 0;
    return {
      month,
      monthIndex: mNum,
      records: rows.length,
      positiveRate: rows.length > 0 ? pos / rows.length : 0,
      meanTemp,
      meanPrecip,
    };
  });

  // Yearly trend (2007–2022 across Train + Test)
  const yearSet = new Set<number>();
  for (const r of allCombined) {
    const y = Number.parseInt(r.deathdate.slice(0, 4), 10);
    if (!Number.isNaN(y)) yearSet.add(y);
  }
  const years = Array.from(yearSet).sort((a, b) => a - b);
  const yearlyTrend = years.map((year) => {
    const tr = train.filter((r) => Number.parseInt(r.deathdate.slice(0, 4), 10) === year);
    const te = test.filter((r) => Number.parseInt(r.deathdate.slice(0, 4), 10) === year);
    const all = [...tr, ...te];
    const pos = tr.filter((r) => r.is_climate_sensitive === 1).length;
    return {
      year,
      trainCount: tr.length,
      testCount: te.length,
      positiveRate: tr.length > 0 ? pos / tr.length : 0,
      meanTemp: all.length > 0 ? all.reduce((s, r) => s + r.avg_temperature, 0) / all.length : 0,
      meanPrecip: all.length > 0 ? all.reduce((s, r) => s + r.precipitation, 0) / all.length : 0,
    };
  });

  // Spatial aggregation by location
  const locMap = new Map<
    string,
    {
      trainCount: number;
      trainPos: number;
      testCount: number;
      sumLat: number;
      sumLon: number;
      sumTemp: number;
      sumPrecip: number;
    }
  >();
  for (const r of train) {
    const cur = locMap.get(r.location) || {
      trainCount: 0,
      trainPos: 0,
      testCount: 0,
      sumLat: 0,
      sumLon: 0,
      sumTemp: 0,
      sumPrecip: 0,
    };
    cur.trainCount++;
    if (r.is_climate_sensitive === 1) cur.trainPos++;
    cur.sumLat += r.latitude;
    cur.sumLon += r.longitude;
    cur.sumTemp += r.avg_temperature;
    cur.sumPrecip += r.precipitation;
    locMap.set(r.location, cur);
  }
  for (const r of test) {
    const cur = locMap.get(r.location) || {
      trainCount: 0,
      trainPos: 0,
      testCount: 0,
      sumLat: 0,
      sumLon: 0,
      sumTemp: 0,
      sumPrecip: 0,
    };
    cur.testCount++;
    cur.sumLat += r.latitude;
    cur.sumLon += r.longitude;
    cur.sumTemp += r.avg_temperature;
    cur.sumPrecip += r.precipitation;
    locMap.set(r.location, cur);
  }
  const spatialPoints = Array.from(locMap.entries())
    .map(([location, agg]) => {
      const total = agg.trainCount + agg.testCount;
      const dataset: 'Train' | 'Test' | 'Both' =
        agg.trainCount > 0 && agg.testCount > 0
          ? 'Both'
          : agg.trainCount > 0
            ? 'Train'
            : 'Test';
      return {
        location,
        dataset,
        trainCount: agg.trainCount,
        testCount: agg.testCount,
        latitude: agg.sumLat / total,
        longitude: agg.sumLon / total,
        count: total,
        positiveRate: agg.trainCount > 0 ? agg.trainPos / agg.trainCount : null,
        meanTemp: agg.sumTemp / total,
        meanPrecip: agg.sumPrecip / total,
      };
    })
    .sort((a, b) => b.count - a.count);

  // Test locations list for What-If simulator site presets
  const testSiteMap = new Map<
    string,
    { zone: string; count: number; sumLat: number; sumLon: number }
  >();
  for (const r of test) {
    const cur = testSiteMap.get(r.location) || {
      zone: r.zone,
      count: 0,
      sumLat: 0,
      sumLon: 0,
    };
    cur.count++;
    cur.sumLat += r.latitude;
    cur.sumLon += r.longitude;
    testSiteMap.set(r.location, cur);
  }
  const testLocations = Array.from(testSiteMap.entries())
    .map(([location, v]) => ({
      location,
      zone: v.zone,
      count: v.count,
      latitude: v.sumLat / v.count,
      longitude: v.sumLon / v.count,
    }))
    .sort((a, b) => b.count - a.count);

  const featureStats = computeStatsFromMaps(
    [
      'age',
      'avg_temperature',
      'max_temperature',
      'min_temperature',
      'precipitation',
      'latitude',
      'longitude',
    ],
    train,
    trainMaps,
  );

  const rollingKeys = [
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
    ...supplementalStatus.activeColumns.filter((c) =>
      ['ndvi_30d', 'ndvi_90d', 'elevation', 'slope'].includes(c),
    ),
  ];
  const rollingFeatureStats = computeStatsFromMaps(rollingKeys, train, trainMaps);

  cachedSummary = {
    trainCount: train.length,
    testCount: test.length,
    trainPositiveCount: trainPos,
    trainNegativeCount: trainNeg,
    trainPositiveRate: trainPos / train.length,
    trainDateRange: [trainDates[0] || '', trainDates[trainDates.length - 1] || ''],
    testDateRange: [testDates[0] || '', testDates[testDates.length - 1] || ''],
    uniqueTrainLocations: trainLocSet.size,
    uniqueTestLocations: testLocSet.size,
    overlappingLocations: overlapLocs,
    spatialBounds: { minLat, maxLat, minLon, maxLon },
    supplementalStatus,
    ageDistribution,
    zoneBreakdown,
    genderBreakdown,
    trainVsTestDrift,
    monthlySeasonality,
    yearlyTrend,
    spatialPoints,
    testLocations,
    featureStats,
    rollingFeatureStats,
    coreDictionary,
    climateDictionary,
  };
  return cachedSummary;
}

export function queryTrainRecords(opts: {
  search?: string;
  label?: string;
  zone?: string;
  gender?: string;
  page?: number;
  pageSize?: number;
  sortBy?: string;
  sortDir?: 'asc' | 'desc';
}): {
  total: number;
  page: number;
  pageSize: number;
  totalPages: number;
  items: TrainRecordItem[];
} {
  const { train, trainMaps } = getCachedFeatureMaps();
  const search = (opts.search || '').trim().toLowerCase();
  const label = opts.label || 'All';
  const zone = opts.zone || 'All';
  const gender = opts.gender || 'All';
  const page = Math.max(1, opts.page || 1);
  const pageSize = Math.min(100, Math.max(10, opts.pageSize || 15));
  const sortBy = opts.sortBy || 'deathdate';
  const dir = opts.sortDir === 'asc' ? 1 : -1;

  const combined: TrainRecordItem[] = [];
  for (let i = 0; i < train.length; i++) {
    const r = train[i];
    if (search) {
      const hit =
        r.ID.toLowerCase().includes(search) ||
        r.location.toLowerCase().includes(search) ||
        r.deathdate.includes(search);
      if (!hit) continue;
    }
    if (label === '1' && r.is_climate_sensitive !== 1) continue;
    if (label === '0' && r.is_climate_sensitive !== 0) continue;
    if (zone !== 'All' && r.zone !== zone) continue;
    if (gender !== 'All' && r.gender !== gender) continue;

    combined.push({
      ...r,
      is_climate_sensitive: r.is_climate_sensitive === 1 ? 1 : 0,
      rain_sum_30d: trainMaps[i].rain_sum_30d ?? 0,
      tavg_30d: trainMaps[i].tavg_30d ?? r.avg_temperature,
    });
  }

  combined.sort((a, b) => {
    if (sortBy === 'age') return (a.age - b.age) * dir;
    if (sortBy === 'avg_temperature') return (a.avg_temperature - b.avg_temperature) * dir;
    if (sortBy === 'precipitation') return (a.precipitation - b.precipitation) * dir;
    if (sortBy === 'is_climate_sensitive') {
      return (a.is_climate_sensitive - b.is_climate_sensitive) * dir;
    }
    return a.deathdate.localeCompare(b.deathdate) * dir;
  });

  const total = combined.length;
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  const safePage = Math.min(page, totalPages);
  const offset = (safePage - 1) * pageSize;

  return {
    total,
    page: safePage,
    pageSize,
    totalPages,
    items: combined.slice(offset, offset + pageSize),
  };
}
