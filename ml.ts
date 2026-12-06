export type ModelAlgorithm = 'gbdt' | 'random_forest' | 'logistic_regression';
export type ValidationStrategy = 'stratified_5fold' | 'location_grouped_5fold' | 'temporal_holdout';

export interface FeatureGroupConfig {
  demographics: boolean;
  instantWeather: boolean;
  rollingClimate: boolean;
  spatialTemporal: boolean;
}

export interface TrainConfig {
  algorithm: ModelAlgorithm;
  validation: ValidationStrategy;
  nEstimators: number;
  maxDepth: number;
  learningRate: number;
  l2Regularization: number;
  threshold: number;
  features: FeatureGroupConfig;
}

export interface RawMortalityRecord {
  ID: string;
  zone: string;
  gender: string;
  deathdate: string;
  age: number;
  avg_temperature: number;
  max_temperature: number;
  min_temperature: number;
  precipitation: number;
  latitude: number;
  longitude: number;
  location: string;
  is_climate_sensitive?: number;
}

export interface CoreDictionaryEntry {
  column_name: string;
  description: string;
}

export interface ClimateDictionaryEntry {
  feature_name: string;
  description: string;
  unit: string;
  source_dataset: string;
  computed_in_pipeline: boolean;
  merged_from_csv: boolean;
}

export interface FeatureContribution {
  feature: string;
  label: string;
  value: number;
  contribution: number;
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface RocPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface CalibrationBin {
  binLabel: string;
  meanPredicted: number;
  observedRate: number;
  count: number;
}

export type FeatureGroupName =
  | 'Demographics'
  | 'Instant Weather'
  | 'Rolling Climate'
  | 'Spatial & Temporal'
  | 'Satellite & Terrain';

export interface FeatureImportanceItem {
  feature: string;
  label: string;
  group: FeatureGroupName;
  importance: number;
  direction?: 'positive' | 'negative' | 'nonlinear';
}

export interface ModelMetrics {
  rocAuc: number;
  prAuc: number;
  accuracy: number;
  f1: number;
  precision: number;
  recall: number;
  specificity: number;
  logLoss: number;
  brierScore: number;
  optimalThreshold: number;
  confusionMatrix: ConfusionMatrix;
  rocCurve: RocPoint[];
  calibrationCurve: CalibrationBin[];
}

export interface AlgorithmComparisonRow {
  algorithm: ModelAlgorithm;
  name: string;
  rocAuc: number;
  prAuc: number;
  f1: number;
  accuracy: number;
  logLoss: number;
  trainTimeMs: number;
}

export interface TestPredictionRecord {
  ID: string;
  zone: string;
  gender: string;
  deathdate: string;
  age: number;
  avg_temperature: number;
  max_temperature: number;
  min_temperature: number;
  precipitation: number;
  latitude: number;
  longitude: number;
  location: string;
  probability: number;
  predictedLabel: number;
  riskTier: 'Low' | 'Moderate' | 'High';
  topDrivers: FeatureContribution[];
}

export interface TrainRecordItem extends RawMortalityRecord {
  is_climate_sensitive: number;
  rain_sum_30d: number;
  tavg_30d: number;
}

export interface TrainResponse {
  config: TrainConfig;
  trainedAt: string;
  trainTimeMs: number;
  sampleCount: number;
  positiveRate: number;
  activeFeatureCount: number;
  supplementalMergedColumns: string[];
  metrics: ModelMetrics;
  comparison: AlgorithmComparisonRow[];
  featureImportances: FeatureImportanceItem[];
  testSummary: {
    totalRecords: number;
    predictedPositive: number;
    predictedPositiveRate: number;
    meanProbability: number;
    highRiskCount: number;
    moderateRiskCount: number;
    lowRiskCount: number;
  };
}

export interface SinglePredictInput {
  age: number;
  zone: 'Rural' | 'Peri_urban';
  gender: 'Male' | 'Female';
  deathdate: string;
  avg_temperature: number;
  max_temperature: number;
  min_temperature: number;
  precipitation: number;
  latitude: number;
  longitude: number;
  location?: string;
  ndvi_30d?: number;
  ndvi_90d?: number;
  elevation?: number;
  slope?: number;
}

export interface SinglePredictResult {
  probability: number;
  predictedLabel: number;
  riskTier: 'Low' | 'Moderate' | 'High';
  threshold: number;
  engineeredSummary: Record<string, number>;
  contributions: FeatureContribution[];
}

export interface FeatureStatRow {
  feature: string;
  posMean: number;
  negMean: number;
  min: number;
  max: number;
  std: number;
}

export interface DatasetSummary {
  trainCount: number;
  testCount: number;
  trainPositiveCount: number;
  trainNegativeCount: number;
  trainPositiveRate: number;
  trainDateRange: [string, string];
  testDateRange: [string, string];
  uniqueTrainLocations: number;
  uniqueTestLocations: number;
  overlappingLocations: number;
  spatialBounds: {
    minLat: number;
    maxLat: number;
    minLon: number;
    maxLon: number;
  };
  supplementalStatus: {
    mergedRowCount: number;
    trainMatched: number;
    testMatched: number;
    activeColumns: string[];
  };
  ageDistribution: Array<{
    bucket: string;
    total: number;
    positive: number;
    negative: number;
    rate: number;
  }>;
  zoneBreakdown: Array<{
    zone: string;
    trainTotal: number;
    trainPositiveRate: number;
    testTotal: number;
  }>;
  genderBreakdown: Array<{
    gender: string;
    trainTotal: number;
    trainPositiveRate: number;
    testTotal: number;
  }>;
  trainVsTestDrift: Array<{
    metric: string;
    trainValue: string;
    testValue: string;
    delta: string;
  }>;
  monthlySeasonality: Array<{
    month: string;
    monthIndex: number;
    records: number;
    positiveRate: number;
    meanTemp: number;
    meanPrecip: number;
  }>;
  yearlyTrend: Array<{
    year: number;
    trainCount: number;
    testCount: number;
    positiveRate: number;
    meanTemp: number;
    meanPrecip: number;
  }>;
  spatialPoints: Array<{
    location: string;
    dataset: 'Train' | 'Test' | 'Both';
    trainCount: number;
    testCount: number;
    latitude: number;
    longitude: number;
    count: number;
    positiveRate: number | null;
    meanTemp: number;
    meanPrecip: number;
  }>;
  testLocations: Array<{
    location: string;
    zone: string;
    count: number;
    latitude: number;
    longitude: number;
  }>;
  featureStats: FeatureStatRow[];
  rollingFeatureStats: FeatureStatRow[];
  coreDictionary: CoreDictionaryEntry[];
  climateDictionary: ClimateDictionaryEntry[];
}
