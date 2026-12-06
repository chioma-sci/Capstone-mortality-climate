import type {
  AlgorithmComparisonRow,
  CalibrationBin,
  FeatureContribution,
  FeatureImportanceItem,
  ModelAlgorithm,
  ModelMetrics,
  RocPoint,
  SinglePredictInput,
  SinglePredictResult,
  TestPredictionRecord,
  TrainConfig,
  TrainResponse,
  ValidationStrategy,
} from '../types/ml.ts';
import { getSupplementalStatus } from './dataLoader.ts';
import {
  buildFeatureMatrix,
  buildSingleVector,
  type FeatureSpec,
  type PreparedMatrix,
} from './features.ts';

// Deterministic PRNG (Mulberry32) so CV folds, RF subsampling & GBDT stochasticity are reproducible
function createRng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sigmoid(z: number): number {
  if (z >= 30) return 1 - 1e-13;
  if (z <= -30) return 1e-13;
  return 1 / (1 + Math.exp(-z));
}

function logit(p: number): number {
  const clamped = Math.min(1 - 1e-9, Math.max(1e-9, p));
  return Math.log(clamped / (1 - clamped));
}

// ---------- Fast Quantile-Binned Decision Tree Engine ----------
interface TreeNode {
  isLeaf: boolean;
  value: number; // probability for CART or log-odds leaf weight for GBDT
  featureIdx?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

interface TrainedModel {
  algorithm: ModelAlgorithm;
  featureSpecs: FeatureSpec[];
  predictProb(x: Float64Array): number;
  explain(x: Float64Array): FeatureContribution[];
  featureImportances: number[];
}

function computeCandidateThresholds(
  X: Float64Array[],
  indices: number[],
  nFeatures: number,
  maxBins = 24,
): number[][] {
  const thresholds: number[][] = new Array(nFeatures);
  const sampleStep = Math.max(1, Math.floor(indices.length / 400));

  for (let f = 0; f < nFeatures; f++) {
    const vals: number[] = [];
    for (let i = 0; i < indices.length; i += sampleStep) {
      vals.push(X[indices[i]][f]);
    }
    vals.sort((a, b) => a - b);
    const uniq: number[] = [];
    if (vals.length > 0) {
      const step = Math.max(1, Math.floor(vals.length / maxBins));
      for (let k = step; k < vals.length; k += step) {
        const mid = 0.5 * (vals[k - 1] + vals[k]);
        if (uniq.length === 0 || mid > uniq[uniq.length - 1] + 1e-9) {
          uniq.push(mid);
        }
      }
      if (uniq.length === 0 && vals[vals.length - 1] > vals[0]) {
        uniq.push(0.5 * (vals[0] + vals[vals.length - 1]));
      }
    }
    thresholds[f] = uniq;
  }
  return thresholds;
}

function prebinMatrix(
  X: Float64Array[],
  indices: number[],
  candidateThresholds: number[][],
): Uint8Array[] {
  const nFeatures = candidateThresholds.length;
  const bins: Uint8Array[] = new Array(X.length);
  for (let i = 0; i < indices.length; i++) {
    const idx = indices[i];
    const row = X[idx];
    const bRow = new Uint8Array(nFeatures);
    for (let f = 0; f < nFeatures; f++) {
      const threshList = candidateThresholds[f];
      const v = row[f];
      let lo = 0;
      let hi = threshList.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (v <= threshList[mid]) hi = mid;
        else lo = mid + 1;
      }
      bRow[f] = lo;
    }
    bins[idx] = bRow;
  }
  return bins;
}

// 1) Gradient Boosted Decision Trees (XGBoost-style 2nd-order Newton boosting on Log-Loss)
function fitGBDT(
  X: Float64Array[],
  y: Uint8Array,
  trainIndices: number[],
  specs: FeatureSpec[],
  config: TrainConfig,
): TrainedModel {
  const nFeatures = specs.length;
  const nTrain = trainIndices.length;
  const rng = createRng(202604);

  let posCount = 0;
  for (const idx of trainIndices) posCount += y[idx];
  const baseProb = Math.min(0.99, Math.max(0.01, posCount / Math.max(1, nTrain)));
  const baseScore = logit(baseProb);

  const rawScores = new Float64Array(X.length);
  for (const idx of trainIndices) rawScores[idx] = baseScore;

  const candidateThresholds = computeCandidateThresholds(X, trainIndices, nFeatures, 24);
  const binnedX = prebinMatrix(X, trainIndices, candidateThresholds);
  const gainImportances = new Float64Array(nFeatures);
  const trees: TreeNode[] = [];

  const nTrees = Math.min(150, Math.max(10, config.nEstimators));
  const maxDepth = Math.min(6, Math.max(1, config.maxDepth));
  const lr = Math.min(0.4, Math.max(0.01, config.learningRate));
  const regLambda = Math.max(0.1, config.l2Regularization);
  const minChildHess = 5.0;

  const grads = new Float64Array(X.length);
  const hess = new Float64Array(X.length);

  function buildNewtonTree(nodeIndices: number[], depth: number): TreeNode {
    let sumG = 0;
    let sumH = 0;
    for (let i = 0; i < nodeIndices.length; i++) {
      const idx = nodeIndices[i];
      sumG += grads[idx];
      sumH += hess[idx];
    }

    const leafValue = -sumG / (sumH + regLambda);
    if (depth >= maxDepth || nodeIndices.length < 16 || sumH < minChildHess * 2) {
      return { isLeaf: true, value: leafValue };
    }

    const parentScore = (sumG * sumG) / (sumH + regLambda);
    let bestGain = 0;
    let bestFeat = -1;
    let bestThresh = 0;
    let bestBin = 0;

    for (let f = 0; f < nFeatures; f++) {
      const threshList = candidateThresholds[f];
      if (threshList.length === 0) continue;

      if (nFeatures > 6 && rng() > 0.85) continue;

      const nBins = threshList.length + 1;
      const binG = new Float64Array(nBins);
      const binH = new Float64Array(nBins);
      const binC = new Int32Array(nBins);

      for (let i = 0; i < nodeIndices.length; i++) {
        const idx = nodeIndices[i];
        const b = binnedX[idx][f];
        binG[b] += grads[idx];
        binH[b] += hess[idx];
        binC[b]++;
      }

      let leftG = 0;
      let leftH = 0;
      let leftC = 0;
      for (let b = 0; b < threshList.length; b++) {
        leftG += binG[b];
        leftH += binH[b];
        leftC += binC[b];
        const rightG = sumG - leftG;
        const rightH = sumH - leftH;
        const rightC = nodeIndices.length - leftC;

        if (leftC < 8 || rightC < 8 || leftH < minChildHess || rightH < minChildHess) continue;

        const gain =
          0.5 *
          ((leftG * leftG) / (leftH + regLambda) +
            (rightG * rightG) / (rightH + regLambda) -
            parentScore);

        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = threshList[b];
          bestBin = b;
        }
      }
    }

    if (bestFeat === -1 || bestGain <= 1e-4) {
      return { isLeaf: true, value: leafValue };
    }

    gainImportances[bestFeat] += bestGain;
    const leftIndices: number[] = [];
    const rightIndices: number[] = [];
    for (let i = 0; i < nodeIndices.length; i++) {
      const idx = nodeIndices[i];
      if (binnedX[idx][bestFeat] <= bestBin) leftIndices.push(idx);
      else rightIndices.push(idx);
    }

    return {
      isLeaf: false,
      value: leafValue,
      featureIdx: bestFeat,
      threshold: bestThresh,
      left: buildNewtonTree(leftIndices, depth + 1),
      right: buildNewtonTree(rightIndices, depth + 1),
    };
  }

  function evalTree(node: TreeNode, x: Float64Array): number {
    let cur = node;
    while (!cur.isLeaf && cur.featureIdx !== undefined && cur.threshold !== undefined) {
      cur = x[cur.featureIdx] <= cur.threshold ? cur.left! : cur.right!;
    }
    return cur.value;
  }

  for (let t = 0; t < nTrees; t++) {
    const subIndices: number[] = [];
    for (let i = 0; i < trainIndices.length; i++) {
      const idx = trainIndices[i];
      const p = sigmoid(rawScores[idx]);
      grads[idx] = p - y[idx];
      hess[idx] = Math.max(1e-4, p * (1 - p));
      if (rng() < 0.82) subIndices.push(idx);
    }
    const tree = buildNewtonTree(subIndices.length > 20 ? subIndices : trainIndices, 0);
    trees.push(tree);
    for (let i = 0; i < trainIndices.length; i++) {
      const idx = trainIndices[i];
      rawScores[idx] += lr * evalTree(tree, X[idx]);
    }
  }

  const totalGain = gainImportances.reduce((s, v) => s + v, 0) || 1;
  const normImportances = Array.from(gainImportances, (g) => g / totalGain);

  return {
    algorithm: 'gbdt',
    featureSpecs: specs,
    featureImportances: normImportances,
    predictProb(x: Float64Array): number {
      let score = baseScore;
      for (let t = 0; t < trees.length; t++) {
        score += lr * evalTree(trees[t], x);
      }
      return sigmoid(score);
    },
    explain(x: Float64Array): FeatureContribution[] {
      const contribs = new Float64Array(nFeatures);
      for (let t = 0; t < trees.length; t++) {
        let cur = trees[t];
        while (!cur.isLeaf && cur.featureIdx !== undefined && cur.threshold !== undefined) {
          const next = x[cur.featureIdx] <= cur.threshold ? cur.left! : cur.right!;
          contribs[cur.featureIdx] += lr * (next.value - cur.value);
          cur = next;
        }
      }
      return specs.map((spec, idx) => ({
        feature: spec.key,
        label: spec.label,
        value: x[idx],
        contribution: contribs[idx],
      }));
    },
  };
}

// 2) Random Forest (Bootstrap CART Ensemble with sqrt(p) feature selection)
function fitRandomForest(
  X: Float64Array[],
  y: Uint8Array,
  trainIndices: number[],
  specs: FeatureSpec[],
  config: TrainConfig,
): TrainedModel {
  const nFeatures = specs.length;
  const nTrain = trainIndices.length;
  const rng = createRng(404202);
  const candidateThresholds = computeCandidateThresholds(X, trainIndices, nFeatures, 20);
  const binnedX = prebinMatrix(X, trainIndices, candidateThresholds);
  const gainImportances = new Float64Array(nFeatures);
  const trees: TreeNode[] = [];

  const nTrees = Math.min(120, Math.max(15, config.nEstimators));
  const maxDepth = Math.min(8, Math.max(2, config.maxDepth + 2));
  const mTry = Math.max(2, Math.round(Math.sqrt(nFeatures)));

  function buildGiniTree(nodeIndices: number[], depth: number): TreeNode {
    let pos = 0;
    for (let i = 0; i < nodeIndices.length; i++) pos += y[nodeIndices[i]];
    const n = nodeIndices.length;
    const p = n > 0 ? pos / n : 0.5;

    if (depth >= maxDepth || n < 14 || pos === 0 || pos === n) {
      return { isLeaf: true, value: p };
    }

    const parentGini = 1 - p * p - (1 - p) * (1 - p);
    let bestGain = 0;
    let bestFeat = -1;
    let bestThresh = 0;
    let bestBin = 0;

    const perm = Array.from({ length: nFeatures }, (_, i) => i);
    for (let i = 0; i < mTry; i++) {
      const j = i + Math.floor(rng() * (nFeatures - i));
      const tmp = perm[i];
      perm[i] = perm[j];
      perm[j] = tmp;
    }

    for (let k = 0; k < mTry; k++) {
      const f = perm[k];
      const threshList = candidateThresholds[f];
      if (threshList.length === 0) continue;

      const nBins = threshList.length + 1;
      const binPos = new Int32Array(nBins);
      const binTot = new Int32Array(nBins);

      for (let i = 0; i < n; i++) {
        const idx = nodeIndices[i];
        const b = binnedX[idx][f];
        binTot[b]++;
        if (y[idx] === 1) binPos[b]++;
      }

      let leftPos = 0;
      let leftTot = 0;
      for (let b = 0; b < threshList.length; b++) {
        leftPos += binPos[b];
        leftTot += binTot[b];
        const rightTot = n - leftTot;
        const rightPos = pos - leftPos;
        if (leftTot < 6 || rightTot < 6) continue;

        const lp = leftPos / leftTot;
        const rp = rightPos / rightTot;
        const leftGini = 1 - lp * lp - (1 - lp) * (1 - lp);
        const rightGini = 1 - rp * rp - (1 - rp) * (1 - rp);
        const weightedGini = (leftTot * leftGini + rightTot * rightGini) / n;
        const gain = (parentGini - weightedGini) * (n / nTrain);

        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = threshList[b];
          bestBin = b;
        }
      }
    }

    if (bestFeat === -1 || bestGain <= 1e-5) {
      return { isLeaf: true, value: p };
    }

    gainImportances[bestFeat] += bestGain;
    const leftIndices: number[] = [];
    const rightIndices: number[] = [];
    for (let i = 0; i < nodeIndices.length; i++) {
      const idx = nodeIndices[i];
      if (binnedX[idx][bestFeat] <= bestBin) leftIndices.push(idx);
      else rightIndices.push(idx);
    }

    return {
      isLeaf: false,
      value: p,
      featureIdx: bestFeat,
      threshold: bestThresh,
      left: buildGiniTree(leftIndices, depth + 1),
      right: buildGiniTree(rightIndices, depth + 1),
    };
  }

  for (let t = 0; t < nTrees; t++) {
    const bootIndices = new Array<number>(nTrain);
    for (let i = 0; i < nTrain; i++) {
      bootIndices[i] = trainIndices[Math.floor(rng() * nTrain)];
    }
    trees.push(buildGiniTree(bootIndices, 0));
  }

  const totalGain = gainImportances.reduce((s, v) => s + v, 0) || 1;
  const normImportances = Array.from(gainImportances, (g) => g / totalGain);

  return {
    algorithm: 'random_forest',
    featureSpecs: specs,
    featureImportances: normImportances,
    predictProb(x: Float64Array): number {
      let sum = 0;
      for (let t = 0; t < trees.length; t++) {
        let cur = trees[t];
        while (!cur.isLeaf && cur.featureIdx !== undefined && cur.threshold !== undefined) {
          cur = x[cur.featureIdx] <= cur.threshold ? cur.left! : cur.right!;
        }
        sum += cur.value;
      }
      return Math.min(1 - 1e-9, Math.max(1e-9, sum / trees.length));
    },
    explain(x: Float64Array): FeatureContribution[] {
      const contribs = new Float64Array(nFeatures);
      for (let t = 0; t < trees.length; t++) {
        let cur = trees[t];
        while (!cur.isLeaf && cur.featureIdx !== undefined && cur.threshold !== undefined) {
          const next = x[cur.featureIdx] <= cur.threshold ? cur.left! : cur.right!;
          contribs[cur.featureIdx] += (next.value - cur.value) / trees.length;
          cur = next;
        }
      }
      return specs.map((spec, idx) => ({
        feature: spec.key,
        label: spec.label,
        value: x[idx],
        contribution: contribs[idx],
      }));
    },
  };
}

// 3) L2-Regularized Logistic Regression with Z-score Standardization
function fitLogisticRegression(
  X: Float64Array[],
  y: Uint8Array,
  trainIndices: number[],
  specs: FeatureSpec[],
  config: TrainConfig,
): TrainedModel {
  const nFeatures = specs.length;
  const nTrain = trainIndices.length;

  const means = new Float64Array(nFeatures);
  const stds = new Float64Array(nFeatures);

  for (const idx of trainIndices) {
    for (let f = 0; f < nFeatures; f++) {
      means[f] += X[idx][f];
    }
  }
  for (let f = 0; f < nFeatures; f++) means[f] /= Math.max(1, nTrain);

  for (const idx of trainIndices) {
    for (let f = 0; f < nFeatures; f++) {
      const d = X[idx][f] - means[f];
      stds[f] += d * d;
    }
  }
  for (let f = 0; f < nFeatures; f++) {
    stds[f] = Math.sqrt(stds[f] / Math.max(1, nTrain)) || 1;
  }

  const weights = new Float64Array(nFeatures);
  let bias = 0;
  const reg = Math.max(0.01, config.l2Regularization) * 0.005;
  const epochs = 260;
  let lr = 0.25;

  // Momentum gradient descent
  const vW = new Float64Array(nFeatures);
  let vB = 0;
  const gradW = new Float64Array(nFeatures);

  for (let ep = 0; ep < epochs; ep++) {
    gradW.fill(0);
    let gradB = 0;

    for (let i = 0; i < nTrain; i++) {
      const idx = trainIndices[i];
      const row = X[idx];
      let z = bias;
      for (let f = 0; f < nFeatures; f++) {
        z += weights[f] * ((row[f] - means[f]) / stds[f]);
      }
      const err = sigmoid(z) - y[idx];
      gradB += err;
      for (let f = 0; f < nFeatures; f++) {
        gradW[f] += err * ((row[f] - means[f]) / stds[f]);
      }
    }

    const invN = 1 / Math.max(1, nTrain);
    vB = 0.85 * vB + lr * (gradB * invN);
    bias -= vB;
    for (let f = 0; f < nFeatures; f++) {
      const g = gradW[f] * invN + reg * weights[f];
      vW[f] = 0.85 * vW[f] + lr * g;
      weights[f] -= vW[f];
    }
    if (ep === 120 || ep === 200) lr *= 0.5;
  }

  const absSum = weights.reduce((s, w) => s + Math.abs(w), 0) || 1;
  const normImportances = Array.from(weights, (w) => Math.abs(w) / absSum);

  return {
    algorithm: 'logistic_regression',
    featureSpecs: specs,
    featureImportances: normImportances,
    predictProb(x: Float64Array): number {
      let z = bias;
      for (let f = 0; f < nFeatures; f++) {
        z += weights[f] * ((x[f] - means[f]) / stds[f]);
      }
      return sigmoid(z);
    },
    explain(x: Float64Array): FeatureContribution[] {
      return specs.map((spec, idx) => ({
        feature: spec.key,
        label: spec.label,
        value: x[idx],
        contribution: weights[idx] * ((x[idx] - means[idx]) / stds[idx]),
      }));
    },
  };
}

function fitAlgorithm(
  algo: ModelAlgorithm,
  X: Float64Array[],
  y: Uint8Array,
  trainIndices: number[],
  specs: FeatureSpec[],
  config: TrainConfig,
): TrainedModel {
  if (algo === 'random_forest') return fitRandomForest(X, y, trainIndices, specs, config);
  if (algo === 'logistic_regression') return fitLogisticRegression(X, y, trainIndices, specs, config);
  return fitGBDT(X, y, trainIndices, specs, config);
}

// ---------- Cross-Validation Splitting ----------
interface FoldSplit {
  trainIdx: number[];
  valIdx: number[];
}

function buildFolds(matrix: PreparedMatrix, strategy: ValidationStrategy): FoldSplit[] {
  const n = matrix.X.length;
  const rng = createRng(99123);

  if (strategy === 'temporal_holdout') {
    const trainIdx: number[] = [];
    const valIdx: number[] = [];
    for (let i = 0; i < n; i++) {
      if (matrix.years[i] >= 2020) valIdx.push(i);
      else trainIdx.push(i);
    }
    if (valIdx.length > 30 && trainIdx.length > 50) {
      return [{ trainIdx, valIdx }];
    }
  }

  const k = 5;
  const foldAssign = new Int32Array(n);

  if (strategy === 'location_grouped_5fold') {
    const locIndices = new Map<string, number[]>();
    for (let i = 0; i < n; i++) {
      const arr = locIndices.get(matrix.locations[i]) || [];
      arr.push(i);
      locIndices.set(matrix.locations[i], arr);
    }
    const groups = Array.from(locIndices.values()).sort((a, b) => b.length - a.length);
    const foldSizes = new Int32Array(k);
    for (const grp of groups) {
      // Assign largest location groups greedily to smallest fold
      let minFold = 0;
      for (let f = 1; f < k; f++) {
        if (foldSizes[f] < foldSizes[minFold]) minFold = f;
      }
      for (const idx of grp) foldAssign[idx] = minFold;
      foldSizes[minFold] += grp.length;
    }
  } else {
    // Stratified 5-fold CV
    const pos: number[] = [];
    const neg: number[] = [];
    for (let i = 0; i < n; i++) {
      if (matrix.y[i] === 1) pos.push(i);
      else neg.push(i);
    }
    const shuffle = (arr: number[]) => {
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const t = arr[i];
        arr[i] = arr[j];
        arr[j] = t;
      }
    };
    shuffle(pos);
    shuffle(neg);
    pos.forEach((idx, i) => (foldAssign[idx] = i % k));
    neg.forEach((idx, i) => (foldAssign[idx] = i % k));
  }

  const folds: FoldSplit[] = [];
  for (let f = 0; f < k; f++) {
    const trainIdx: number[] = [];
    const valIdx: number[] = [];
    for (let i = 0; i < n; i++) {
      if (foldAssign[i] === f) valIdx.push(i);
      else trainIdx.push(i);
    }
    if (valIdx.length > 0 && trainIdx.length > 0) {
      folds.push({ trainIdx, valIdx });
    }
  }
  return folds;
}

// ---------- Exact Metric Calculation ----------
function computeMetrics(
  yTrue: number[],
  yProb: number[],
  threshold: number,
): ModelMetrics {
  const n = yTrue.length;
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let logLossSum = 0;
  let brierSum = 0;

  for (let i = 0; i < n; i++) {
    const p = Math.min(1 - 1e-12, Math.max(1e-12, yProb[i]));
    const pred = p >= threshold ? 1 : 0;
    const yt = yTrue[i];
    if (yt === 1 && pred === 1) tp++;
    else if (yt === 0 && pred === 1) fp++;
    else if (yt === 0 && pred === 0) tn++;
    else fn++;

    logLossSum -= yt * Math.log(p) + (1 - yt) * Math.log(1 - p);
    brierSum += (p - yt) * (p - yt);
  }

  const accuracy = (tp + tn) / Math.max(1, n);
  const precision = tp / Math.max(1, tp + fp);
  const recall = tp / Math.max(1, tp + fn);
  const specificity = tn / Math.max(1, tn + fp);
  const f1 = (2 * precision * recall) / Math.max(1e-9, precision + recall);

  // ROC-AUC & PR-AUC via sorted descending probability
  const pairs = yTrue.map((yt, i) => ({ y: yt, p: yProb[i] })).sort((a, b) => b.p - a.p);
  const totalPos = yTrue.reduce((s, v) => s + v, 0) || 1;
  const totalNeg = n - totalPos || 1;

  let rocAuc = 0;
  let prAuc = 0;
  let prevFpr = 0;
  let prevTpr = 0;
  let prevRec = 0;
  let cumPos = 0;
  let cumNeg = 0;

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].y === 1) cumPos++;
    else cumNeg++;

    const tpr = cumPos / totalPos;
    const fpr = cumNeg / totalNeg;
    const precAtK = cumPos / (i + 1);

    rocAuc += 0.5 * (tpr + prevTpr) * (fpr - prevFpr);
    if (pairs[i].y === 1) {
      prAuc += precAtK * (tpr - prevRec);
      prevRec = tpr;
    }
    prevFpr = fpr;
    prevTpr = tpr;
  }

  // Sample 25 ROC curve points & find optimal F1 threshold
  const rocCurve: RocPoint[] = [{ fpr: 0, tpr: 0, threshold: 1 }];
  let bestF1 = -1;
  let optimalThreshold = 0.5;
  for (let t = 95; t >= 5; t -= 4) {
    const th = t / 100;
    let cTp = 0;
    let cFp = 0;
    for (let i = 0; i < n; i++) {
      if (yProb[i] >= th) {
        if (yTrue[i] === 1) cTp++;
        else cFp++;
      }
    }
    const cTpr = cTp / totalPos;
    const cFpr = cFp / totalNeg;
    const cPrec = cTp / Math.max(1, cTp + cFp);
    const cF1 = (2 * cPrec * cTpr) / Math.max(1e-9, cPrec + cTpr);
    if (cF1 > bestF1) {
      bestF1 = cF1;
      optimalThreshold = th;
    }
    rocCurve.push({ fpr: cFpr, tpr: cTpr, threshold: th });
  }
  rocCurve.push({ fpr: 1, tpr: 1, threshold: 0 });
  rocCurve.sort((a, b) => a.fpr - b.fpr);

  // 10-bin calibration curve
  const calibrationCurve: CalibrationBin[] = [];
  for (let b = 0; b < 10; b++) {
    const lo = b / 10;
    const hi = (b + 1) / 10;
    let sumP = 0;
    let sumY = 0;
    let cnt = 0;
    for (let i = 0; i < n; i++) {
      const p = yProb[i];
      if ((p >= lo && p < hi) || (b === 9 && p === 1)) {
        sumP += p;
        sumY += yTrue[i];
        cnt++;
      }
    }
    if (cnt > 0) {
      calibrationCurve.push({
        binLabel: `${Math.round(lo * 100)}–${Math.round(hi * 100)}%`,
        meanPredicted: sumP / cnt,
        observedRate: sumY / cnt,
        count: cnt,
      });
    }
  }

  return {
    rocAuc,
    prAuc,
    accuracy,
    f1,
    precision,
    recall,
    specificity,
    logLoss: logLossSum / Math.max(1, n),
    brierScore: brierSum / Math.max(1, n),
    optimalThreshold,
    confusionMatrix: { tp, fp, tn, fn },
    rocCurve,
    calibrationCurve,
  };
}

// ---------- Active Model State Cache ----------
export const DEFAULT_TRAIN_CONFIG: TrainConfig = {
  algorithm: 'gbdt',
  validation: 'stratified_5fold',
  nEstimators: 60,
  maxDepth: 3,
  learningRate: 0.08,
  l2Regularization: 2.0,
  threshold: 0.5,
  features: {
    demographics: true,
    instantWeather: true,
    rollingClimate: true,
    spatialTemporal: true,
  },
};

interface ActivePipelineState {
  config: TrainConfig;
  model: TrainedModel;
  trainResult: TrainResponse;
  testPredictions: TestPredictionRecord[];
}

let activeState: ActivePipelineState | null = null;

export function invalidateModelCache(): void {
  activeState = null;
}

function evaluateCrossValidation(
  algo: ModelAlgorithm,
  matrix: PreparedMatrix,
  folds: FoldSplit[],
  config: TrainConfig,
): { metrics: ModelMetrics; elapsedMs: number } {
  const t0 = performance.now();
  const oofTrue: number[] = [];
  const oofProb: number[] = [];

  for (const fold of folds) {
    const m = fitAlgorithm(algo, matrix.X, matrix.y, fold.trainIdx, matrix.featureSpecs, config);
    for (const idx of fold.valIdx) {
      oofTrue.push(matrix.y[idx]);
      oofProb.push(m.predictProb(matrix.X[idx]));
    }
  }

  const metrics = computeMetrics(oofTrue, oofProb, config.threshold);
  return { metrics, elapsedMs: Math.round(performance.now() - t0) };
}

function getRiskTier(prob: number): 'Low' | 'Moderate' | 'High' {
  if (prob >= 0.7) return 'High';
  if (prob >= 0.4) return 'Moderate';
  return 'Low';
}

export function trainAndEvaluatePipeline(partialConfig?: Partial<TrainConfig>): ActivePipelineState {
  const config: TrainConfig = {
    ...DEFAULT_TRAIN_CONFIG,
    ...partialConfig,
    features: {
      ...DEFAULT_TRAIN_CONFIG.features,
      ...(partialConfig?.features || {}),
    },
  };

  const tStart = performance.now();
  const { train: matrix, testX, testRecords } = buildFeatureMatrix(config.features);
  const folds = buildFolds(matrix, config.validation);

  // Evaluate selected algorithm AND benchmark the other two on the exact same folds
  const algoMeta: Array<{ id: ModelAlgorithm; name: string }> = [
    { id: 'gbdt', name: 'Gradient Boosted Trees (GBDT)' },
    { id: 'random_forest', name: 'Random Forest Ensemble' },
    { id: 'logistic_regression', name: 'L2 Logistic Regression' },
  ];

  let selectedMetrics: ModelMetrics | null = null;
  const comparison: AlgorithmComparisonRow[] = [];

  for (const item of algoMeta) {
    const cv = evaluateCrossValidation(item.id, matrix, folds, config);
    if (item.id === config.algorithm) {
      selectedMetrics = cv.metrics;
    }
    comparison.push({
      algorithm: item.id,
      name: item.name,
      rocAuc: cv.metrics.rocAuc,
      prAuc: cv.metrics.prAuc,
      f1: cv.metrics.f1,
      accuracy: cv.metrics.accuracy,
      logLoss: cv.metrics.logLoss,
      trainTimeMs: cv.elapsedMs,
    });
  }

  // Fit final model on 100% of training data for test inference and feature importances
  const allIndices = Array.from({ length: matrix.X.length }, (_, i) => i);
  const fullModel = fitAlgorithm(
    config.algorithm,
    matrix.X,
    matrix.y,
    allIndices,
    matrix.featureSpecs,
    config,
  );

  // Compute directional correlation signs for features to enrich importance view
  const featureImportances: FeatureImportanceItem[] = matrix.featureSpecs
    .map((spec, fIdx) => {
      let sumPos = 0;
      let cntPos = 0;
      let sumNeg = 0;
      let cntNeg = 0;
      for (let i = 0; i < matrix.X.length; i++) {
        if (matrix.y[i] === 1) {
          sumPos += matrix.X[i][fIdx];
          cntPos++;
        } else {
          sumNeg += matrix.X[i][fIdx];
          cntNeg++;
        }
      }
      const diff = sumPos / Math.max(1, cntPos) - sumNeg / Math.max(1, cntNeg);
      const direction: 'positive' | 'negative' | 'nonlinear' =
        config.algorithm === 'logistic_regression'
          ? diff >= 0
            ? 'positive'
            : 'negative'
          : Math.abs(diff) < 1e-4
            ? 'nonlinear'
            : diff > 0
              ? 'positive'
              : 'negative';

      return {
        feature: spec.key,
        label: spec.label,
        group: spec.group,
        importance: fullModel.featureImportances[fIdx] || 0,
        direction,
      };
    })
    .sort((a, b) => b.importance - a.importance);

  // Score all 1,030 Test records
  let predictedPositive = 0;
  let probSum = 0;
  let highRiskCount = 0;
  let moderateRiskCount = 0;
  let lowRiskCount = 0;

  const testPredictions: TestPredictionRecord[] = testRecords.map((rec, i) => {
    const x = testX[i];
    const probability = fullModel.predictProb(x);
    const predictedLabel = probability >= config.threshold ? 1 : 0;
    const riskTier = getRiskTier(probability);

    if (predictedLabel === 1) predictedPositive++;
    probSum += probability;
    if (riskTier === 'High') highRiskCount++;
    else if (riskTier === 'Moderate') moderateRiskCount++;
    else lowRiskCount++;

    const topDrivers = fullModel
      .explain(x)
      .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
      .slice(0, 5);

    return {
      ID: rec.ID,
      zone: rec.zone,
      gender: rec.gender,
      deathdate: rec.deathdate,
      age: rec.age,
      avg_temperature: rec.avg_temperature,
      max_temperature: rec.max_temperature,
      min_temperature: rec.min_temperature,
      precipitation: rec.precipitation,
      latitude: rec.latitude,
      longitude: rec.longitude,
      location: rec.location,
      probability,
      predictedLabel,
      riskTier,
      topDrivers,
    };
  });

  const posTrain = matrix.y.reduce((s, v) => s + v, 0);
  const totalTimeMs = Math.round(performance.now() - tStart);

  const trainResult: TrainResponse = {
    config,
    trainedAt: new Date().toISOString(),
    trainTimeMs: totalTimeMs,
    sampleCount: matrix.X.length,
    positiveRate: posTrain / matrix.X.length,
    activeFeatureCount: matrix.featureSpecs.length,
    supplementalMergedColumns: getSupplementalStatus().activeColumns,
    metrics: selectedMetrics!,
    comparison,
    featureImportances,
    testSummary: {
      totalRecords: testPredictions.length,
      predictedPositive,
      predictedPositiveRate: predictedPositive / Math.max(1, testPredictions.length),
      meanProbability: probSum / Math.max(1, testPredictions.length),
      highRiskCount,
      moderateRiskCount,
      lowRiskCount,
    },
  };

  activeState = {
    config,
    model: fullModel,
    trainResult,
    testPredictions,
  };

  return activeState;
}

export function getActivePipeline(): ActivePipelineState {
  if (!activeState) {
    return trainAndEvaluatePipeline(DEFAULT_TRAIN_CONFIG);
  }
  return activeState;
}

export function predictSingleRecord(input: SinglePredictInput): SinglePredictResult {
  const state = getActivePipeline();
  const { vector, featureMap } = buildSingleVector(input, state.model.featureSpecs);
  const probability = state.model.predictProb(vector);
  const predictedLabel = probability >= state.config.threshold ? 1 : 0;
  const contributions = state.model
    .explain(vector)
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
    .slice(0, 10);

  return {
    probability,
    predictedLabel,
    riskTier: getRiskTier(probability),
    threshold: state.config.threshold,
    engineeredSummary: featureMap,
    contributions,
  };
}
