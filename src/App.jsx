import React, { useState, useEffect, useMemo, useRef } from 'react';
import {
  LayoutDashboard, Database, BarChart3, SlidersHorizontal, FlaskConical,
  Target, FileText, Settings, Upload, Download, Trash2, Eye, Check,
  AlertCircle, CheckCircle2, Menu, X, ChevronLeft, ChevronRight, Undo2,
  RotateCcw, Play, ShieldCheck, Printer, Search, Plus, ArrowRight,
  Info, Lock, Layers, Activity
} from 'lucide-react';

// ============================================================================
// UTILITY FUNCTIONS — CSV PARSING, SANITIZATION, MATH & ML ENGINE
// ============================================================================
const STORAGE_KEY = 'insight_ai_workspace_v1';

// Deterministic PRNG (Mulberry32) for reproducible demo datasets
function createRng(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sanitizeFilename(name) {
  return String(name || 'dataset.csv')
    .replace(/[^a-zA-Z0-9._-]/g, '_')
    .replace(/_{2,}/g, '_')
    .slice(0, 80);
}

// Neutralize spreadsheet formula injection (CWE-1236)
function safeCsvCell(value) {
  const s = value === null || value === undefined ? '' : String(value);
  const neutralized = /^[=+\-@\t\r]/.test(s) ? `'${s}` : s;
  if (/[",\n\r]/.test(neutralized)) {
    return `"${neutralized.replace(/"/g, '""')}"`;
  }
  return neutralized;
}

function rowsToCsv(columns, rows) {
  const header = columns.map(safeCsvCell).join(',');
  const body = rows.map((r) => columns.map((c) => safeCsvCell(r[c])).join(','));
  return [header, ...body].join('\n');
}

function downloadTextFile(filename, content, mime = 'text/csv;charset=utf-8;') {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = sanitizeFilename(filename);
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

// RFC-4180 compliant CSV parser handling quoted fields & escaped quotes
function parseCsvText(text) {
  const rows = [];
  let current = '';
  let inQuotes = false;
  let row = [];

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const next = text[i + 1];
    if (inQuotes) {
      if (ch === '"' && next === '"') {
        current += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        current += ch;
      }
    } else {
      if (ch === '"') {
        inQuotes = true;
      } else if (ch === ',') {
        row.push(current.trim());
        current = '';
      } else if (ch === '\n' || (ch === '\r' && next === '\n')) {
        if (ch === '\r') i++;
        row.push(current.trim());
        if (row.some((cell) => cell !== '')) rows.push(row);
        row = [];
        current = '';
      } else if (ch === '\r') {
        row.push(current.trim());
        if (row.some((cell) => cell !== '')) rows.push(row);
        row = [];
        current = '';
      } else {
        current += ch;
      }
    }
  }
  row.push(current.trim());
  if (row.some((cell) => cell !== '')) rows.push(row);

  if (rows.length < 2) {
    throw new Error('CSV must contain a header row and at least one data row.');
  }

  const rawHeaders = rows[0].map((h, i) => (h ? h.replace(/^\uFEFF/, '') : `column_${i + 1}`));
  const dataRows = rows.slice(1).map((r) => {
    const obj = {};
    rawHeaders.forEach((h, i) => {
      const val = r[i] !== undefined ? r[i] : '';
      if (val === '' || val.toLowerCase() === 'null' || val.toLowerCase() === 'na' || val.toLowerCase() === 'nan') {
        obj[h] = null;
      } else {
        const num = Number(val);
        obj[h] = Number.isFinite(num) && val !== '' ? num : val;
      }
    });
    return obj;
  });

  return { columns: rawHeaders, rows: dataRows };
}

function isMissing(val) {
  return val === null || val === undefined || val === '' || (typeof val === 'number' && Number.isNaN(val));
}

function inferColumnTypes(columns, rows) {
  const types = {};
  columns.forEach((col) => {
    let numCount = 0;
    let nonNull = 0;
    for (const r of rows) {
      if (!isMissing(r[col])) {
        nonNull++;
        if (typeof r[col] === 'number' && Number.isFinite(r[col])) numCount++;
        else if (typeof r[col] === 'string' && r[col].trim() !== '' && Number.isFinite(Number(r[col]))) numCount++;
      }
    }
    types[col] = nonNull > 0 && numCount / nonNull >= 0.8 ? 'numeric' : 'categorical';
  });
  return types;
}

// Sample Dataset 1: SaaS Customer Churn (120 rows)
function buildChurnDataset() {
  const rng = createRng(4201);
  const plans = ['Starter', 'Growth', 'Enterprise'];
  const columns = ['customer_id', 'tenure_months', 'monthly_spend', 'support_tickets', 'usage_score', 'plan_tier', 'churned'];
  const rows = [];
  for (let i = 1; i <= 120; i++) {
    const plan = plans[Math.floor(rng() * plans.length)];
    const baseSpend = plan === 'Starter' ? 49 : plan === 'Growth' ? 149 : 399;
    const tenure = Math.max(1, Math.round(1 + rng() * 35));
    const monthlySpend = Math.round((baseSpend + (rng() - 0.3) * 40) * 100) / 100;
    const tickets = Math.max(0, Math.round(rng() * 7 + (tenure < 8 ? 2 : 0)));
    const usage = Math.max(10, Math.min(100, Math.round(58 + tenure * 0.6 - tickets * 5.2 + (rng() - 0.5) * 26)));
    const logit = 0.8 - 0.08 * tenure + 0.42 * tickets - 0.055 * usage + (plan === 'Starter' ? 0.4 : -0.3);
    const prob = 1 / (1 + Math.exp(-logit));
    const churned = rng() < prob ? 1 : 0;

    rows.push({
      customer_id: `CUST-${String(1000 + i)}`,
      tenure_months: rng() < 0.03 ? null : tenure,
      monthly_spend: rng() < 0.025 ? null : monthlySpend,
      support_tickets: tickets,
      usage_score: rng() < 0.035 ? null : usage,
      plan_tier: plan,
      churned,
    });
  }
  return {
    id: 'demo-churn',
    name: 'SaaS Customer Churn (Demo)',
    isDemo: true,
    createdAt: '2026-12-19',
    columns,
    originalRows: rows.map((r) => ({ ...r })),
    rows,
    history: [],
  };
}

// Sample Dataset 2: Regional Sales Performance (100 rows)
function buildSalesDataset() {
  const rng = createRng(9917);
  const regions = ['North', 'South', 'East', 'West'];
  const columns = ['order_id', 'units_sold', 'unit_price', 'discount_pct', 'ad_spend', 'region', 'revenue'];
  const rows = [];
  for (let i = 1; i <= 100; i++) {
    const region = regions[Math.floor(rng() * regions.length)];
    const units = Math.max(5, Math.round(15 + rng() * 110));
    const price = Math.round((25 + rng() * 140) * 100) / 100;
    const discount = Math.round(rng() * 22 * 10) / 10;
    const adSpend = Math.round((200 + units * 11 + (rng() - 0.5) * 450) * 100) / 100;
    const regionMult = region === 'North' ? 1.05 : region === 'West' ? 1.08 : 0.96;
    const gross = units * price * (1 - discount / 100) * regionMult;
    const revenue = Math.max(100, Math.round((gross + adSpend * 0.35 + (rng() - 0.5) * 320) * 100) / 100);

    rows.push({
      order_id: `ORD-${String(5000 + i)}`,
      units_sold: units,
      unit_price: price,
      discount_pct: rng() < 0.04 ? null : discount,
      ad_spend: rng() < 0.04 ? null : adSpend,
      region,
      revenue,
    });
  }
  return {
    id: 'demo-sales',
    name: 'Regional Sales Performance (Demo)',
    isDemo: true,
    createdAt: '2026-12-19',
    columns,
    originalRows: rows.map((r) => ({ ...r })),
    rows,
    history: [],
  };
}

// ============================================================================
// STATISTICS ENGINE (EDA)
// ============================================================================
function quantile(sorted, q) {
  if (!sorted.length) return 0;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

function calcMean(arr) {
  if (!arr.length) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function calcVariance(arr, mean) {
  if (arr.length < 2) return 0;
  return arr.reduce((s, v) => s + (v - mean) ** 2, 0) / (arr.length - 1);
}

function calcPearson(xs, ys) {
  const pairs = [];
  for (let i = 0; i < xs.length; i++) {
    if (typeof xs[i] === 'number' && Number.isFinite(xs[i]) && typeof ys[i] === 'number' && Number.isFinite(ys[i])) {
      pairs.push([xs[i], ys[i]]);
    }
  }
  if (pairs.length < 3) return 0;
  const mx = calcMean(pairs.map((p) => p[0]));
  const my = calcMean(pairs.map((p) => p[1]));
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (const [x, y] of pairs) {
    num += (x - mx) * (y - my);
    dx += (x - mx) ** 2;
    dy += (y - my) ** 2;
  }
  const den = Math.sqrt(dx * dy);
  return den === 0 ? 0 : num / den;
}

function computeMode(vals) {
  const counts = {};
  let best = null;
  let max = 0;
  for (const v of vals) {
    const k = String(v);
    counts[k] = (counts[k] || 0) + 1;
    if (counts[k] > max) {
      max = counts[k];
      best = v;
    }
  }
  return { mode: best, count: max, counts };
}

function computeDatasetSummary(dataset) {
  const types = inferColumnTypes(dataset.columns, dataset.rows);
  const numericCols = dataset.columns.filter((c) => types[c] === 'numeric');
  const categoricalCols = dataset.columns.filter((c) => types[c] === 'categorical');

  let missingTotal = 0;
  const numericStats = {};
  numericCols.forEach((col) => {
    const vals = [];
    let missing = 0;
    for (const r of dataset.rows) {
      if (isMissing(r[col])) missing++;
      else {
        const n = Number(r[col]);
        if (Number.isFinite(n)) vals.push(n);
        else missing++;
      }
    }
    missingTotal += missing;
    const sorted = [...vals].sort((a, b) => a - b);
    const mean = calcMean(vals);
    const variance = calcVariance(vals, mean);
    const std = Math.sqrt(variance);
    const q1 = quantile(sorted, 0.25);
    const median = quantile(sorted, 0.5);
    const q3 = quantile(sorted, 0.75);
    const iqr = q3 - q1;
    const lower = q1 - 1.5 * iqr;
    const upper = q3 + 1.5 * iqr;
    const outliers = vals.filter((v) => v < lower || v > upper).length;
    numericStats[col] = {
      count: vals.length,
      missing,
      unique: new Set(vals).size,
      mean,
      median,
      std,
      variance,
      min: sorted[0] ?? 0,
      q1,
      q3,
      max: sorted[sorted.length - 1] ?? 0,
      outliers,
      values: vals,
    };
  });

  const categoricalStats = {};
  categoricalCols.forEach((col) => {
    const vals = [];
    let missing = 0;
    for (const r of dataset.rows) {
      if (isMissing(r[col])) missing++;
      else vals.push(String(r[col]));
    }
    missingTotal += missing;
    const { mode, count, counts } = computeMode(vals);
    const topFreqs = Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 8);
    categoricalStats[col] = {
      count: vals.length,
      missing,
      unique: new Set(vals).size,
      mode: mode ?? '—',
      modeCount: count,
      topFreqs,
    };
  });

  const corrMatrix = numericCols.map((c1) =>
    numericCols.map((c2) =>
      calcPearson(
        dataset.rows.map((r) => (isMissing(r[c1]) ? NaN : Number(r[c1]))),
        dataset.rows.map((r) => (isMissing(r[c2]) ? NaN : Number(r[c2])))
      )
    )
  );

  // Duplicate rows count
  const seen = new Set();
  let duplicates = 0;
  for (const r of dataset.rows) {
    const key = dataset.columns.map((c) => JSON.stringify(r[c])).join('|');
    if (seen.has(key)) duplicates++;
    else seen.add(key);
  }

  return { types, numericCols, categoricalCols, numericStats, categoricalStats, corrMatrix, missingTotal, duplicates };
}

// ============================================================================
// REAL IN-BROWSER ML ENGINE (LEAKAGE-FREE TRAIN/TEST PREPROCESSING)
// ============================================================================
function solveLinearSystem(A, b) {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let i = 0; i < n; i++) {
    let maxRow = i;
    for (let k = i + 1; k < n; k++) {
      if (Math.abs(M[k][i]) > Math.abs(M[maxRow][i])) maxRow = k;
    }
    [M[i], M[maxRow]] = [M[maxRow], M[i]];
    const pivot = Math.abs(M[i][i]) < 1e-10 ? 1e-10 : M[i][i];
    for (let j = i; j <= n; j++) M[i][j] /= pivot;
    for (let k = 0; k < n; k++) {
      if (k === i) continue;
      const factor = M[k][i];
      for (let j = i; j <= n; j++) M[k][j] -= factor * M[i][j];
    }
  }
  return M.map((row) => row[n]);
}

function trainPipeline({ dataset, problemType, algorithm, targetCol, featureCols, splitRatio, kClusters }) {
  const rng = createRng(2026);
  const validRows = dataset.rows.filter((r) =>
    problemType === 'clustering' ? true : !isMissing(r[targetCol]) && Number.isFinite(Number(r[targetCol]))
  );
  if (validRows.length < 15) {
    throw new Error('At least 15 valid rows with non-missing target values are required.');
  }
  if (featureCols.length === 0) {
    throw new Error('Select at least one numeric feature column.');
  }

  // Shuffle indices deterministically
  const indices = validRows.map((_, i) => i);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }

  const splitIdx = problemType === 'clustering' ? indices.length : Math.floor(indices.length * splitRatio);
  const trainIdx = indices.slice(0, splitIdx);
  const testIdx = problemType === 'clustering' ? indices : indices.slice(splitIdx);

  // Fit imputation (mean) & standardization ONLY on train split (prevents data leakage!)
  const medians = {};
  const means = {};
  const stds = {};
  featureCols.forEach((col) => {
    const trainVals = trainIdx
      .map((i) => validRows[i][col])
      .filter((v) => !isMissing(v) && Number.isFinite(Number(v)))
      .map(Number);
    const m = calcMean(trainVals);
    const s = Math.sqrt(calcVariance(trainVals, m)) || 1;
    medians[col] = m;
    means[col] = m;
    stds[col] = s;
  });

  const transformRow = (row) =>
    featureCols.map((col) => {
      const raw = isMissing(row[col]) || !Number.isFinite(Number(row[col])) ? medians[col] : Number(row[col]);
      return (raw - means[col]) / stds[col];
    });

  const XTrain = trainIdx.map((i) => transformRow(validRows[i]));
  const XTest = testIdx.map((i) => transformRow(validRows[i]));
  const yTrain = trainIdx.map((i) => Number(validRows[i][targetCol]));
  const yTest = testIdx.map((i) => Number(validRows[i][targetCol]));

  if (problemType === 'regression') {
    const lambda = algorithm === 'ridge' ? 1.5 : 1e-4;
    const p = featureCols.length + 1; // +1 intercept
    const Xb = XTrain.map((r) => [1, ...r]);
    const XtX = Array.from({ length: p }, () => Array(p).fill(0));
    const Xty = Array(p).fill(0);
    for (let i = 0; i < Xb.length; i++) {
      for (let j = 0; j < p; j++) {
        Xty[j] += Xb[i][j] * yTrain[i];
        for (let k = 0; k < p; k++) XtX[j][k] += Xb[i][j] * Xb[i][k];
      }
    }
    for (let j = 1; j < p; j++) XtX[j][j] += lambda;
    const weights = solveLinearSystem(XtX, Xty);

    const predictOne = (xStd) => weights[0] + xStd.reduce((s, v, i) => s + v * weights[i + 1], 0);
    const preds = XTest.map(predictOne);

    const n = yTest.length;
    const mae = yTest.reduce((s, y, i) => s + Math.abs(y - preds[i]), 0) / n;
    const mse = yTest.reduce((s, y, i) => s + (y - preds[i]) ** 2, 0) / n;
    const rmse = Math.sqrt(mse);
    const yMean = calcMean(yTest);
    const ssTot = yTest.reduce((s, y) => s + (y - yMean) ** 2, 0) || 1;
    const ssRes = yTest.reduce((s, y, i) => s + (y - preds[i]) ** 2, 0);
    const r2 = 1 - ssRes / ssTot;

    return {
      problemType,
      algorithm: algorithm === 'ridge' ? 'Ridge Regression (L2)' : 'Linear Regression (OLS)',
      featureCols,
      targetCol,
      splitRatio,
      trainSize: XTrain.length,
      testSize: XTest.length,
      scaler: { means, stds, medians },
      weights,
      metrics: { mae, mse, rmse, r2 },
      plotData: yTest.map((actual, i) => ({ actual, predicted: preds[i] })),
    };
  }

  if (problemType === 'classification') {
    const uniqueTargets = Array.from(new Set([...yTrain, ...yTest])).sort((a, b) => a - b);
    if (uniqueTargets.length !== 2) {
      throw new Error('Binary classification requires exactly 2 numeric target classes (e.g., 0 and 1).');
    }
    const yTrainBin = yTrain.map((v) => (v === uniqueTargets[1] ? 1 : 0));
    const yTestBin = yTest.map((v) => (v === uniqueTargets[1] ? 1 : 0));

    let modelParams = {};
    let preds = [];

    if (algorithm === 'logistic') {
      const w = Array(featureCols.length).fill(0);
      let b = 0;
      const lr = 0.15;
      const epochs = 260;
      const sigmoid = (z) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));

      for (let ep = 0; ep < epochs; ep++) {
        const dw = Array(featureCols.length).fill(0);
        let db = 0;
        for (let i = 0; i < XTrain.length; i++) {
          const z = b + XTrain[i].reduce((s, v, j) => s + v * w[j], 0);
          const err = sigmoid(z) - yTrainBin[i];
          db += err;
          for (let j = 0; j < featureCols.length; j++) dw[j] += err * XTrain[i][j];
        }
        b -= (lr * db) / XTrain.length;
        for (let j = 0; j < featureCols.length; j++) w[j] -= (lr * dw[j]) / XTrain.length;
      }
      modelParams = { weights: w, bias: b, classes: uniqueTargets };
      preds = XTest.map((x) => {
        const p = sigmoid(b + x.reduce((s, v, j) => s + v * w[j], 0));
        return { prob: p, label: p >= 0.5 ? 1 : 0 };
      });
    } else {
      // Gaussian Naive Bayes baseline
      const classStats = [0, 1].map((cls) => {
        const rowsC = XTrain.filter((_, i) => yTrainBin[i] === cls);
        const prior = rowsC.length / XTrain.length;
        const fMean = featureCols.map((_, j) => calcMean(rowsC.map((r) => r[j])));
        const fVar = featureCols.map((_, j) => Math.max(1e-3, calcVariance(rowsC.map((r) => r[j]), fMean[j])));
        return { prior, fMean, fVar };
      });
      modelParams = { classStats, classes: uniqueTargets };
      preds = XTest.map((x) => {
        const logScores = [0, 1].map((cls) => {
          const st = classStats[cls];
          let s = Math.log(st.prior || 1e-6);
          for (let j = 0; j < x.length; j++) {
            s += -0.5 * Math.log(2 * Math.PI * st.fVar[j]) - ((x[j] - st.fMean[j]) ** 2) / (2 * st.fVar[j]);
          }
          return s;
        });
        const maxS = Math.max(...logScores);
        const exp0 = Math.exp(logScores[0] - maxS);
        const exp1 = Math.exp(logScores[1] - maxS);
        const prob = exp1 / (exp0 + exp1);
        return { prob, label: prob >= 0.5 ? 1 : 0 };
      });
    }

    let tp = 0, tn = 0, fp = 0, fn = 0;
    yTestBin.forEach((actual, i) => {
      const pred = preds[i].label;
      if (actual === 1 && pred === 1) tp++;
      else if (actual === 0 && pred === 0) tn++;
      else if (actual === 0 && pred === 1) fp++;
      else fn++;
    });

    const accuracy = (tp + tn) / Math.max(1, yTestBin.length);
    const precision = tp / Math.max(1, tp + fp);
    const recall = tp / Math.max(1, tp + fn);
    const f1 = (2 * precision * recall) / Math.max(1e-9, precision + recall);

    return {
      problemType,
      algorithm: algorithm === 'logistic' ? 'Logistic Regression' : 'Gaussian Naive Bayes',
      featureCols,
      targetCol,
      splitRatio,
      trainSize: XTrain.length,
      testSize: XTest.length,
      scaler: { means, stds, medians },
      modelParams,
      metrics: { accuracy, precision, recall, f1 },
      confusionMatrix: { tp, tn, fp, fn },
    };
  }

  // Clustering: K-Means
  const k = Math.max(2, Math.min(5, kClusters || 3));
  const centroids = [];
  for (let c = 0; c < k; c++) {
    centroids.push([...XTrain[Math.floor((c * XTrain.length) / k)]]);
  }
  let labels = Array(XTrain.length).fill(0);
  const distSq = (a, b) => a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0);

  for (let iter = 0; iter < 25; iter++) {
    let changed = false;
    for (let i = 0; i < XTrain.length; i++) {
      let best = 0;
      let bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const d = distSq(XTrain[i], centroids[c]);
        if (d < bestD) { bestD = d; best = c; }
      }
      if (labels[i] !== best) { labels[i] = best; changed = true; }
    }
    for (let c = 0; c < k; c++) {
      const members = XTrain.filter((_, i) => labels[i] === c);
      if (members.length) {
        centroids[c] = featureCols.map((_, j) => calcMean(members.map((m) => m[j])));
      }
    }
    if (!changed) break;
  }

  const inertia = XTrain.reduce((s, x, i) => s + distSq(x, centroids[labels[i]]), 0);
  const counts = Array(k).fill(0);
  labels.forEach((l) => counts[l]++);

  // Approximate Silhouette score on up to 80 samples for speed
  const sampleN = Math.min(80, XTrain.length);
  let silSum = 0;
  for (let i = 0; i < sampleN; i++) {
    const myC = labels[i];
    const same = [];
    const otherDists = Array.from({ length: k }, () => []);
    for (let j = 0; j < sampleN; j++) {
      if (i === j) continue;
      const d = Math.sqrt(distSq(XTrain[i], XTrain[j]));
      if (labels[j] === myC) same.push(d);
      else otherDists[labels[j]].push(d);
    }
    const a = same.length ? calcMean(same) : 0;
    const b = Math.min(...otherDists.filter((arr) => arr.length > 0).map(calcMean), a + 1e-6);
    silSum += (b - a) / Math.max(a, b, 1e-6);
  }
  const silhouette = silSum / sampleN;

  return {
    problemType,
    algorithm: `K-Means (K=${k})`,
    featureCols,
    targetCol: 'Cluster ID',
    splitRatio: 1,
    trainSize: XTrain.length,
    testSize: 0,
    scaler: { means, stds, medians },
    centroids,
    metrics: { silhouette, inertia, clusters: k },
    clusterCounts: counts,
    scatterData: XTrain.slice(0, 120).map((x, i) => ({ x: x[0], y: x[1] ?? x[0], cluster: labels[i] })),
  };
}

function predictWithModel(model, rawInput) {
  const xStd = model.featureCols.map((col) => {
    const raw = rawInput[col] === '' || rawInput[col] === undefined ? model.scaler.medians[col] : Number(rawInput[col]);
    return (raw - model.scaler.means[col]) / model.scaler.stds[col];
  });

  if (model.problemType === 'regression') {
    const val = model.weights[0] + xStd.reduce((s, v, i) => s + v * model.weights[i + 1], 0);
    return { value: Number(val.toFixed(3)), label: `${val.toFixed(2)}` };
  }
  if (model.problemType === 'classification') {
    const { classes } = model.modelParams;
    if (model.algorithm.includes('Logistic')) {
      const z = model.modelParams.bias + xStd.reduce((s, v, j) => s + v * model.modelParams.weights[j], 0);
      const prob = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
      const cls = prob >= 0.5 ? classes[1] : classes[0];
      return { value: cls, probability: prob, label: `Class ${cls} (${(prob * 100).toFixed(1)}%)` };
    }
    const logScores = [0, 1].map((cls) => {
      const st = model.modelParams.classStats[cls];
      let s = Math.log(st.prior || 1e-6);
      for (let j = 0; j < xStd.length; j++) {
        s += -0.5 * Math.log(2 * Math.PI * st.fVar[j]) - ((xStd[j] - st.fMean[j]) ** 2) / (2 * st.fVar[j]);
      }
      return s;
    });
    const maxS = Math.max(...logScores);
    const e0 = Math.exp(logScores[0] - maxS);
    const e1 = Math.exp(logScores[1] - maxS);
    const prob = e1 / (e0 + e1);
    const cls = prob >= 0.5 ? classes[1] : classes[0];
    return { value: cls, probability: prob, label: `Class ${cls} (${(prob * 100).toFixed(1)}%)` };
  }
  // K-Means
  let best = 0;
  let bestD = Infinity;
  model.centroids.forEach((c, idx) => {
    const d = xStd.reduce((s, v, j) => s + (v - c[j]) ** 2, 0);
    if (d < bestD) { bestD = d; best = idx; }
  });
  return { value: best, label: `Cluster ${best}` };
}

// ============================================================================
// MAIN APPLICATION COMPONENT
// ============================================================================
export default function App() {
  const loadWorkspace = () => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) return JSON.parse(saved);
    } catch {}
    return {
      datasets: [buildChurnDataset(), buildSalesDataset()],
      activeDatasetId: 'demo-churn',
      models: [],
      predictions: [],
      activity: [
        { id: 'act-1', time: '17:29', event: 'Initialized INSIGHT AI workspace with 2 clearly labeled demo datasets.' },
      ],
    };
  };

  const [ws, setWs] = useState(loadWorkspace);
  const [nav, setNav] = useState('overview');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [toast, setToast] = useState(null);

  useEffect(() => {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(ws)); } catch {}
  }, [ws]);

  const activeDataset = useMemo(
    () => ws.datasets.find((d) => d.id === ws.activeDatasetId) || ws.datasets[0] || null,
    [ws.datasets, ws.activeDatasetId]
  );

  const summary = useMemo(
    () => (activeDataset ? computeDatasetSummary(activeDataset) : null),
    [activeDataset]
  );

  const storageKb = useMemo(() => {
    try { return (new Blob([JSON.stringify(ws)]).size / 1024).toFixed(1); }
    catch { return '0.0'; }
  }, [ws]);

  const notify = (msg, isError = false) => {
    setToast({ msg, isError });
    setTimeout(() => setToast(null), 3200);
  };

  const logActivity = (event) => {
    const d = new Date();
    const time = `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
    setWs((prev) => ({
      ...prev,
      activity: [{ id: `act-${Date.now()}`, time, event }, ...prev.activity.slice(0, 29)],
    }));
  };

  const navItems = [
    { id: 'overview', label: 'Overview', icon: LayoutDashboard },
    { id: 'datasets', label: 'Datasets', icon: Database },
    { id: 'eda', label: 'Data Explorer', icon: BarChart3 },
    { id: 'cleaning', label: 'Data Cleaning', icon: SlidersHorizontal },
    { id: 'ml', label: 'ML Laboratory', icon: FlaskConical },
    { id: 'predictions', label: 'Predictions', icon: Target },
    { id: 'reports', label: 'Reports', icon: FileText },
    { id: 'settings', label: 'Settings', icon: Settings },
  ];

  const renderContent = () => {
    switch (nav) {
      case 'overview':
        return <OverviewPage ws={ws} activeDataset={activeDataset} storageKb={storageKb} setNav={setNav} setWs={setWs} logActivity={logActivity} notify={notify} />;
      case 'datasets':
        return <DatasetsPage ws={ws} setWs={setWs} activeDataset={activeDataset} logActivity={logActivity} notify={notify} />;
      case 'eda':
        return <EdaPage dataset={activeDataset} summary={summary} setNav={setNav} />;
      case 'cleaning':
        return <CleaningPage dataset={activeDataset} summary={summary} setWs={setWs} logActivity={logActivity} notify={notify} setNav={setNav} />;
      case 'ml':
        return <MlLabPage dataset={activeDataset} summary={summary} ws={ws} setWs={setWs} logActivity={logActivity} notify={notify} setNav={setNav} />;
      case 'predictions':
        return <PredictionsPage ws={ws} setWs={setWs} logActivity={logActivity} notify={notify} setNav={setNav} />;
      case 'reports':
        return <ReportsPage dataset={activeDataset} summary={summary} ws={ws} notify={notify} setNav={setNav} />;
      case 'settings':
        return (
          <SettingsPage
            storageKb={storageKb}
            onReset={() => {
              localStorage.removeItem(STORAGE_KEY);
              setWs({
                datasets: [buildChurnDataset(), buildSalesDataset()],
                activeDatasetId: 'demo-churn',
                models: [],
                predictions: [],
                activity: [{ id: `act-${Date.now()}`, time: 'Now', event: 'Workspace reset to default demo datasets.' }],
              });
              notify('Workspace reset to defaults');
            }}
            onClearAll={() => {
              localStorage.removeItem(STORAGE_KEY);
              setWs({ datasets: [], activeDatasetId: null, models: [], predictions: [], activity: [] });
              notify('All local workspace data cleared');
            }}
          />
        );
      default:
        return null;
    }
  };

  return (
    <div className="min-h-screen bg-[#F6F5F1] text-[#18181B] flex font-sans">
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
        .font-sans { font-family: 'Inter', system-ui, sans-serif; }
        .font-mono { font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }
        @media print {
          aside, header, .no-print { display: none !important; }
          main { padding: 0 !important; max-width: 100% !important; }
          body { background: #ffffff !important; }
        }
      `}</style>

      {/* Mobile Sidebar Backdrop */}
      {sidebarOpen && <div className="fixed inset-0 bg-slate-900/50 z-40 lg:hidden" onClick={() => setSidebarOpen(false)} />}

      {/* Deep Navy Sidebar */}
      <aside className={`fixed lg:sticky top-0 left-0 z-50 h-screen w-[240px] bg-[#0F172A] text-slate-300 flex flex-col border-r border-slate-800 transition-transform duration-200 ${
        sidebarOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'
      }`}>
        <div className="h-14 px-5 flex items-center justify-between border-b border-slate-800/80">
          <div className="flex items-center gap-2.5">
            <div className="w-6 h-6 rounded-sm bg-[#0F766E] flex items-center justify-center font-mono text-[11px] font-bold text-white">
              IA
            </div>
            <span className="font-semibold tracking-[0.12em] text-[13px] text-white">INSIGHT AI</span>
          </div>
          <button onClick={() => setSidebarOpen(false)} className="lg:hidden text-slate-400 hover:text-white"><X size={16} /></button>
        </div>

        <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-0.5">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = nav === item.id;
            return (
              <button
                key={item.id}
                onClick={() => { setNav(item.id); setSidebarOpen(false); }}
                className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-sm text-[13px] font-medium transition-colors ${
                  active ? 'bg-[#0F766E]/20 text-[#5EEAD4] border-l-2 border-[#0F766E]' : 'text-slate-300 hover:bg-slate-800/70 hover:text-white border-l-2 border-transparent'
                }`}
              >
                <Icon size={15} className={active ? 'text-[#5EEAD4]' : 'text-slate-400'} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-800/80 space-y-1.5 text-[11px] font-mono text-slate-400">
          <div className="flex justify-between"><span>Storage</span><span className="text-slate-200">{storageKb} KB</span></div>
          <div className="flex justify-between"><span>Datasets</span><span className="text-slate-200">{ws.datasets.length}</span></div>
          <div className="flex justify-between"><span>Models</span><span className="text-slate-200">{ws.models.length}</span></div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Compact Top Bar */}
        <header className="h-14 bg-white border-b border-[#E2E0D8] px-4 sm:px-6 flex items-center justify-between gap-4 sticky top-0 z-30">
          <div className="flex items-center gap-3 min-w-0">
            <button onClick={() => setSidebarOpen(true)} className="lg:hidden p-1.5 rounded-sm border border-[#E2E0D8] text-[#52525B]">
              <Menu size={16} />
            </button>
            <span className="font-mono text-[11px] uppercase tracking-[0.08em] text-[#52525B] truncate">
              {navItems.find((i) => i.id === nav)?.label}
            </span>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            {activeDataset && (
              <span className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-sm bg-[#F0FDFA] border border-[#CCFBF1] font-mono text-[11px] text-[#0F766E]">
                <Database size={11} />
                {activeDataset.name} ({activeDataset.rows.length}r)
              </span>
            )}
            <span className="inline-flex items-center gap-1 px-2 py-1 rounded-sm bg-[#F6F5F1] border border-[#E2E0D8] font-mono text-[10px] text-[#52525B]">
              <ShieldCheck size={11} className="text-[#0F766E]" /> LOCAL ENGINE
            </span>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1380px] w-full mx-auto">
          {renderContent()}
        </main>
      </div>

      {/* Toast */}
      {toast && (
        <div className={`fixed bottom-5 right-5 z-50 px-4 py-2.5 rounded-sm border text-xs font-medium flex items-center gap-2 shadow-sm ${
          toast.isError ? 'bg-[#BE123C] text-white border-[#9F1239]' : 'bg-[#0F172A] text-white border-slate-700'
        }`}>
          {toast.isError ? <AlertCircle size={14} /> : <CheckCircle2 size={14} className="text-[#5EEAD4]" />}
          <span>{toast.msg}</span>
        </div>
      )}
    </div>
  );
}

// ============================================================================
// 1. OVERVIEW PAGE
// ============================================================================
function OverviewPage({ ws, activeDataset, storageKb, setNav, setWs, logActivity, notify }) {
  const totalRows = ws.datasets.reduce((s, d) => s + d.rows.length, 0);

  const loadSample = (kind) => {
    const ds = kind === 'churn' ? buildChurnDataset() : buildSalesDataset();
    if (ws.datasets.some((d) => d.id === ds.id)) {
      setWs((p) => ({ ...p, activeDatasetId: ds.id }));
      return notify(`${ds.name} is already loaded and set active.`);
    }
    setWs((p) => ({ ...p, datasets: [ds, ...p.datasets], activeDatasetId: ds.id }));
    logActivity(`Loaded sample dataset: ${ds.name}`);
    notify(`Loaded ${ds.name}`);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-[#E2E0D8] pb-5">
        <div>
          <h1 className="text-xl font-semibold text-[#18181B]">Workspace Overview</h1>
          <p className="text-xs text-[#52525B] mt-0.5">Live metrics computed directly from your local datasets, models, and prediction logs.</p>
        </div>
        <button onClick={() => setNav('datasets')} className="inline-flex items-center gap-1.5 px-3.5 py-2 bg-[#0F766E] hover:bg-[#115E59] text-white text-xs font-medium rounded-sm self-start">
          <Upload size={13} /> Upload CSV
        </button>
      </div>

      {/* Live KPIs */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        {[
          { label: 'Uploaded Datasets', value: ws.datasets.length },
          { label: 'Total Records', value: totalRows.toLocaleString() },
          { label: 'Trained Models', value: ws.models.length },
          { label: 'Prediction Runs', value: ws.predictions.length },
          { label: 'Storage Used', value: `${storageKb} KB` },
        ].map((k) => (
          <div key={k.label} className="bg-white border border-[#E2E0D8] rounded-sm p-4">
            <p className="text-[11px] font-medium text-[#52525B]">{k.label}</p>
            <p className="font-mono text-2xl font-semibold text-[#18181B] mt-1.5">{k.value}</p>
          </div>
        ))}
      </div>

      {ws.datasets.length === 0 ? (
        <div className="bg-white border border-[#E2E0D8] rounded-sm p-10 text-center space-y-4">
          <Database size={28} className="mx-auto text-[#64748B]" />
          <h2 className="text-base font-semibold">No datasets loaded</h2>
          <p className="text-xs text-[#52525B] max-w-md mx-auto">Upload a CSV file or load one of the clearly labeled demo datasets to begin exploratory analysis and model training.</p>
          <div className="flex flex-wrap justify-center gap-2.5 pt-2">
            <button onClick={() => loadSample('churn')} className="px-4 py-2 bg-[#0F766E] text-white text-xs font-medium rounded-sm">Load Churn Demo (120 rows)</button>
            <button onClick={() => loadSample('sales')} className="px-4 py-2 border border-[#E2E0D8] text-xs font-medium rounded-sm hover:bg-[#F6F5F1]">Load Sales Demo (100 rows)</button>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Quick Links */}
          <div className="lg:col-span-7 bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-4">
            <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#52525B]">Analytical Workspaces</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {[
                { id: 'eda', title: 'Data Explorer (EDA)', desc: 'Summary stats, Pearson heatmap & distributions' },
                { id: 'cleaning', title: 'Data Cleaning', desc: 'Impute missing values, dedupe & scale safely' },
                { id: 'ml', title: 'ML Laboratory', desc: 'Leakage-free regression, classification & K-Means' },
                { id: 'predictions', title: 'Predictions', desc: 'Run single & batch scoring on saved models' },
              ].map((w) => (
                <button key={w.id} onClick={() => setNav(w.id)} className="text-left p-4 border border-[#E2E0D8] rounded-sm hover:border-[#0F766E] transition-colors group">
                  <div className="flex justify-between items-center">
                    <span className="text-sm font-medium text-[#18181B]">{w.title}</span>
                    <ArrowRight size={13} className="text-[#64748B] group-hover:text-[#0F766E]" />
                  </div>
                  <p className="text-[11px] text-[#52525B] mt-1">{w.desc}</p>
                </button>
              ))}
            </div>
          </div>

          {/* Activity Log */}
          <div className="lg:col-span-5 bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-3">
            <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#52525B]">Recent Activity</h2>
            <div className="divide-y divide-[#E2E0D8] max-h-[260px] overflow-y-auto">
              {ws.activity.slice(0, 8).map((a) => (
                <div key={a.id} className="py-2.5 flex gap-3 text-xs">
                  <span className="font-mono text-[10px] text-[#64748B] shrink-0 mt-0.5">{a.time}</span>
                  <span className="text-[#18181B]">{a.event}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================================
// 2. DATASETS PAGE
// ============================================================================
function DatasetsPage({ ws, setWs, activeDataset, logActivity, notify }) {
  const fileRef = useRef(null);
  const [previewId, setPreviewId] = useState(null);
  const [colSearch, setColSearch] = useState('');
  const [page, setPage] = useState(0);

  const handleFile = (file) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.csv')) return notify('Only .csv files are supported.', true);
    if (file.size > 5 * 1024 * 1024) return notify('File exceeds 5MB limit.', true);
    const reader = new FileReader();
    reader.onload = (e) => {
      try {
        const { columns, rows } = parseCsvText(String(e.target.result || ''));
        if (rows.length === 0) return notify('CSV contains no data rows.', true);
        const ds = {
          id: `ds-${Date.now()}`,
          name: sanitizeFilename(file.name.replace(/\.csv$/i, '')),
          isDemo: false,
          createdAt: new Date().toISOString().slice(0, 10),
          columns,
          originalRows: rows.map((r) => ({ ...r })),
          rows,
          history: [],
        };
        setWs((p) => ({ ...p, datasets: [ds, ...p.datasets], activeDatasetId: ds.id }));
        logActivity(`Uploaded CSV "${ds.name}" (${rows.length} rows, ${columns.length} cols)`);
        notify(`Uploaded ${ds.name}`);
      } catch (err) {
        notify(err.message || 'Malformed CSV file.', true);
      }
    };
    reader.readAsText(file);
  };

  const previewDs = ws.datasets.find((d) => d.id === previewId);
  const previewCols = previewDs
    ? previewDs.columns.filter((c) => c.toLowerCase().includes(colSearch.toLowerCase()))
    : [];
  const pageSize = 10;
  const pageRows = previewDs ? previewDs.rows.slice(page * pageSize, (page + 1) * pageSize) : [];

  return (
    <div className="space-y-6">
      <div className="border-b border-[#E2E0D8] pb-5">
        <h1 className="text-xl font-semibold">Datasets</h1>
        <p className="text-xs text-[#52525B] mt-0.5">Upload CSV files (max 5MB) or load demo datasets. Exports neutralize spreadsheet formula injection.</p>
      </div>

      {/* Upload Dropzone & Demo Loaders */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => { e.preventDefault(); handleFile(e.dataTransfer.files?.[0]); }}
          onClick={() => fileRef.current?.click()}
          className="lg:col-span-7 bg-white border border-dashed border-[#CBD5E1] hover:border-[#0F766E] rounded-sm p-6 text-center cursor-pointer transition-colors"
        >
          <input ref={fileRef} type="file" accept=".csv" className="hidden" onChange={(e) => { handleFile(e.target.files?.[0]); e.target.value = ''; }} />
          <Upload size={20} className="mx-auto text-[#0F766E] mb-2" />
          <p className="text-xs font-medium text-[#18181B]">Click to browse or drag & drop a CSV file</p>
          <p className="font-mono text-[10px] text-[#64748B] mt-1">Validated: .csv only · Max 5 MB · Automatic type inference</p>
        </div>

        <div className="lg:col-span-5 bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-2.5">
          <p className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#52525B]">Sample Datasets</p>
          <button
            onClick={() => {
              const ds = buildChurnDataset();
              if (!ws.datasets.some((d) => d.id === ds.id)) {
                setWs((p) => ({ ...p, datasets: [ds, ...p.datasets], activeDatasetId: ds.id }));
                logActivity(`Loaded sample dataset: ${ds.name}`);
              } else {
                setWs((p) => ({ ...p, activeDatasetId: ds.id }));
              }
              notify('SaaS Customer Churn set active');
            }}
            className="w-full text-left px-3 py-2 border border-[#E2E0D8] rounded-sm text-xs hover:border-[#0F766E] flex justify-between"
          >
            <span>SaaS Customer Churn (Demo)</span><span className="font-mono text-[#64748B]">120r</span>
          </button>
          <button
            onClick={() => {
              const ds = buildSalesDataset();
              if (!ws.datasets.some((d) => d.id === ds.id)) {
                setWs((p) => ({ ...p, datasets: [ds, ...p.datasets], activeDatasetId: ds.id }));
                logActivity(`Loaded sample dataset: ${ds.name}`);
              } else {
                setWs((p) => ({ ...p, activeDatasetId: ds.id }));
              }
              notify('Regional Sales Performance set active');
            }}
            className="w-full text-left px-3 py-2 border border-[#E2E0D8] rounded-sm text-xs hover:border-[#0F766E] flex justify-between"
          >
            <span>Regional Sales Performance (Demo)</span><span className="font-mono text-[#64748B]">100r</span>
          </button>
        </div>
      </div>

      {/* Datasets Table */}
      <div className="bg-white border border-[#E2E0D8] rounded-sm overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="bg-[#F6F5F1] border-b border-[#E2E0D8] font-mono text-[10px] uppercase text-[#52525B]">
            <tr>
              <th className="py-3 px-4">Dataset Name</th>
              <th className="px-4 text-right">Rows</th>
              <th className="px-4 text-right">Cols</th>
              <th className="px-4 text-right">Num / Cat</th>
              <th className="px-4 text-right">Missing</th>
              <th className="px-4">Created</th>
              <th className="px-4 text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#E2E0D8]">
            {ws.datasets.map((d) => {
              const s = computeDatasetSummary(d);
              const isActive = activeDataset?.id === d.id;
              return (
                <tr key={d.id} className={isActive ? 'bg-[#F0FDFA]/50' : ''}>
                  <td className="py-3 px-4 font-medium">
                    {d.name}
                    {d.isDemo && <span className="ml-2 font-mono text-[9px] uppercase px-1.5 py-0.5 rounded-sm bg-[#F6F5F1] border border-[#E2E0D8] text-[#52525B]">DEMO</span>}
                    {isActive && <span className="ml-2 font-mono text-[9px] uppercase px-1.5 py-0.5 rounded-sm bg-[#CCFBF1] text-[#0F766E]">ACTIVE</span>}
                  </td>
                  <td className="px-4 text-right font-mono">{d.rows.length}</td>
                  <td className="px-4 text-right font-mono">{d.columns.length}</td>
                  <td className="px-4 text-right font-mono">{s.numericCols.length} / {s.categoricalCols.length}</td>
                  <td className={`px-4 text-right font-mono ${s.missingTotal > 0 ? 'text-[#B45309] font-medium' : ''}`}>{s.missingTotal}</td>
                  <td className="px-4 font-mono text-[#64748B]">{d.createdAt}</td>
                  <td className="px-4 text-right space-x-2 whitespace-nowrap">
                    {!isActive && (
                      <button onClick={() => { setWs((p) => ({ ...p, activeDatasetId: d.id })); notify(`Active: ${d.name}`); }} className="text-[#0F766E] hover:underline font-medium">Set Active</button>
                    )}
                    <button onClick={() => { setPreviewId(d.id); setPage(0); }} className="text-[#52525B] hover:text-[#18181B]" title="Preview"><Eye size={14} className="inline" /></button>
                    <button onClick={() => downloadTextFile(`${d.name}.csv`, rowsToCsv(d.columns, d.rows))} className="text-[#52525B] hover:text-[#0F766E]" title="Download safe CSV"><Download size={14} className="inline" /></button>
                    <button onClick={() => {
                      setWs((p) => {
                        const rem = p.datasets.filter((x) => x.id !== d.id);
                        return { ...p, datasets: rem, activeDatasetId: p.activeDatasetId === d.id ? rem[0]?.id || null : p.activeDatasetId };
                      });
                      logActivity(`Deleted dataset "${d.name}"`);
                      notify(`Deleted ${d.name}`);
                    }} className="text-[#64748B] hover:text-[#BE123C]" title="Delete"><Trash2 size={14} className="inline" /></button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Paginated Preview Table */}
      {previewDs && (
        <div className="bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-sm font-semibold">Preview: {previewDs.name}</h2>
            <div className="flex items-center gap-2">
              <input value={colSearch} onChange={(e) => setColSearch(e.target.value)} placeholder="Search columns..." className="px-2.5 py-1 text-xs border border-[#E2E0D8] rounded-sm" />
              <button onClick={() => setPreviewId(null)} className="p-1 hover:bg-[#F6F5F1]"><X size={15} /></button>
            </div>
          </div>
          <div className="overflow-x-auto border border-[#E2E0D8]">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-[#F6F5F1] border-b border-[#E2E0D8]">
                <tr>{previewCols.map((c) => <th key={c} className="py-2 px-3 whitespace-nowrap">{c}</th>)}</tr>
              </thead>
              <tbody className="divide-y divide-[#E2E0D8]">
                {pageRows.map((r, i) => (
                  <tr key={i}>
                    {previewCols.map((c) => (
                      <td key={c} className={`py-1.5 px-3 whitespace-nowrap ${isMissing(r[c]) ? 'text-[#B45309] italic' : ''}`}>
                        {isMissing(r[c]) ? 'NULL' : String(r[c])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="flex justify-between items-center text-xs font-mono text-[#52525B]">
            <span>Showing {page * pageSize + 1}–{Math.min(previewDs.rows.length, (page + 1) * pageSize)} of {previewDs.rows.length}</span>
            <div className="flex gap-2">
              <button disabled={page === 0} onClick={() => setPage((p) => p - 1)} className="px-2.5 py-1 border border-[#E2E0D8] rounded-sm disabled:opacity-40">Prev</button>
              <button disabled={(page + 1) * pageSize >= previewDs.rows.length} onClick={() => setPage((p) => p + 1)} className="px-2.5 py-1 border border-[#E2E0D8] rounded-sm disabled:opacity-40">Next</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================================
// 3. DATA EXPLORER (GENUINE EDA ENGINE + SVG CHARTS)
// ============================================================================
function EdaPage({ dataset, summary, setNav }) {
  const [histCol, setHistCol] = useState('');
  const [catCol, setCatCol] = useState('');
  const [scatX, setScatX] = useState('');
  const [scatY, setScatY] = useState('');

  useEffect(() => {
    if (summary) {
      setHistCol(summary.numericCols[0] || '');
      setCatCol(summary.categoricalCols[0] || '');
      setScatX(summary.numericCols[0] || '');
      setScatY(summary.numericCols[1] || summary.numericCols[0] || '');
    }
  }, [dataset?.id]);

  if (!dataset || !summary) {
    return <EmptyState title="No active dataset" desc="Upload or load a dataset to run exploratory data analysis." cta="Go to Datasets" onAction={() => setNav('datasets')} />;
  }

  // Histogram bins
  const histData = (() => {
    const vals = summary.numericStats[histCol]?.values || [];
    if (!vals.length) return [];
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const bins = 10;
    const width = (max - min) / bins || 1;
    const counts = Array(bins).fill(0);
    vals.forEach((v) => {
      const idx = Math.min(bins - 1, Math.floor((v - min) / width));
      counts[idx]++;
    });
    return counts.map((count, i) => ({ label: (min + i * width).toFixed(1), count }));
  })();

  // Strongest correlation observation
  let strongestPair = { c1: '', c2: '', r: 0 };
  for (let i = 0; i < summary.numericCols.length; i++) {
    for (let j = i + 1; j < summary.numericCols.length; j++) {
      const r = summary.corrMatrix[i][j];
      if (Math.abs(r) > Math.abs(strongestPair.r)) {
        strongestPair = { c1: summary.numericCols[i], c2: summary.numericCols[j], r };
      }
    }
  }

  return (
    <div className="space-y-6">
      <div className="border-b border-[#E2E0D8] pb-5 flex flex-wrap justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold">Data Explorer (EDA)</h1>
          <p className="text-xs text-[#52525B] mt-0.5">All statistics and visualisations are computed live from <span className="font-mono text-[#18181B]">{dataset.name}</span>.</p>
        </div>
        <span className="font-mono text-xs text-[#52525B] self-end">
          {dataset.rows.length} rows · {dataset.columns.length} cols · {summary.duplicates} duplicates
        </span>
      </div>

      {/* Numeric Summary Statistics Table */}
      <div className="bg-white border border-[#E2E0D8] rounded-sm overflow-x-auto">
        <div className="px-4 py-3 border-b border-[#E2E0D8] text-xs font-semibold text-[#18181B]">Numeric Summary Statistics</div>
        <table className="w-full text-left text-[11px] font-mono">
          <thead className="bg-[#F6F5F1] border-b border-[#E2E0D8] text-[#52525B]">
            <tr>
              <th className="py-2.5 px-3">Column</th><th className="px-2 text-right">Count</th><th className="px-2 text-right">Miss</th>
              <th className="px-2 text-right">Unique</th><th className="px-2 text-right">Mean</th><th className="px-2 text-right">Median</th>
              <th className="px-2 text-right">Std</th><th className="px-2 text-right">Min</th><th className="px-2 text-right">Q1</th>
              <th className="px-2 text-right">Q3</th><th className="px-2 text-right">Max</th><th className="px-3 text-right">Outliers</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#E2E0D8]">
            {summary.numericCols.map((c) => {
              const s = summary.numericStats[c];
              return (
                <tr key={c}>
                  <td className="py-2 px-3 font-medium text-[#18181B]">{c}</td>
                  <td className="px-2 text-right">{s.count}</td>
                  <td className={`px-2 text-right ${s.missing > 0 ? 'text-[#B45309] font-semibold' : ''}`}>{s.missing}</td>
                  <td className="px-2 text-right">{s.unique}</td>
                  <td className="px-2 text-right">{s.mean.toFixed(2)}</td>
                  <td className="px-2 text-right">{s.median.toFixed(2)}</td>
                  <td className="px-2 text-right">{s.std.toFixed(2)}</td>
                  <td className="px-2 text-right">{s.min.toFixed(2)}</td>
                  <td className="px-2 text-right">{s.q1.toFixed(2)}</td>
                  <td className="px-2 text-right">{s.q3.toFixed(2)}</td>
                  <td className="px-2 text-right">{s.max.toFixed(2)}</td>
                  <td className={`px-3 text-right ${s.outliers > 0 ? 'text-[#BE123C]' : ''}`}>{s.outliers}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Histogram */}
        <div className="bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-4">
          <div className="flex justify-between items-center">
            <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#52525B]">Histogram</h2>
            <select value={histCol} onChange={(e) => setHistCol(e.target.value)} className="px-2 py-1 text-xs font-mono border border-[#E2E0D8] rounded-sm">
              {summary.numericCols.map((c) => <option key={c}>{c}</option>)}
            </select>
          </div>
          <svg viewBox="0 0 360 160" className="w-full h-40">
            {histData.map((b, i) => {
              const maxC = Math.max(1, ...histData.map((x) => x.count));
              const h = (b.count / maxC) * 125;
              const x = 10 + i * 34;
              return (
                <g key={i}>
                  <rect x={x} y={140 - h} width="26" height={h} fill="#0F766E" rx="1">
                    <title>{b.label}: {b.count} rows</title>
                  </rect>
                  <text x={x + 13} y={154} textAnchor="middle" className="fill-[#64748B] font-mono text-[8px]">{b.label}</text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Scatter Plot */}
        <div className="bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-4">
          <div className="flex flex-wrap justify-between items-center gap-2">
            <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#52525B]">Scatter Plot</h2>
            <div className="flex gap-1.5">
              <select value={scatX} onChange={(e) => setScatX(e.target.value)} className="px-2 py-1 text-[11px] font-mono border border-[#E2E0D8] rounded-sm">
                {summary.numericCols.map((c) => <option key={c}>{c}</option>)}
              </select>
              <select value={scatY} onChange={(e) => setScatY(e.target.value)} className="px-2 py-1 text-[11px] font-mono border border-[#E2E0D8] rounded-sm">
                {summary.numericCols.map((c) => <option key={c}>{c}</option>)}
              </select>
            </div>
          </div>
          <ScatterSvg rows={dataset.rows} xCol={scatX} yCol={scatY} />
        </div>

        {/* Categorical Bar Chart */}
        {summary.categoricalCols.length > 0 && (
          <div className="bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-4">
            <div className="flex justify-between items-center">
              <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#52525B]">Categorical Frequencies</h2>
              <select value={catCol} onChange={(e) => setCatCol(e.target.value)} className="px-2 py-1 text-xs font-mono border border-[#E2E0D8] rounded-sm">
                {summary.categoricalCols.map((c) => <option key={c}>{c}</option>)}
              </select>
            </div>
            <div className="space-y-2.5">
              {(summary.categoricalStats[catCol]?.topFreqs || []).map(([label, count]) => (
                <div key={label} className="space-y-1 text-xs">
                  <div className="flex justify-between font-mono"><span>{label}</span><span>{count}</span></div>
                  <div className="h-2 bg-[#F6F5F1]"><div className="h-full bg-[#0F172A]" style={{ width: `${(count / dataset.rows.length) * 100}%` }} /></div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Pearson Correlation Heatmap */}
        <div className="bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-4 overflow-x-auto">
          <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#52525B]">Pearson Correlation Heatmap (-1 to +1)</h2>
          <table className="w-full text-[10px] font-mono border-collapse">
            <thead>
              <tr>
                <th className="p-1" />
                {summary.numericCols.map((c) => <th key={c} className="p-1 text-center text-[#52525B]">{c.slice(0, 8)}</th>)}
              </tr>
            </thead>
            <tbody>
              {summary.numericCols.map((c1, i) => (
                <tr key={c1}>
                  <td className="p-1 font-medium text-[#18181B]">{c1.slice(0, 10)}</td>
                  {summary.numericCols.map((c2, j) => {
                    const r = summary.corrMatrix[i][j];
                    const bg = r >= 0
                      ? `rgba(15, 118, 110, ${Math.min(0.9, Math.abs(r))})`
                      : `rgba(190, 18, 60, ${Math.min(0.85, Math.abs(r))})`;
                    return (
                      <td key={c2} className="p-1.5 text-center border border-white" style={{ backgroundColor: bg, color: Math.abs(r) > 0.45 ? '#fff' : '#18181B' }}>
                        {r.toFixed(2)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Factual Observations */}
      <div className="bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-2 text-xs">
        <div className="flex items-center gap-2 font-semibold text-[#18181B]"><Info size={14} className="text-[#0F766E]" /> Statistical Observations</div>
        <p className="text-[#52525B]">
          • Strongest linear association observed between <span className="font-mono text-[#18181B]">{strongestPair.c1}</span> and <span className="font-mono text-[#18181B]">{strongestPair.c2}</span> (r = <span className="font-mono">{strongestPair.r.toFixed(2)}</span>). Correlation reflects co-variation in this dataset and does not imply causation.
        </p>
        <p className="text-[#52525B]">
          • Total missing cells detected: <span className="font-mono text-[#B45309] font-medium">{summary.missingTotal}</span>. Duplicate rows: <span className="font-mono">{summary.duplicates}</span>.
        </p>
      </div>
    </div>
  );
}

function ScatterSvg({ rows, xCol, yCol }) {
  const pts = rows
    .filter((r) => !isMissing(r[xCol]) && !isMissing(r[yCol]))
    .map((r) => ({ x: Number(r[xCol]), y: Number(r[yCol]) }))
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (!pts.length) return <p className="text-xs text-[#64748B]">No numeric pairs available.</p>;
  const minX = Math.min(...pts.map((p) => p.x));
  const maxX = Math.max(...pts.map((p) => p.x)) || minX + 1;
  const minY = Math.min(...pts.map((p) => p.y));
  const maxY = Math.max(...pts.map((p) => p.y)) || minY + 1;

  return (
    <svg viewBox="0 0 360 160" className="w-full h-40 border border-[#F6F5F1] bg-[#FAFAFA]">
      {pts.slice(0, 150).map((p, i) => {
        const cx = 18 + ((p.x - minX) / (maxX - minX)) * 324;
        const cy = 142 - ((p.y - minY) / (maxY - minY)) * 124;
        return <circle key={i} cx={cx} cy={cy} r="2.8" fill="#0F766E" fillOpacity="0.65"><title>({p.x}, {p.y})</title></circle>;
      })}
    </svg>
  );
}

// ============================================================================
// 4. DATA CLEANING WORKSPACE (NON-DESTRUCTIVE WITH UNDO & RESET)
// ============================================================================
function CleaningPage({ dataset, summary, setWs, logActivity, notify, setNav }) {
  const [targetCol, setTargetCol] = useState('');
  const [renameVal, setRenameVal] = useState('');

  useEffect(() => {
    if (dataset) setTargetCol(dataset.columns[0] || '');
  }, [dataset?.id]);

  if (!dataset || !summary) {
    return <EmptyState title="No active dataset" desc="Select a dataset to perform non-destructive cleaning." cta="Go to Datasets" onAction={() => setNav('datasets')} />;
  }

  const applyTransform = (label, updater) => {
    setWs((prev) => ({
      ...prev,
      datasets: prev.datasets.map((d) => {
        if (d.id !== dataset.id) return d;
        const snapshot = { label, columns: [...d.columns], rows: d.rows.map((r) => ({ ...r })) };
        const next = updater({ columns: [...d.columns], rows: d.rows.map((r) => ({ ...r })) });
        return { ...d, columns: next.columns, rows: next.rows, history: [...d.history, snapshot] };
      }),
    }));
    logActivity(`Cleaned "${dataset.name}": ${label}`);
    notify(`Applied: ${label}`);
  };

  const undoLast = () => {
    if (!dataset.history.length) return;
    setWs((prev) => ({
      ...prev,
      datasets: prev.datasets.map((d) => {
        if (d.id !== dataset.id) return d;
        const last = d.history[d.history.length - 1];
        return { ...d, columns: last.columns, rows: last.rows, history: d.history.slice(0, -1) };
      }),
    }));
    notify('Reverted last cleaning operation');
  };

  const resetOriginal = () => {
    setWs((prev) => ({
      ...prev,
      datasets: prev.datasets.map((d) =>
        d.id === dataset.id ? { ...d, rows: d.originalRows.map((r) => ({ ...r })), columns: Object.keys(d.originalRows[0] || {}), history: [] } : d
      ),
    }));
    notify('Dataset reset to original upload');
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-[#E2E0D8] pb-5 flex flex-wrap justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold">Data Cleaning Workspace</h1>
          <p className="text-xs text-[#52525B] mt-0.5">Original data is preserved. Undo or reset transformations at any time.</p>
        </div>
        <div className="flex gap-2">
          <button disabled={!dataset.history.length} onClick={undoLast} className="inline-flex items-center gap-1.5 px-3 py-1.5 border border-[#E2E0D8] bg-white rounded-sm text-xs disabled:opacity-40"><Undo2 size={13} /> Undo</button>
          <button onClick={resetOriginal} className="inline-flex items-center gap-1.5 px-3 py-1.5 border border-[#E2E0D8] bg-white rounded-sm text-xs hover:text-[#BE123C]"><RotateCcw size={13} /> Reset Original</button>
        </div>
      </div>

      {/* Live Summary */}
      <div className="grid grid-cols-3 gap-4">
        <div className="bg-white border border-[#E2E0D8] rounded-sm p-4"><p className="text-[11px] text-[#52525B]">Current Rows</p><p className="font-mono text-xl font-semibold mt-1">{dataset.rows.length} <span className="text-[10px] text-[#64748B]">(orig {dataset.originalRows.length})</span></p></div>
        <div className="bg-white border border-[#E2E0D8] rounded-sm p-4"><p className="text-[11px] text-[#52525B]">Missing Cells</p><p className="font-mono text-xl font-semibold mt-1 text-[#B45309]">{summary.missingTotal}</p></div>
        <div className="bg-white border border-[#E2E0D8] rounded-sm p-4"><p className="text-[11px] text-[#52525B]">Transform Steps</p><p className="font-mono text-xl font-semibold mt-1">{dataset.history.length}</p></div>
      </div>

      {/* Operations */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <div className="bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-3">
          <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#52525B]">Missing Values & Duplicates</h2>
          <div className="flex flex-wrap gap-2">
            <button onClick={() => applyTransform('Drop rows with missing values', ({ columns, rows }) => ({ columns, rows: rows.filter((r) => columns.every((c) => !isMissing(r[c]))) }))} className="px-3 py-2 border border-[#E2E0D8] rounded-sm text-xs hover:border-[#0F766E]">Drop Missing Rows</button>
            <button onClick={() => applyTransform('Mean imputation (numeric)', ({ columns, rows }) => {
              summary.numericCols.forEach((c) => {
                const m = summary.numericStats[c].mean;
                rows.forEach((r) => { if (isMissing(r[c])) r[c] = Number(m.toFixed(2)); });
              });
              return { columns, rows };
            })} className="px-3 py-2 border border-[#E2E0D8] rounded-sm text-xs hover:border-[#0F766E]">Impute Mean</button>
            <button onClick={() => applyTransform('Median imputation (numeric)', ({ columns, rows }) => {
              summary.numericCols.forEach((c) => {
                const med = summary.numericStats[c].median;
                rows.forEach((r) => { if (isMissing(r[c])) r[c] = Number(med.toFixed(2)); });
              });
              return { columns, rows };
            })} className="px-3 py-2 border border-[#E2E0D8] rounded-sm text-xs hover:border-[#0F766E]">Impute Median</button>
            <button onClick={() => applyTransform('Remove duplicate rows', ({ columns, rows }) => {
              const seen = new Set();
              const deduped = rows.filter((r) => {
                const k = columns.map((c) => JSON.stringify(r[c])).join('|');
                if (seen.has(k)) return false;
                seen.add(k);
                return true;
              });
              return { columns, rows: deduped };
            })} className="px-3 py-2 border border-[#E2E0D8] rounded-sm text-xs hover:border-[#0F766E]">Remove Duplicates</button>
          </div>
        </div>

        <div className="bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-3">
          <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#52525B]">Column Operations</h2>
          <select value={targetCol} onChange={(e) => setTargetCol(e.target.value)} className="w-full px-3 py-2 text-xs font-mono border border-[#E2E0D8] rounded-sm">
            {dataset.columns.map((c) => <option key={c}>{c}</option>)}
          </select>
          <div className="flex gap-2">
            <input value={renameVal} onChange={(e) => setRenameVal(e.target.value)} placeholder="New column name" className="flex-1 px-3 py-1.5 text-xs border border-[#E2E0D8] rounded-sm" />
            <button onClick={() => {
              if (!renameVal.trim() || dataset.columns.includes(renameVal.trim())) return notify('Enter a unique column name', true);
              const nextName = renameVal.trim();
              applyTransform(`Rename ${targetCol} → ${nextName}`, ({ columns, rows }) => ({
                columns: columns.map((c) => (c === targetCol ? nextName : c)),
                rows: rows.map((r) => { const n = { ...r, [nextName]: r[targetCol] }; delete n[targetCol]; return n; }),
              }));
              setRenameVal('');
            }} className="px-3 py-1.5 bg-[#0F766E] text-white text-xs rounded-sm">Rename</button>
          </div>
          <div className="flex flex-wrap gap-2">
            <button onClick={() => {
              if (dataset.columns.length <= 2) return notify('Cannot drop remaining columns', true);
              applyTransform(`Drop column ${targetCol}`, ({ columns, rows }) => ({
                columns: columns.filter((c) => c !== targetCol),
                rows: rows.map((r) => { const n = { ...r }; delete n[targetCol]; return n; }),
              }));
            }} className="px-3 py-1.5 border border-[#BE123C]/40 text-[#BE123C] rounded-sm text-xs">Drop Column</button>
            {summary.numericCols.includes(targetCol) && (
              <button onClick={() => applyTransform(`Min-Max scale ${targetCol}`, ({ columns, rows }) => {
                const { min, max } = summary.numericStats[targetCol];
                const span = max - min || 1;
                rows.forEach((r) => { if (!isMissing(r[targetCol])) r[targetCol] = Number(((Number(r[targetCol]) - min) / span).toFixed(4)); });
                return { columns, rows };
              })} className="px-3 py-1.5 border border-[#E2E0D8] rounded-sm text-xs hover:border-[#0F766E]">Min-Max Scale</button>
            )}
          </div>
        </div>
      </div>

      {/* Transformation History */}
      <div className="bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-2">
        <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#52525B]">Transformation History</h2>
        {dataset.history.length === 0 ? (
          <p className="text-xs text-[#64748B]">No transformations applied yet.</p>
        ) : (
          <ol className="text-xs font-mono space-y-1.5 list-decimal list-inside text-[#18181B]">
            {dataset.history.map((h, i) => <li key={i}>{h.label}</li>)}
          </ol>
        )}
      </div>
    </div>
  );
}

// ============================================================================
// 5. ML LABORATORY (GENUINE IN-BROWSER TRAINING PIPELINES)
// ============================================================================
function MlLabPage({ dataset, summary, ws, setWs, logActivity, notify, setNav }) {
  const [problemType, setProblemType] = useState('regression');
  const [algorithm, setAlgorithm] = useState('linear');
  const [targetCol, setTargetCol] = useState('');
  const [featureCols, setFeatureCols] = useState([]);
  const [splitRatio, setSplitRatio] = useState(0.8);
  const [kClusters, setKClusters] = useState(3);
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (summary && summary.numericCols.length > 0) {
      const last = summary.numericCols[summary.numericCols.length - 1];
      setTargetCol(last);
      setFeatureCols(summary.numericCols.filter((c) => c !== last).slice(0, 4));
    }
  }, [dataset?.id]);

  if (!dataset || !summary) {
    return <EmptyState title="No active dataset" desc="Load a dataset to train genuine machine learning pipelines." cta="Go to Datasets" onAction={() => setNav('datasets')} />;
  }

  const handleTrain = () => {
    try {
      const res = trainPipeline({ dataset, problemType, algorithm, targetCol, featureCols, splitRatio, kClusters });
      const saved = { id: `mdl-${Date.now()}`, name: `${res.algorithm} — ${targetCol}`, datasetName: dataset.name, createdAt: new Date().toISOString().slice(0, 10), ...res };
      setResult(saved);
      setWs((p) => ({ ...p, models: [saved, ...p.models] }));
      logActivity(`Trained ${saved.algorithm} on "${dataset.name}" (${targetCol})`);
      notify(`Model trained & saved to workspace`);
    } catch (err) {
      notify(err.message, true);
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-[#E2E0D8] pb-5">
        <h1 className="text-xl font-semibold">ML Laboratory</h1>
        <p className="text-xs text-[#52525B] mt-0.5">Leakage-free client-side pipelines: imputation and standardization fit on the training split only.</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Config Panel */}
        <div className="lg:col-span-5 bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-4">
          <div>
            <label className="block text-[11px] font-medium text-[#52525B] mb-1">Problem Type</label>
            <select
              value={problemType}
              onChange={(e) => {
                const pt = e.target.value;
                setProblemType(pt);
                setAlgorithm(pt === 'regression' ? 'linear' : pt === 'classification' ? 'logistic' : 'kmeans');
              }}
              className="w-full px-3 py-2 text-xs border border-[#E2E0D8] rounded-sm"
            >
              <option value="regression">Regression</option>
              <option value="classification">Classification (Binary 0/1)</option>
              <option value="clustering">Clustering (Unsupervised)</option>
            </select>
          </div>

          <div>
            <label className="block text-[11px] font-medium text-[#52525B] mb-1">Algorithm</label>
            <select value={algorithm} onChange={(e) => setAlgorithm(e.target.value)} className="w-full px-3 py-2 text-xs border border-[#E2E0D8] rounded-sm">
              {problemType === 'regression' && (<><option value="linear">Linear Regression (OLS)</option><option value="ridge">Ridge Regression (L2)</option></>)}
              {problemType === 'classification' && (<><option value="logistic">Logistic Regression (GD)</option><option value="nb">Gaussian Naive Bayes</option></>)}
              {problemType === 'clustering' && <option value="kmeans">K-Means Clustering</option>}
            </select>
          </div>

          {problemType !== 'clustering' ? (
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-[11px] font-medium text-[#52525B] mb-1">Target Column</label>
                <select value={targetCol} onChange={(e) => setTargetCol(e.target.value)} className="w-full px-2.5 py-2 text-xs font-mono border border-[#E2E0D8] rounded-sm">
                  {summary.numericCols.map((c) => <option key={c}>{c}</option>)}
                </select>
              </div>
              <div>
                <label className="block text-[11px] font-medium text-[#52525B] mb-1">Train / Test Split</label>
                <select value={splitRatio} onChange={(e) => setSplitRatio(Number(e.target.value))} className="w-full px-2.5 py-2 text-xs font-mono border border-[#E2E0D8] rounded-sm">
                  <option value={0.8}>80 / 20</option>
                  <option value={0.7}>70 / 30</option>
                </select>
              </div>
            </div>
          ) : (
            <div>
              <label className="block text-[11px] font-medium text-[#52525B] mb-1">Clusters (K = {kClusters})</label>
              <input type="range" min="2" max="5" value={kClusters} onChange={(e) => setKClusters(Number(e.target.value))} className="w-full accent-[#0F766E]" />
            </div>
          )}

          <div>
            <label className="block text-[11px] font-medium text-[#52525B] mb-1.5">Feature Columns (Numeric)</label>
            <div className="space-y-1.5 max-h-40 overflow-y-auto border border-[#E2E0D8] p-2.5 rounded-sm bg-[#F6F5F1]">
              {summary.numericCols.filter((c) => problemType === 'clustering' || c !== targetCol).map((c) => (
                <label key={c} className="flex items-center gap-2 text-xs font-mono cursor-pointer">
                  <input
                    type="checkbox"
                    checked={featureCols.includes(c)}
                    onChange={(e) => setFeatureCols((p) => (e.target.checked ? [...p, c] : p.filter((x) => x !== c)))}
                    className="accent-[#0F766E]"
                  />
                  {c}
                </label>
              ))}
            </div>
          </div>

          <button onClick={handleTrain} className="w-full py-2.5 bg-[#0F766E] hover:bg-[#115E59] text-white text-xs font-medium rounded-sm flex items-center justify-center gap-2">
            <Play size={13} /> Train & Evaluate Model
          </button>
        </div>

        {/* Evaluation Output */}
        <div className="lg:col-span-7 bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-5">
          {!result ? (
            <div className="h-full flex flex-col items-center justify-center text-center py-12 text-[#64748B] space-y-2">
              <FlaskConical size={26} />
              <p className="text-xs">Configure features and train a pipeline to view held-out evaluation metrics.</p>
            </div>
          ) : (
            <>
              <div className="flex justify-between items-start border-b border-[#E2E0D8] pb-3">
                <div>
                  <h2 className="text-sm font-semibold">{result.algorithm}</h2>
                  <p className="font-mono text-[10px] text-[#52525B]">Train: {result.trainSize} rows · Test: {result.testSize} rows · Target: {result.targetCol}</p>
                </div>
                <button onClick={() => setNav('predictions')} className="text-xs text-[#0F766E] font-medium hover:underline">Run Predictions →</button>
              </div>

              {result.problemType === 'regression' && (
                <>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono">
                    {[
                      { k: 'MAE', v: result.metrics.mae.toFixed(2) },
                      { k: 'MSE', v: result.metrics.mse.toFixed(2) },
                      { k: 'RMSE', v: result.metrics.rmse.toFixed(2) },
                      { k: 'R²', v: result.metrics.r2.toFixed(3) },
                    ].map((m) => (
                      <div key={m.k} className="p-3 bg-[#F6F5F1] border border-[#E2E0D8] rounded-sm"><p className="text-[10px] text-[#52525B]">{m.k}</p><p className="text-base font-semibold mt-0.5">{m.v}</p></div>
                    ))}
                  </div>
                  <p className="text-[11px] font-medium text-[#52525B]">Actual vs. Predicted (Test Split)</p>
                  <ActualPredictedSvg data={result.plotData} />
                </>
              )}

              {result.problemType === 'classification' && (
                <>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono">
                    {[
                      { k: 'Accuracy', v: `${(result.metrics.accuracy * 100).toFixed(1)}%` },
                      { k: 'Precision', v: `${(result.metrics.precision * 100).toFixed(1)}%` },
                      { k: 'Recall', v: `${(result.metrics.recall * 100).toFixed(1)}%` },
                      { k: 'F1 Score', v: result.metrics.f1.toFixed(3) },
                    ].map((m) => (
                      <div key={m.k} className="p-3 bg-[#F6F5F1] border border-[#E2E0D8] rounded-sm"><p className="text-[10px] text-[#52525B]">{m.k}</p><p className="text-base font-semibold mt-0.5">{m.v}</p></div>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 gap-2 max-w-xs font-mono text-xs pt-2">
                    <div className="p-3 bg-[#F0FDFA] border border-[#CCFBF1] text-center"><p className="text-[10px] text-[#0F766E]">TN</p><p className="text-lg font-semibold">{result.confusionMatrix.tn}</p></div>
                    <div className="p-3 bg-[#FEF2F2] border border-[#FECACA] text-center"><p className="text-[10px] text-[#BE123C]">FP</p><p className="text-lg font-semibold">{result.confusionMatrix.fp}</p></div>
                    <div className="p-3 bg-[#FEF2F2] border border-[#FECACA] text-center"><p className="text-[10px] text-[#BE123C]">FN</p><p className="text-lg font-semibold">{result.confusionMatrix.fn}</p></div>
                    <div className="p-3 bg-[#F0FDFA] border border-[#CCFBF1] text-center"><p className="text-[10px] text-[#0F766E]">TP</p><p className="text-lg font-semibold">{result.confusionMatrix.tp}</p></div>
                  </div>
                </>
              )}

              {result.problemType === 'clustering' && (
                <>
                  <div className="grid grid-cols-2 gap-3 font-mono">
                    <div className="p-3 bg-[#F6F5F1] border border-[#E2E0D8] rounded-sm"><p className="text-[10px] text-[#52525B]">Approx. Silhouette</p><p className="text-base font-semibold mt-0.5">{result.metrics.silhouette.toFixed(3)}</p></div>
                    <div className="p-3 bg-[#F6F5F1] border border-[#E2E0D8] rounded-sm"><p className="text-[10px] text-[#52525B]">Inertia</p><p className="text-base font-semibold mt-0.5">{result.metrics.inertia.toFixed(2)}</p></div>
                  </div>
                  <div className="flex flex-wrap gap-2 font-mono text-xs">
                    {result.clusterCounts.map((cnt, idx) => (
                      <span key={idx} className="px-2.5 py-1 border border-[#E2E0D8] bg-[#F6F5F1] rounded-sm">Cluster {idx}: {cnt} rows</span>
                    ))}
                  </div>
                </>
              )}

              <p className="text-[10px] text-[#64748B] border-t border-[#E2E0D8] pt-3">
                Disclosure: Evaluation scores reflect held-out split performance on this dataset and do not guarantee future performance.
              </p>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function ActualPredictedSvg({ data }) {
  if (!data?.length) return null;
  const all = data.flatMap((d) => [d.actual, d.predicted]);
  const min = Math.min(...all);
  const max = Math.max(...all) || min + 1;
  return (
    <svg viewBox="0 0 360 150" className="w-full h-36 border border-[#F6F5F1] bg-[#FAFAFA]">
      <line x1="20" y1="130" x2="340" y2="15" stroke="#CBD5E1" strokeDasharray="3 3" />
      {data.map((d, i) => {
        const cx = 20 + ((d.actual - min) / (max - min)) * 320;
        const cy = 130 - ((d.predicted - min) / (max - min)) * 115;
        return <circle key={i} cx={cx} cy={cy} r="3" fill="#0F766E" fillOpacity="0.7" />;
      })}
    </svg>
  );
}

// ============================================================================
// 6. PREDICTIONS WORKSPACE
// ============================================================================
function PredictionsPage({ ws, setWs, logActivity, notify, setNav }) {
  const [selectedId, setSelectedId] = useState(ws.models[0]?.id || '');
  const [inputs, setInputs] = useState({});
  const [latest, setLatest] = useState(null);

  const model = ws.models.find((m) => m.id === selectedId) || ws.models[0];

  useEffect(() => {
    if (model) {
      const defaults = {};
      model.featureCols.forEach((c) => { defaults[c] = String(Number(model.scaler.means[c].toFixed(2))); });
      setInputs(defaults);
    }
  }, [model?.id]);

  if (ws.models.length === 0) {
    return <EmptyState title="No trained models yet" desc="Train a model in the ML Laboratory to generate live predictions." cta="Open ML Laboratory" onAction={() => setNav('ml')} />;
  }

  const runPred = (e) => {
    e.preventDefault();
    const out = predictWithModel(model, inputs);
    const rec = {
      id: `prd-${Date.now()}`,
      time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      modelName: model.name,
      targetCol: model.targetCol,
      output: out.label,
      inputs: { ...inputs },
    };
    setLatest(rec);
    setWs((p) => ({ ...p, predictions: [rec, ...p.predictions] }));
    logActivity(`Prediction executed via ${model.algorithm}: ${out.label}`);
    notify(`Prediction: ${out.label}`);
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-[#E2E0D8] pb-5 flex justify-between items-end">
        <div>
          <h1 className="text-xl font-semibold">Predictions Workspace</h1>
          <p className="text-xs text-[#52525B] mt-0.5">Generate live predictions strictly from your saved in-browser models.</p>
        </div>
        {ws.predictions.length > 0 && (
          <button
            onClick={() => downloadTextFile('insight_ai_predictions.csv', rowsToCsv(['time', 'modelName', 'targetCol', 'output'], ws.predictions))}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 border border-[#E2E0D8] bg-white text-xs rounded-sm hover:border-[#0F766E]"
          >
            <Download size={13} /> Export Log CSV
          </button>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <form onSubmit={runPred} className="lg:col-span-5 bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-4">
          <div>
            <label className="block text-[11px] font-medium text-[#52525B] mb-1">Select Trained Model</label>
            <select value={model.id} onChange={(e) => setSelectedId(e.target.value)} className="w-full px-3 py-2 text-xs border border-[#E2E0D8] rounded-sm">
              {ws.models.map((m) => <option key={m.id} value={m.id}>{m.name} ({m.datasetName})</option>)}
            </select>
          </div>
          <div className="space-y-3">
            {model.featureCols.map((col) => (
              <div key={col}>
                <label className="block font-mono text-[10px] text-[#52525B] mb-1">{col}</label>
                <input
                  type="number"
                  step="any"
                  value={inputs[col] ?? ''}
                  onChange={(e) => setInputs({ ...inputs, [col]: e.target.value })}
                  className="w-full px-3 py-1.5 font-mono text-xs border border-[#E2E0D8] rounded-sm"
                />
              </div>
            ))}
          </div>
          <button type="submit" className="w-full py-2.5 bg-[#0F766E] hover:bg-[#115E59] text-white text-xs font-medium rounded-sm">Run Prediction</button>
        </form>

        <div className="lg:col-span-7 space-y-5">
          {latest && (
            <div className="bg-[#F0FDFA] border border-[#CCFBF1] rounded-sm p-5">
              <p className="font-mono text-[10px] uppercase text-[#0F766E]">Latest Output ({latest.targetCol})</p>
              <p className="font-mono text-3xl font-semibold text-[#18181B] mt-1">{latest.output}</p>
            </div>
          )}

          <div className="bg-white border border-[#E2E0D8] rounded-sm overflow-x-auto">
            <div className="px-4 py-3 border-b border-[#E2E0D8] text-xs font-semibold">Prediction History</div>
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-[#F6F5F1] border-b border-[#E2E0D8] text-[10px] text-[#52525B]">
                <tr><th className="py-2 px-3">Time</th><th className="px-3">Model</th><th className="px-3 text-right">Output</th></tr>
              </thead>
              <tbody className="divide-y divide-[#E2E0D8]">
                {ws.predictions.map((p) => (
                  <tr key={p.id}>
                    <td className="py-2 px-3 text-[#64748B]">{p.time}</td>
                    <td className="px-3 font-sans">{p.modelName}</td>
                    <td className="px-3 text-right font-semibold text-[#0F766E]">{p.output}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}

// ============================================================================
// 7. REPORTS PAGE (PRINT / SAVE AS PDF & FORMULA-SAFE CSV)
// ============================================================================
function ReportsPage({ dataset, summary, ws, notify, setNav }) {
  if (!dataset || !summary) {
    return <EmptyState title="No active dataset" desc="Load a dataset to generate real analytical reports." cta="Go to Datasets" onAction={() => setNav('datasets')} />;
  }

  const exportSummaryCsv = () => {
    const cols = ['column', 'count', 'missing', 'mean', 'median', 'std', 'min', 'max', 'outliers'];
    const rows = summary.numericCols.map((c) => {
      const s = summary.numericStats[c];
      return { column: c, count: s.count, missing: s.missing, mean: s.mean.toFixed(3), median: s.median.toFixed(3), std: s.std.toFixed(3), min: s.min.toFixed(3), max: s.max.toFixed(3), outliers: s.outliers };
    });
    downloadTextFile(`${dataset.name}_eda_summary.csv`, rowsToCsv(cols, rows));
    notify('Summary CSV downloaded');
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-[#E2E0D8] pb-5 flex flex-wrap justify-between gap-4 no-print">
        <div>
          <h1 className="text-xl font-semibold">Analytical Reports</h1>
          <p className="text-xs text-[#52525B] mt-0.5">Live summary generated strictly from real computed workspace results.</p>
        </div>
        <div className="flex gap-2">
          <button onClick={exportSummaryCsv} className="inline-flex items-center gap-1.5 px-3 py-1.5 border border-[#E2E0D8] bg-white text-xs rounded-sm hover:border-[#0F766E]"><Download size={13} /> Download Summary CSV</button>
          <button onClick={() => window.print()} className="inline-flex items-center gap-1.5 px-3.5 py-1.5 bg-[#0F172A] text-white text-xs rounded-sm"><Printer size={13} /> Print / Save as PDF</button>
        </div>
      </div>

      <div className="bg-white border border-[#E2E0D8] rounded-sm p-6 sm:p-8 space-y-6">
        <div className="border-b border-[#E2E0D8] pb-4 flex justify-between">
          <div>
            <h2 className="text-lg font-semibold">INSIGHT AI — Analytical Report</h2>
            <p className="text-xs text-[#52525B] font-mono mt-1">Dataset: {dataset.name} · {dataset.rows.length} rows · {dataset.columns.length} columns</p>
          </div>
          <span className="font-mono text-xs text-[#64748B]">{new Date().toISOString().slice(0, 10)}</span>
        </div>

        <div className="space-y-2">
          <h3 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#52525B]">Data Quality Summary</h3>
          <p className="text-xs font-mono text-[#18181B]">
            Missing Cells: {summary.missingTotal} · Duplicate Rows: {summary.duplicates} · Numeric Features: {summary.numericCols.length} · Categorical Features: {summary.categoricalCols.length}
          </p>
        </div>

        <div className="space-y-2">
          <h3 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#52525B]">Saved Model Evaluations ({ws.models.length})</h3>
          {ws.models.length === 0 ? (
            <p className="text-xs text-[#64748B]">No models trained in this workspace yet.</p>
          ) : (
            <div className="divide-y divide-[#E2E0D8] border border-[#E2E0D8]">
              {ws.models.map((m) => (
                <div key={m.id} className="p-3 flex justify-between text-xs font-mono">
                  <span>{m.name}</span>
                  <span>
                    {m.problemType === 'regression' && `R²=${m.metrics.r2.toFixed(3)} · RMSE=${m.metrics.rmse.toFixed(2)}`}
                    {m.problemType === 'classification' && `Acc=${(m.metrics.accuracy * 100).toFixed(1)}% · F1=${m.metrics.f1.toFixed(3)}`}
                    {m.problemType === 'clustering' && `Silhouette=${m.metrics.silhouette.toFixed(3)}`}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// ============================================================================
// 8. SETTINGS & SECURITY ARCHITECTURE
// ============================================================================
function SettingsPage({ storageKb, onReset, onClearAll }) {
  return (
    <div className="space-y-6 max-w-3xl">
      <div className="border-b border-[#E2E0D8] pb-5">
        <h1 className="text-xl font-semibold">Settings & Security Architecture</h1>
        <p className="text-xs text-[#52525B] mt-0.5">Implemented client-side safeguards and reference backend security specification.</p>
      </div>

      <div className="bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-3 text-xs">
        <h2 className="font-semibold text-[#18181B] flex items-center gap-2"><ShieldCheck size={15} className="text-[#0F766E]" /> Active Safeguards</h2>
        <ul className="space-y-2 text-[#52525B]">
          <li>• <span className="text-[#18181B] font-medium">Upload Validation:</span> Restricts files to <span className="font-mono">.csv</span>, enforces 5 MB limit, sanitizes filenames, and rejects malformed payloads.</li>
          <li>• <span className="text-[#18181B] font-medium">Formula Injection Guard:</span> All exported CSV cells starting with <span className="font-mono">= + - @</span> are neutralized with a leading single quote.</li>
          <li>• <span className="text-[#18181B] font-medium">Leakage Prevention:</span> Imputation and standardization parameters are fit exclusively on the training split.</li>
          <li>• <span className="text-[#18181B] font-medium">Reference Backend Spec:</span> Designed for FastAPI, PostgreSQL, SQLAlchemy, Argon2id password hashing, and HttpOnly refresh sessions.</li>
        </ul>
      </div>

      <div className="bg-white border border-[#E2E0D8] rounded-sm p-5 space-y-4">
        <div className="flex justify-between items-center text-xs">
          <span className="font-medium">Local Workspace Storage</span>
          <span className="font-mono text-[#52525B]">{storageKb} KB</span>
        </div>
        <div className="flex flex-wrap gap-3">
          <button onClick={onReset} className="px-4 py-2 border border-[#E2E0D8] text-xs font-medium rounded-sm hover:border-[#0F766E]">Reset to Demo Datasets</button>
          <button onClick={onClearAll} className="px-4 py-2 border border-[#BE123C]/40 text-[#BE123C] text-xs font-medium rounded-sm hover:bg-[#FEF2F2]">Clear All Local Data</button>
        </div>
      </div>
    </div>
  );
}

function EmptyState({ title, desc, cta, onAction }) {
  return (
    <div className="bg-white border border-[#E2E0D8] rounded-sm p-12 text-center space-y-3">
      <Database size={26} className="mx-auto text-[#64748B]" />
      <h2 className="text-sm font-semibold">{title}</h2>
      <p className="text-xs text-[#52525B] max-w-sm mx-auto">{desc}</p>
      <button onClick={onAction} className="mt-2 px-4 py-2 bg-[#0F766E] text-white text-xs font-medium rounded-sm">{cta}</button>
    </div>
  );
}