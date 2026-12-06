import fs from 'fs';
import os from 'os';
import path from 'path';
import type { TrainConfig } from '../types/ml.ts';

let resolvedStateDir: string | null = null;

export function getStateDir(): string {
  if (resolvedStateDir) return resolvedStateDir;
  const preferred = path.resolve(process.cwd(), process.env.STATE_DIR || 'local_state');
  try {
    if (!fs.existsSync(preferred)) {
      fs.mkdirSync(preferred, { recursive: true });
    }
    fs.accessSync(preferred, fs.constants.W_OK);
    resolvedStateDir = preferred;
    return resolvedStateDir;
  } catch {
    const fallback = path.join(os.tmpdir(), 'climasens_state');
    if (!fs.existsSync(fallback)) {
      fs.mkdirSync(fallback, { recursive: true });
    }
    resolvedStateDir = fallback;
    return resolvedStateDir;
  }
}

export function saveModelConfig(config: TrainConfig): void {
  try {
    const dir = getStateDir();
    fs.writeFileSync(path.join(dir, 'model-config.json'), JSON.stringify(config, null, 2), 'utf8');
  } catch (err) {
    console.warn('Could not persist model-config.json:', err);
  }
}

export function loadSavedModelConfig(): Partial<TrainConfig> | null {
  try {
    const cfgPath = path.join(getStateDir(), 'model-config.json');
    if (!fs.existsSync(cfgPath)) return null;
    const raw = fs.readFileSync(cfgPath, 'utf8');
    return JSON.parse(raw) as Partial<TrainConfig>;
  } catch {
    return null;
  }
}

export function saveSupplementalCsv(csvText: string): void {
  try {
    const dir = getStateDir();
    fs.writeFileSync(path.join(dir, 'supplemental-climate.csv'), csvText, 'utf8');
  } catch (err) {
    console.warn('Could not persist supplemental-climate.csv:', err);
  }
}

export function loadSavedSupplementalCsv(): string | null {
  try {
    const csvPath = path.join(getStateDir(), 'supplemental-climate.csv');
    if (!fs.existsSync(csvPath)) return null;
    return fs.readFileSync(csvPath, 'utf8');
  } catch {
    return null;
  }
}

export function clearSavedSupplementalCsv(): void {
  try {
    const csvPath = path.join(getStateDir(), 'supplemental-climate.csv');
    if (fs.existsSync(csvPath)) {
      fs.unlinkSync(csvPath);
    }
  } catch (err) {
    console.warn('Could not clear supplemental-climate.csv:', err);
  }
}
