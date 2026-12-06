#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

NODE_MAJOR="$(node -v | sed -E 's/^v([0-9]+).*/\1/')"
if [ "${NODE_MAJOR:-0}" -lt 22 ]; then
  echo "Error: Node.js v22+ is required (found $(node -v))."
  exit 1
fi

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "Created .env from .env.example (edit GEMINI_API_KEY if you want AI Synthesis enabled)."
fi

if [ ! -d "node_modules" ]; then
  echo "Installing dependencies..."
  npm install
fi

if [ ! -d "dist" ] || [ "${1:-}" = "--rebuild" ]; then
  echo "Building frontend bundle..."
  npm run build
fi

export NODE_ENV="${NODE_ENV:-production}"
export PORT="${PORT:-3000}"
export HOST="${HOST:-0.0.0.0}"

echo "Starting ClimaSens ML local deployment service on http://${HOST}:${PORT}..."
exec node server.ts
