# Web dashboard

React + TanStack Start dashboard for the Industrial Predictive Maintenance project.

**What it does:** shows machine health, anomalies, a maintenance queue, explainability panels and
prediction history for a *synthetic* fleet. A built-in simulator generates readings and records are stored in
a Supabase (Postgres) database.

**Where the scores come from**
* With `PM_API_URL` set, every reading is sent to the Python FastAPI service (`POST /predict`), so the
  failure probability, anomaly score, SHAP values and recommendation come from the **trained Random
  Forest / Isolation Forest**. The sidebar shows "Trained models".
* Without it, the app uses a transparent rule-based screening (`src/lib/maintenance-logic.ts`) and the
  sidebar shows "Rule-based only". Those "drivers" are screening weights, not SHAP values.

**RUL page:** reads the saved LSTM outputs from `public/data/rul_trajectories.csv`. After running
`python -m src.models.train_rul`, copy `artifacts/rul_trajectories.csv` to `web/public/data/`. The page
shows saved predictions (not live inference) for the 100 NASA C-MAPSS FD001 test engines.
No real equipment is connected.

## Setup

Requirements: Node.js 20+ and a free [Supabase](https://supabase.com) project.

1. In Supabase, open **SQL Editor** and run [`db/schema.sql`](db/schema.sql).
2. Copy `.env.example` to `.env` and fill in `SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY`
   (Project Settings > API). Never commit `.env`.
3. (Optional, for trained-model scoring) start the Python API from the repository root in a separate
   terminal, then add `PM_API_URL=http://127.0.0.1:8000` to `.env`:
   `python -m uvicorn api.main:create_app --factory`
4. Install and run:

```bash
npm install
npm run dev        # development server
npm test           # unit tests (scoring logic, routing)
npm run build      # production build
```

Click **Generate 12 cycles** in the dashboard to generate synthetic readings.

## Security note
The schema allows anonymous reads **and inserts** (bounded by CHECK constraints) so the demo needs no
login. Use a throwaway Supabase project, keep your keys private, and tighten the row-level-security
policies before using anything beyond synthetic data.

## HTTP routes
The app also exposes JSON routes that mirror the Python API paths: `GET /health`, `/machines`,
`/machines/{machine_id}`, `/anomalies`, `/maintenance`, `/predictions` and `POST /predict`.
They are served from the same screening logic and database.
