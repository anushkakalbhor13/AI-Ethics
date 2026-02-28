# Deploy Loan Eligibility App

This app can be deployed to **Render** (recommended) or **Vercel**.

---

## Deploy to Render (recommended)

Render is better suited for this app because of ML dependencies (scikit-learn, SHAP, LIME) and the 250MB limit on Vercel.

### Option A: From GitHub

1. Push this project to a GitHub repo (use the **inner `ai1` folder** as the repo root so `app.py`, `requirements.txt`, `models/`, `templates/` are at root).
2. Go to [dashboard.render.com](https://dashboard.render.com) → **New** → **Web Service**.
3. Connect your GitHub repo and select the repository.
4. Set:
   - **Root Directory:** leave empty if the repo root is the app folder; otherwise set to the folder that contains `app.py`.
   - **Runtime:** Python 3.
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT`
5. Click **Create Web Service**. Render will build and deploy. Your app URL will be like `https://your-service.onrender.com`.

### Option B: Using Blueprint (render.yaml)

1. Push the project to GitHub (repo root = folder with `app.py`, `render.yaml`, `requirements.txt`).
2. In Render dashboard → **New** → **Blueprint**.
3. Connect the repo; Render will read `render.yaml` and create the Web Service.
4. Deploy and use the generated URL.

---

## Deploy to Vercel

**Note:** The app bundle (Flask + scikit-learn + SHAP + LIME + pandas, etc.) can be large. Vercel Functions have a 250MB limit; if the build exceeds it, use Render instead.

### From GitHub

1. Push the project to GitHub (repo root = folder with `app.py`, `vercel.json`, `requirements.txt`, `templates/`, `models/`).
2. Go to [vercel.com/new](https://vercel.com/new) and import the repo.
3. Leave **Root Directory** empty (or set it to the folder that contains `app.py`).
4. Deploy. Vercel will detect the Flask app in `app.py` and deploy it. Your app URL will be like `https://your-project.vercel.app`.

### From Vercel CLI

```bash
cd ai1   # folder containing app.py, vercel.json
npm i -g vercel
vercel
```

Follow the prompts and deploy.

---

## Environment

- **Render:** Uses `PORT` automatically. No extra env vars needed for basic run.
- **Vercel:** No `PORT` or host binding; the runtime handles it.

## After deployment

- **Render:** First request after idle can be slow (cold start). Paid plans reduce this.
- **Vercel:** Same for serverless; first request may be slower.

If the frontend calls `/predict` or `/explain/*`, ensure the deployed URL is used (e.g. set a base URL in the frontend if you use absolute paths).
