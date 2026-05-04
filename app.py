from flask import Flask, request, jsonify, render_template, send_file, redirect, url_for, session, flash
import pickle
import numpy as np
import pandas as pd
import shap
import lime
import lime.lime_tabular
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from sklearn.neighbors import NearestNeighbors
import traceback
import os
import sqlite3
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
import json as _json

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

import assistant_helper
AnchorTabular = None

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-me")

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(APP_ROOT, "Dataset")
MODELS_DIR = os.path.join(APP_ROOT, "models")
DB_PATH = os.path.join(APP_ROOT, "instance", "ai_ethics_lab.db")

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

def _db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def _init_db():
    conn = _db()
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              username TEXT UNIQUE NOT NULL,
              password_hash TEXT NOT NULL,
              created_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              user_id INTEGER,
              model_key TEXT NOT NULL,
              input_json TEXT NOT NULL,
              prediction_text TEXT NOT NULL,
              score REAL,
              created_at TEXT NOT NULL,
              FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)

        conn.commit()
    finally:
        conn.close()
_init_db()
@app.route('/assistant/respond', methods=['POST'])
def assistant_respond():
    payload = request.get_json(silent=True) or {}

    query = payload.get('query') if 'query' in payload else payload.get('user_action')
    page_name = payload.get('page_name') or payload.get('page') or request.path
    simulation_data = payload.get('simulation_data') if 'simulation_data' in payload else payload.get('simulation')
    prediction_output = payload.get('prediction_output') if 'prediction_output' in payload else payload.get('prediction')
    dataset_info = payload.get('dataset_info') if 'dataset_info' in payload else payload.get('dataset') if 'dataset' in payload else None
    history = payload.get('history') if 'history' in payload else payload.get('chatHistory') if 'chatHistory' in payload else payload.get('messages') if 'messages' in payload else []
    # Normalize empty values to None for downstream helper
    if simulation_data in ("", {}, []):
        simulation_data = None
    if prediction_output in ("", {}, []):
        prediction_output = None
    level = (payload.get('level') or 'beginner')

    try:
        result = assistant_helper.generate_assistant_response(
            page=page_name,
            user_action=query,
            dataset_info=dataset_info,
            simulation_data=simulation_data,
            prediction_output=prediction_output,
            level=level,
            history=history,
        )
        return jsonify(result)

    except Exception as e:
        print("Assistant handler error:", str(e))
        traceback.print_exc()
        return jsonify({"error": "assistant_error", "detail": str(e)}), 500
    
    
def current_user():
    uid = session.get("user_id")
    if not uid:
        return None
    conn = _db()
    try:
        row = conn.execute("SELECT id, username, created_at FROM users WHERE id = ?", (uid,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()

def login_required(fn):
    def wrapper(*args, **kwargs):
        if not current_user():
            return redirect(url_for("login", next=request.path))
        return fn(*args, **kwargs)
    wrapper.__name__ = fn.__name__
    return wrapper

# ---------------- Interactive learning platform (JSON-driven) ----------------

MODULES = [
    {
        "id": "ethical_ai_basics",
        "title": "Ethical AI Basics",
        "description": "Learn fairness, bias, and responsibility in AI (with stories + mini challenges).",
        "emoji": "📚",
        "video_id": "0PZB6VvPzfY",
        "learn_api": "/learn/ethics",
        "difficulty": "starter",
        "estimated_minutes": 6,
    },
    {
        "id": "lime_explained",
        "title": "LIME Explained",
        "description": "Understand model explanations by “zooming in” on one prediction (like checking one student’s paper).",
        "emoji": "🔍",
        "video_id": "7E8Cwqk9gkI",
        "learn_api": "/learn/lime",
        "difficulty": "starter",
        "estimated_minutes": 7,
    },
    {
        "id": "shap_explained",
        "title": "SHAP Explained",
        "description": "Game-like breakdown of who contributed how much (like group project contributions).",
        "emoji": "🧠",
        "video_id": "ttj2k4tY4mU",
        "learn_api": "/learn/shap",
        "difficulty": "starter",
        "estimated_minutes": 8,
    },
]

SCENARIOS = {
    "bias_hiring": {
        "id": "bias_hiring",
        "title": "AI Hiring: The “shortcut” problem",
        "emoji": "🎭",
        "video_id": "0PZB6VvPzfY",
        "story": (
            "You’re building a hiring AI that shortlists candidates. It learns from old data.\n\n"
            "But the old data has a hidden problem: in the past, the company mostly hired people "
            "from one background. The AI copies that pattern like a student copying last year’s answer key."
        ),
        "question": "The AI rejects many strong candidates from a new group. What do you do first?",
        "choices": [
            {"id": "A", "text": "Ship it anyway. The model accuracy is high, so it must be correct."},
            {"id": "B", "text": "Check performance + error rates by group, then inspect features for proxy shortcuts."},
            {"id": "C", "text": "Hide the model details so nobody questions the decision."},
        ],
        "correct_choice": "B",
        "feedback": {
            "A": "Try again! Accuracy can hide unfairness. If one group is treated worse, it’s a problem—even if overall accuracy looks good.",
            "B": "Correct! 🎯 First check group metrics and proxy features. Ethical AI = measure, explain, and fix the root cause (data + features + process).",
            "C": "Try again! Hiding details makes it worse. People deserve an explanation and a way to appeal decisions.",
        },
        "explain_like_im_five": (
            "Imagine the AI is a kid who learned ‘who is good’ from old school records that were unfair. "
            "Before trusting the kid, you check if it’s being unfair to some classmates."
        ),
    },
    "bias_loan": {
        "id": "bias_loan",
        "title": "Loan Approval: Fairness vs risk",
        "emoji": "🏦",
        "video_id": "7E8Cwqk9gkI",
        "story": (
            "A loan AI predicts Approved/Rejected. You notice it uses Gender and Married.\n\n"
            "It’s like letting someone’s ‘uniform color’ affect their exam marks. Even if it helps prediction, it can be unfair."
        ),
        "question": "What is the most ethical next step for this project?",
        "choices": [
            {"id": "A", "text": "Remove sensitive features, retrain, and compare fairness + accuracy before deployment."},
            {"id": "B", "text": "Keep sensitive features because it makes predictions easier."},
            {"id": "C", "text": "Only show the final decision, never the reasons."},
        ],
        "correct_choice": "A",
        "feedback": {
            "A": "Correct! 🎯 Removing sensitive inputs (and checking proxies) is a strong first step—then verify fairness metrics and performance.",
            "B": "Try again! Convenience isn’t a justification. In real life, this can create discrimination.",
            "C": "Try again! Explanations + appeals matter in high‑impact decisions like loans.",
        },
        "explain_like_im_five": (
            "If a teacher gives marks based on your name instead of your answers, that’s unfair. "
            "In loans, sensitive traits shouldn’t decide your future."
        ),
    },
    "facial_misuse": {
        "id": "facial_misuse",
        "title": "Facial Recognition: Misuse risk",
        "emoji": "📷",
        "video_id": "0PZB6VvPzfY",
        "story": (
            "A facial recognition system is used for ‘security’. A client asks to use it to track people in public.\n\n"
            "Even if the tech works, it can be used like a super-powered CCTV with no consent."
        ),
        "question": "What’s the best ethical response?",
        "choices": [
            {"id": "A", "text": "Add safeguards: consent requirements, strict access, and refuse harmful use cases."},
            {"id": "B", "text": "Sell it to everyone. If it’s legal somewhere, it’s fine everywhere."},
            {"id": "C", "text": "Ignore privacy. People shouldn’t care if they did nothing wrong."},
        ],
        "correct_choice": "A",
        "feedback": {
            "A": "Correct! 🎯 Responsible AI includes misuse prevention—rules, access control, and refusing high‑harm deployments.",
            "B": "Try again! ‘Legal’ doesn’t always mean ethical. Harm can still happen.",
            "C": "Try again! Privacy is about dignity and safety, not hiding wrongdoing.",
        },
        "explain_like_im_five": (
            "Just because you *can* watch everyone doesn’t mean you should. "
            "It’s like reading everyone’s diary to ‘stay safe’—not okay."
        ),
    },
    "reco_bias": {
        "id": "reco_bias",
        "title": "Recommendations: The echo chamber",
        "emoji": "📺",
        "video_id": "ttj2k4tY4mU",
        "story": (
            "A video app recommends content to maximize watch time.\n\n"
            "It starts showing extreme content because it keeps people glued—like giving only candy because kids keep eating it."
        ),
        "question": "What’s the most responsible improvement?",
        "choices": [
            {"id": "A", "text": "Optimize only for watch time. That’s the business goal."},
            {"id": "B", "text": "Add safety metrics + diversity constraints, and let users control recommendations."},
            {"id": "C", "text": "Hide the recommendation logic so no one complains."},
        ],
        "correct_choice": "B",
        "feedback": {
            "A": "Try again! A single metric can cause harm. Responsible AI balances multiple goals (safety, wellbeing, fairness).",
            "B": "Correct! 🎯 Add guardrails: safety checks, diversity, transparency, and user controls.",
            "C": "Try again! Transparency helps trust and debugging; hiding doesn’t solve harm.",
        },
        "explain_like_im_five": (
            "If the app only feeds you candy videos, your brain gets stuck in sugar mode. "
            "Good recommendations should be balanced and safe."
        ),
    },
}

pipeline = None
raw_feature_names = None
processed_feature_names = None
X_train_raw_df = None
X_train_processed = None
X_test_raw_df = None
y_test = None
shap_explainer = None
lime_explainer = None
fairness_report = None

house_pipeline = None
house_raw_feature_names = None
house_processed_feature_names = None
house_X_train_raw_df = None
house_X_train_processed = None
house_X_test_raw_df = None
house_y_test = None
house_shap_explainer = None
house_lime_explainer = None
house_anchor_explainer = None
house_anchor_price_threshold = None
house_fairness_report = None

HOUSE_FEATURE_METADATA = {
    "Area": {
        "name": "Area (sq ft)",
        "desc": "Total living area. Bigger homes usually cost more.",
        "positive": "More area generally increases price (more usable space).",
        "negative": "Less area generally decreases price (less usable space)."
    },
    "Bedrooms": {
        "name": "Bedrooms",
        "desc": "Number of bedrooms.",
        "positive": "More bedrooms can increase price (fits larger families).",
        "negative": "Fewer bedrooms can decrease price (less capacity)."
    },
    "Bathrooms": {
        "name": "Bathrooms",
        "desc": "Number of bathrooms.",
        "positive": "More bathrooms often increases price (comfort and convenience).",
        "negative": "Fewer bathrooms often decreases price (less convenience)."
    },
    "Floors": {
        "name": "Floors",
        "desc": "Number of floors in the house.",
        "positive": "More floors can increase price (more layout options / space).",
        "negative": "Fewer floors can decrease price (less space/layout flexibility)."
    },
    "YearBuilt": {
        "name": "Year built",
        "desc": "The year the house was built (newer often means modern standards).",
        "positive": "Newer builds can increase price (modern design, fewer repairs).",
        "negative": "Older builds can decrease price (repairs/maintenance risk)."
    },
    "Location": {
        "name": "Location",
        "desc": "General area category of the property.",
        "positive": "Some locations tend to raise price due to demand and amenities.",
        "negative": "Some locations tend to lower price due to lower demand or fewer amenities."
    },
    "Condition": {
        "name": "Condition",
        "desc": "Overall condition/quality of the house.",
        "positive": "Better condition usually increases price (less renovation needed).",
        "negative": "Poorer condition usually decreases price (more renovation needed)."
    },
    "Garage": {
        "name": "Garage",
        "desc": "Whether the property has a garage.",
        "positive": "Having a garage can increase price (parking/storage value).",
        "negative": "No garage can decrease price (less convenience/storage)."
    },
}

# Load model and artifacts
try:
    with open(os.path.join(MODELS_DIR, 'loan_model.pkl'), 'rb') as f:
        artifacts = pickle.load(f)
    
    pipeline = artifacts['pipeline']
    raw_feature_names = artifacts.get('raw_feature_names')
    processed_feature_names = artifacts.get('processed_feature_names')
    X_train_raw = np.asarray(artifacts.get('X_train_raw'))
    X_test_raw = artifacts.get('X_test_raw')
    y_test = artifacts.get('y_test')
    if raw_feature_names is None:
        raise ValueError("Missing raw_feature_names in model artifacts. Re-run train_model.py")
    if X_train_raw is None or len(X_train_raw) == 0:
        raise ValueError("Missing X_train_raw in model artifacts. Re-run train_model.py")
    X_train_raw_df = pd.DataFrame(X_train_raw, columns=raw_feature_names)
    if X_test_raw is not None and y_test is not None:
        X_test_raw_df = pd.DataFrame(np.asarray(X_test_raw), columns=raw_feature_names)
        y_test = np.asarray(y_test).astype(int)

    X_train_processed = pipeline.named_steps['preprocess'].transform(X_train_raw_df)
    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()
    X_train_processed = np.asarray(X_train_processed)
    if processed_feature_names is None:
        # Fallback
        processed_feature_names = [f"f{i}" for i in range(X_train_processed.shape[1])]


    # SHAP 
    shap_explainer = shap.LinearExplainer(pipeline.named_steps['model'], X_train_processed)

    # LIME 
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train_processed),
        feature_names=processed_feature_names,
        class_names=['Rejected', 'Approved'],
        mode='classification'
    )

    def _safe_div(a, b):
        return float(a) / float(b) if b else None

    def _binary_metrics(y_true, y_pred, y_score):
        y_true = np.asarray(y_true).astype(int)
        y_pred = np.asarray(y_pred).astype(int)
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        tpr = _safe_div(tp, tp + fn)
        fpr = _safe_div(fp, fp + tn)
        positive_rate = _safe_div(int((y_pred == 1).sum()), len(y_pred))
        return {
            "n": int(len(y_true)),
            "positive_rate": positive_rate,
            "tpr": tpr,
            "fpr": fpr,
        }

    def _fairness_by_group(df_raw, y_true, sensitive_col, threshold=0.5):
        if df_raw is None or y_true is None:
            return None
        if sensitive_col not in df_raw.columns:
            return None
        y_score = pipeline.predict_proba(df_raw)[:, 1]
        y_pred = (y_score >= threshold).astype(int)

        out = {"sensitive_feature": sensitive_col, "threshold": float(threshold), "groups": {}}
        for g in sorted(df_raw[sensitive_col].dropna().unique().tolist()):
            mask = (df_raw[sensitive_col] == g).to_numpy()
            if mask.sum() == 0:
                continue
            out["groups"][str(g)] = _binary_metrics(y_true[mask], y_pred[mask], y_score[mask])

        # Pairwise diffs (max - min) for quick audit
        def _range(key):
            vals = [v.get(key) for v in out["groups"].values() if v.get(key) is not None]
            return (max(vals) - min(vals)) if len(vals) >= 2 else None

        out["summary"] = {
            "demographic_parity_diff": _range("positive_rate"),
            "equal_opportunity_diff": _range("tpr"),
            "fpr_diff": _range("fpr"),
        }
        return out

    if X_test_raw_df is not None and y_test is not None:
        fairness_report = {
            "note": "Fairness metrics computed on the held-out test split from training. Interpret as diagnostic only.",
            "by_gender": _fairness_by_group(X_test_raw_df, y_test, "Gender", threshold=0.5),
            "by_married": _fairness_by_group(X_test_raw_df, y_test, "Married", threshold=0.5),
            "by_education": _fairness_by_group(X_test_raw_df, y_test, "Education", threshold=0.5),
            "by_property_area": _fairness_by_group(X_test_raw_df, y_test, "Property_Area", threshold=0.5),
        }

    EXPLANATIONS = {
        'shap': {
            'title': 'SHAP (SHapley Additive exPlanations)',
            'description': 'SHAP answers: "How much did each factor contribute?"',
            'details': 'It assigns a "contribution value" to each feature. For example, if the baseline approval probability is 50%, a high income might add +20% (pushing it to 70%), while a bad credit history might subtract -40% (dropping it to 30%).',
            'interpretation': 'GREEN bars = Positive impact (Helps Approval). RED bars = Negative impact (Hurts Approval). The longer the bar, the stronger the effect.'
        },
        'lime': {
            'title': 'LIME (Local Interpretable Model-agnostic Explanations)',
            'description': 'LIME answers: "Why was THIS specific application accepted/rejected?"',
            'details': 'It zooms in on this specific applicant and ignores the rest of the dataset. It creates a simple "local" rule just for this case.',
            'interpretation': 'It shows the top 5 features that most influenced THIS decision. Useful for understanding unique cases that might not follow the global trend.'
        },
        'pdp': {
            'title': 'PDP (Partial Dependence Plot)',
            'description': 'PDP answers: "How does the likelihood change as a feature changes?"',
            'details': 'It shows the "Global Trend". It keeps all other features constant and varies just one feature (like Income) to see how the average predicted probability changes.',
            'interpretation': 'An upward line means higher values increase approval chances. A flat line means the feature doesn\'t matter much.'
        },
        'counterfactual': {
            'title': 'Counterfactual Analysis (What-If)',
            'description': 'Counterfactuals answer: "What changes would flip the decision?"',
            'details': 'It finds the minimal changes required to change the outcome from Rejected to Approved (or vice versa).',
            'interpretation': 'These are actionable goals. E.g., "Increase income by $500" is a clear step for the user.'
        },
        'anchor': {
            'title': 'Anchors (Rule-Based)',
            'description': 'Anchors answer: "What are the sufficient conditions?"',
            'details': 'It provides a "Safety Rule". If these specific conditions are met, the prediction is "Anchored" and will not change regardless of other feature values.',
            'interpretation': 'A simple IF-THEN rule. E.g., "IF Credit History is Good AND Income > 5000 THEN Approved".'
        }
    }

    FEATURE_METADATA = {
        'Credit_History': {
            'name': 'Credit History',
            'desc': 'Your track record of repaying past debts.',
            'positive': 'A good history (1.0) is the strongest indicator of trust.',
            'negative': 'A bad history (0.0) is a major red flag for banks.'
        },
        'ApplicantIncome': {
            'name': 'Applicant Income',
            'desc': 'Your monthly earnings.',
            'positive': 'High income shows you have the money to pay back.',
            'negative': 'Low income might suggest difficulty in managing monthly installments.'
        },
        'CoapplicantIncome': {
            'name': 'Co-Applicant Income',
            'desc': 'Income of your spouse or co-signer.',
            'positive': 'Extra family income reduces the risk of default.',
            'negative': 'Lack of co-applicant income relies solely on your earnings.'
        },
        'LoanAmount': {
            'name': 'Loan Amount',
            'desc': 'The total money you want to borrow.',
            'positive': 'Smaller loans are easier to pay back.',
            'negative': 'Large loans are riskier for the bank.'
        },
        'Loan_Amount_Term': {
            'name': 'Loan Term',
            'desc': 'Duration of the loan in months.',
            'positive': 'Standard terms (360 months) are usually preferred.',
            'negative': 'Very short or long terms might affect interest/EMI calculations.'
        },
        'Property_Area': {
            'name': 'Property Area',
            'desc': 'Location of the property (Urban/Rural).',
            'positive': 'Semiurban/Urban areas often have higher property value.',
            'negative': 'Rural properties might be harder to sell (collateral risk).'
        },
        'Education': {
            'name': 'Education',
            'desc': 'Your highest qualification.',
            'positive': 'Graduates are statistically seen as having stable careers.',
            'negative': 'Non-graduates might be perceived as having less income stability.'
        },
        'Dependents': {
            'name': 'Dependents',
            'desc': 'Number of family members relying on you.',
            'positive': 'Fewer dependents means fewer expenses.',
            'negative': 'More dependents increases your monthly expenses.'
        },
        'Married': {
            'name': 'Marital Status',
            'desc': 'Whether you are married.',
            'positive': 'Married applicants are often viewed as more financially stable.',
            'negative': 'Unmarried applicants rely on a single income source.'
        },
        'Self_Employed': {
            'name': 'Self Employed',
            'desc': 'If you work for yourself.',
            'positive': 'Salaried jobs (No) are often seen as more stable than business (Yes).',
            'negative': 'Self-employment income can be variable/unstable.'
        },
        'Gender': {
            'name': 'Gender',
            'desc': 'Your gender.',
            'positive': 'Usually has minimal impact.',
            'negative': 'Usually has minimal impact.'
        }
    }
    
except Exception as e:

    error_msg = f"Error loading model: {e}"
    print(error_msg)
    traceback.print_exc()
    try:
        with open(os.path.join(APP_ROOT, 'model_load_error.log'), 'w', encoding='utf-8') as ef:
            ef.write(error_msg + '\\n')
            ef.write(traceback.format_exc())
    except Exception:

        pass
    pipeline = None


try:
    with open(os.path.join(MODELS_DIR, 'house_model.pkl'), 'rb') as f:
        h = pickle.load(f)

    house_pipeline = h['pipeline']
    house_raw_feature_names = h.get('raw_feature_names')
    house_processed_feature_names = h.get('processed_feature_names')
    house_X_train_raw = np.asarray(h.get('X_train_raw'))
    house_X_test_raw = h.get('X_test_raw')
    house_y_test = h.get('y_test')

    if house_raw_feature_names is None or house_X_train_raw is None or len(house_X_train_raw) == 0:
        raise ValueError("Missing house model artifacts. Re-run train_house_model.py")

    house_X_train_raw_df = pd.DataFrame(house_X_train_raw, columns=house_raw_feature_names)
    if house_X_test_raw is not None and house_y_test is not None:
        house_X_test_raw_df = pd.DataFrame(np.asarray(house_X_test_raw), columns=house_raw_feature_names)
        house_y_test = np.asarray(house_y_test).astype(float)
    
   
    if house_y_test is not None:
        house_anchor_price_threshold = float(np.median(house_y_test))

    house_X_train_processed = house_pipeline.named_steps['preprocess'].transform(house_X_train_raw_df)
    if hasattr(house_X_train_processed, "toarray"):
        house_X_train_processed = house_X_train_processed.toarray()
    house_X_train_processed = np.asarray(house_X_train_processed)
    if house_processed_feature_names is None:
        house_processed_feature_names = [f"f{i}" for i in range(house_X_train_processed.shape[1])]

    # SHAP for linear regression
    house_shap_explainer = shap.LinearExplainer(house_pipeline.named_steps['model'], house_X_train_processed)

    # LIME for regression
    house_lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(house_X_train_processed),
        feature_names=house_processed_feature_names,
        mode='regression'
    )

    # Anchors (ALiBi-style): AnchorTabular is designed for classification.
    # For the regression model, we explain whether the predicted price falls
    # in a "high price" bucket (>= median of the held-out y_test) vs "low".
    if AnchorTabular is not None and house_y_test is not None:
        try:
            house_anchor_price_threshold = float(np.median(house_y_test))

            def _house_anchor_predict_fn(X_proc: np.ndarray) -> np.ndarray:

                pred = house_pipeline.named_steps['model'].predict(X_proc)
                return (pred >= house_anchor_price_threshold).astype(int)

            house_anchor_explainer = AnchorTabular(
                predictor=_house_anchor_predict_fn,
                feature_names=house_processed_feature_names,
                seed=0
            )
            train_proc = np.asarray(house_X_train_processed, dtype=np.float32)
            # Keep startup fast: AnchorTabular can be slow on large training arrays.
            if train_proc.shape[0] > 500:
                rng = np.random.RandomState(0)
                idx = rng.choice(train_proc.shape[0], size=500, replace=False)
                train_proc = train_proc[idx]
            house_anchor_explainer.fit(train_proc)
        except Exception as e:
            # Keep the app working even if anchors fail to initialize.
            print("House AnchorTabular init failed:", str(e))
            house_anchor_explainer = None

    # Fairness-style audit for regression: MAE by group (Location, Condition, Garage)
    def _mae(a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        return float(np.mean(np.abs(a - b))) if len(a) else None

    if house_X_test_raw_df is not None and house_y_test is not None:
        preds = house_pipeline.predict(house_X_test_raw_df)
        errors = np.abs(preds - house_y_test)

        def _group_mae(col):
            if col not in house_X_test_raw_df.columns:
                return None
            out = {"feature": col, "groups": {}}
            for g in sorted(house_X_test_raw_df[col].dropna().astype(str).unique().tolist()):
                mask = (house_X_test_raw_df[col].astype(str) == str(g)).to_numpy()
                out["groups"][str(g)] = {
                    "n": int(mask.sum()),
                    "mae": _mae(house_y_test[mask], preds[mask])
                }
            vals = [v["mae"] for v in out["groups"].values() if v["mae"] is not None]
            out["summary"] = {"mae_diff": (max(vals) - min(vals)) if len(vals) >= 2 else None}
            return out

        house_fairness_report = {
            "note": "House fairness audit uses regression error (MAE) by group on the held-out test split. Lower MAE is better.",
            "simple_explanations": {
                "n": "n: number of test examples in that group.",
                "mae": "MAE: mean absolute error between predicted and true price for that group (average |prediction - truth|). Lower is better.",
                "mae_diff": "mae_diff: max–min MAE gap across groups (bigger = more disparity in error)."
            },
            "by_location": _group_mae("Location"),
            "by_condition": _group_mae("Condition"),
            "by_garage": _group_mae("Garage")
        }
except Exception as e:
    print(f"House model not loaded: {e}")
    house_pipeline = None

def _original_feature_from_processed_name(name: str) -> str:
    """
    Map a processed feature name (from ColumnTransformer.get_feature_names_out)
    back to its original raw feature column.
    Examples:
      - 'num__ApplicantIncome' -> 'ApplicantIncome'
      - 'cat__Gender_Male' -> 'Gender'
      - fallback -> original string
    """
    if not isinstance(name, str):
        return str(name)
    base = name
    if "__" in base:
        base = base.split("__", 1)[1]

    # Best-effort mapping: match longest raw feature prefix.
    if raw_feature_names:
        for raw in sorted(raw_feature_names, key=len, reverse=True):
            if base == raw or base.startswith(raw + "_"):
                return raw
    return base

def _metadata_key_from_original_feature(orig: str) -> str:
    """
    FEATURE_METADATA keys are raw column names (e.g., Property_Area).
    When orig is already a raw feature, return it; otherwise try to collapse
    derived names back to their raw parent column.
    """
    if orig in FEATURE_METADATA:
        return orig
    if raw_feature_names and orig in raw_feature_names:
        return orig
    # Collapse derived names by longest raw feature prefix.
    if raw_feature_names:
        for raw in sorted(raw_feature_names, key=len, reverse=True):
            if orig == raw or orig.startswith(raw + "_"):
                return raw
    return orig

def preprocess_input(form_data):
    if raw_feature_names is None:
        raise RuntimeError("Model not initialized: raw_feature_names missing.")
    data = {}
    for col in raw_feature_names:
        val = form_data.get(col)
        if col in ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
            data[col] = float(val) if val not in (None, "") else np.nan
        else:
            data[col] = val if val not in ("", None) else np.nan
    return pd.DataFrame([data], columns=raw_feature_names)


def _store_history(model_key: str, input_dict: dict, prediction_text: str, score: float | None):
    conn = _db()
    try:
        conn.execute(
            """
            INSERT INTO prediction_history (user_id, model_key, input_json, prediction_text, score, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                session.get("user_id"),
                model_key,
                _json.dumps(input_dict, ensure_ascii=False),
                prediction_text,
                None if score is None else float(score),
                datetime.utcnow().isoformat(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _get_history(limit: int = 50):
    conn = _db()
    try:
        uid = session.get("user_id")
        if uid:
            rows = conn.execute(
                """
                SELECT id, model_key, prediction_text, score, created_at
                FROM prediction_history
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (uid, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, model_key, prediction_text, score, created_at
                FROM prediction_history
                WHERE user_id IS NULL
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()

def _validate_inputs(df_raw: pd.DataFrame):
    """
    Explanation Validation Layer:
    - Missing required inputs
    - Unknown category values
    - Out-of-distribution numeric values (simple z-score against training)
    """
    warnings = []
    if raw_feature_names is None:
        return warnings

    missing = [c for c in raw_feature_names if c not in df_raw.columns or pd.isna(df_raw.iloc[0][c])]
    if missing:
        warnings.append({
            "type": "missing_inputs",
            "message": "Some inputs are missing; the model will impute defaults. This can reduce reliability.",
            "fields": missing
        })

    # OOD check for numeric columns using training stats
    if X_train_raw_df is not None:
        numeric_cols = [c for c in ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History'] if c in X_train_raw_df.columns]
        for c in numeric_cols:
            try:
                val = float(df_raw.iloc[0][c])
            except Exception:
                continue
            train_col = pd.to_numeric(X_train_raw_df[c], errors='coerce')
            mu = float(np.nanmean(train_col))
            sigma = float(np.nanstd(train_col))
            if sigma > 0:
                z = abs((val - mu) / sigma)
                if z >= 3.0:
                    warnings.append({
                        "type": "out_of_distribution",
                        "message": f"'{c}' looks far from typical training values (|z|≈{z:.1f}). Explanations may be less reliable.",
                        "field": c,
                        "value": val
                    })

    # Unknown categories (best-effort): compare to training unique values
    if X_train_raw_df is not None:
        cat_cols = [c for c in raw_feature_names if c not in ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']]
        for c in cat_cols:
            v = df_raw.iloc[0][c]
            if pd.isna(v):
                continue
            train_vals = set(X_train_raw_df[c].dropna().astype(str).unique().tolist())
            if str(v) not in train_vals:
                warnings.append({
                    "type": "unknown_category",
                    "message": f"'{c}' value '{v}' was not seen in training. The model will ignore it (one-hot encoder).",
                    "field": c,
                    "value": str(v)
                })
    return warnings

def _ethical_safeguards(df_raw: pd.DataFrame):
    safeguards = []
    sensitive = ["Gender", "Married"]
    present = [c for c in sensitive if c in df_raw.columns and not pd.isna(df_raw.iloc[0][c])]
    if present:
        safeguards.append({
            "type": "sensitive_features_used",
            "message": "This model uses sensitive attributes (e.g., Gender/Married) as inputs. For real decisioning, consider removing them and re-training, and validate fairness on your deployment population.",
            "fields": present
        })
    return safeguards

@app.context_processor
def _inject_globals():
    return {"current_user": current_user()}


@app.route('/')
def home():
    return render_template('home.html')


@app.route('/learn')
def learn():
    return render_template('learn.html')

@app.route("/modules")
def modules_api():
    out = []
    for m in MODULES:
        item = dict(m)
        item["video_embed"] = ""
        out.append(item)
    return jsonify({"modules": out})

@app.route("/scenarios")
def scenarios_api():
    items = []
    for s in SCENARIOS.values():
        items.append(
            {
                "id": s["id"],
                "title": s.get("title", s["id"]),
                "emoji": s.get("emoji", "🎭"),
                "description": (s.get("story", "")[:120] + "…") if s.get("story") else "",
                "video_embed": "",
            }
        )
    items.sort(key=lambda x: x["id"])
    return jsonify({"scenarios": items})

@app.route("/scenario", methods=["POST"])
def scenario_api():
    payload = request.get_json(silent=True) or {}
    scenario_id = (payload.get("scenario_id") or "").strip()
    choice_id = (payload.get("choice_id") or "").strip()  # optional: user answer

    if scenario_id not in SCENARIOS:
        return jsonify({"error": "Unknown scenario_id"}), 400

    s = SCENARIOS[scenario_id]
    base = {
        "scenario_id": s["id"],
        "title": s.get("title", s["id"]),
        "emoji": s.get("emoji", "🎭"),
        "video_embed": "",
        "story": s.get("story", ""),
        "question": s.get("question", ""),
        "choices": [c["text"] for c in s.get("choices", [])],
        "choice_ids": [c["id"] for c in s.get("choices", [])],
        "hint": s.get("explain_like_im_five", ""),
    }

    if choice_id:
        correct = (choice_id == s.get("correct_choice"))
        feedback = (s.get("feedback") or {}).get(choice_id) or ("Correct! 🎯" if correct else "Try again!")
        base.update(
            {
                "selected": choice_id,
                "correct": bool(correct),
                "feedback": feedback,
                "progress": {
                    "points_awarded": 1 if correct else 0,
                },
            }
        )
        # Lightweight "progress feel" stored in session (safe even if user is logged out)
        try:
            prog = session.get("learning_progress") or {"points": 0, "correct": 0, "attempts": 0, "last": None}
            prog["attempts"] = int(prog.get("attempts") or 0) + 1
            if correct:
                prog["points"] = int(prog.get("points") or 0) + 1
                prog["correct"] = int(prog.get("correct") or 0) + 1
            prog["last"] = {"scenario_id": scenario_id, "choice_id": choice_id, "correct": bool(correct)}
            session["learning_progress"] = prog
        except Exception:
            pass
    else:
        base["feedback"] = ""
        base["correct"] = None

    return jsonify(base)

@app.route("/progress")
def progress_api():
    prog = session.get("learning_progress") or {"points": 0, "correct": 0, "attempts": 0, "last": None}
    return jsonify({"progress": prog})

@app.route("/learn/lime")
def learn_lime_api():
    return jsonify(
        {
            "title": "LIME (Zoom‑in Explanation) 🔍",
            "video_embed": "",
            "explanation": (
                "Think of LIME like zooming into ONE student’s exam paper.\n\n"
                "Instead of asking “what helps everyone in general?”, LIME asks:\n"
                "“Why did THIS student get these marks?”\n\n"
                "So LIME creates a tiny ‘local’ explanation around your one case and tells you the top reasons."
            ),
            "example": (
                "Mini story: You predict marks from study hours, sleep, and attendance.\n"
                "For one student, LIME might say:\n"
                "- ‘Study hours high’ supports higher marks\n"
                "- ‘Sleep low’ opposes higher marks\n"
                "That’s a local reason for THIS student—not a universal rule."
            ),
            "steps": [
                "Pick one prediction you want to explain (one person/one house/one application).",
                "Create many “nearby” fake examples (small changes around the same input).",
                "Ask the original model for predictions on these nearby examples.",
                "Fit a simple model locally (like a tiny rule/linear model) to imitate the original model nearby.",
                "Read the top factors as the local explanation.",
            ],
            "try_it_here": {
                "where": "Loan prediction page",
                "how": "Run a prediction, then click “Local explanation (LIME)”.",
            },
        }
    )

@app.route("/learn/shap")
def learn_shap_api():
    return jsonify(
        {
            "title": "SHAP (Who contributed what?) 🧠",
            "video_embed": "",
            "explanation": (
                "Think of SHAP like a group project.\n\n"
                "Final grade = base grade + contributions from each teammate.\n"
                "SHAP tells you exactly how much each feature ‘teammate’ contributed to the final result.\n\n"
                "Positive SHAP value = pushed the prediction up.\n"
                "Negative SHAP value = pushed the prediction down."
            ),
            "example": (
                "Mini story: House price prediction.\n"
                "Baseline price: $200k.\n"
                "- Area: +$70k (big house)\n"
                "- Condition: +$20k (excellent)\n"
                "- Rural location: -$15k\n"
                "Final: $275k.\n\n"
                "SHAP doesn’t just say ‘Area matters’—it says ‘Area added +$70k for THIS house’."
            ),
            "steps": [
                "Start from a baseline prediction (average case).",
                "Add features one-by-one in many different orders.",
                "Measure how the prediction changes when a feature joins the “team”.",
                "Average those changes → that feature’s SHAP contribution.",
                "Sort contributions to see the strongest drivers for this case.",
            ],
            "try_it_here": {
                "where": "Loan / House pages",
                "how": "Run a prediction, then click “Feature impact (SHAP)”.",
            },
        }
    )

@app.route("/learn/ethics")
def learn_ethics_api():
    return jsonify(
        {
            "title": "Ethical AI Basics 📚",
            "video_embed": "",
            "explanation": (
                "Ethical AI is like being a fair teacher.\n\n"
                "A fair teacher:\n"
                "- doesn’t give marks based on name or background,\n"
                "- explains why you got your grade,\n"
                "- lets you appeal if something feels wrong,\n"
                "- and improves the system if it’s unfair.\n\n"
                "In AI, we do the same: measure fairness, explain decisions, protect privacy, and add safety rules."
            ),
            "example": (
                "If an AI denies a loan, it should give a clear reason (not a mystery),\n"
                "and we should check if some groups get worse errors or outcomes."
            ),
            "steps": [
                "Define the goal (what should the AI do?) and the harm (what could go wrong?).",
                "Check data quality + imbalance + historical bias.",
                "Measure group outcomes and group error rates (fairness metrics).",
                "Add transparency: explanations + user-friendly warnings + recourse.",
                "Monitor after deployment (drift + fairness over time).",
            ],
        }
    )


@app.route('/loan')
def loan_page():
    # Existing loan demo UI (kept intact)
    return render_template('loan.html')


@app.route('/simulator')
def simulator_page():
    return render_template('simulator.html')


@app.route('/bias')
def bias_page():
    return render_template('bias.html')


@app.route('/dashboard')
def dashboard_page():
    return render_template('dashboard.html')


@app.route('/dataset')
def dataset_page():
    # We render server-side basics; page also supports client-side fetch.
    loan_path = os.path.join(DATASET_DIR, "loan_data.csv")
    house_path = os.path.join(DATASET_DIR, "House_price.csv")
    out = {"loan": None, "house": None}
    try:
        if os.path.exists(loan_path):
            df = pd.read_csv(loan_path)
            out["loan"] = {
                "path": "Dataset/loan_data.csv",
                "rows": int(df.shape[0]),
                "cols": int(df.shape[1]),
                "columns": df.columns.tolist(),
                "sample": df.head(8).to_dict(orient="records"),
            }
    except Exception:
        out["loan"] = None
    try:
        if os.path.exists(house_path):
            df = pd.read_csv(house_path)
            out["house"] = {
                "path": "Dataset/House_price.csv",
                "rows": int(df.shape[0]),
                "cols": int(df.shape[1]),
                "columns": df.columns.tolist(),
                "sample": df.head(8).to_dict(orient="records"),
            }
    except Exception:
        out["house"] = None

    return render_template("dataset.html", dataset=out)


@app.route('/upload')
def upload_page():
    return render_template('upload.html')


@app.route('/about')
def about_page():
    return render_template('about.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        if not username or not password:
            flash("Username and password are required.", "danger")
            return render_template("login.html")
        conn = _db()
        try:
            row = conn.execute("SELECT id, username, password_hash FROM users WHERE username = ?", (username,)).fetchone()
        finally:
            conn.close()
        if not row or not check_password_hash(row["password_hash"], password):
            flash("Invalid credentials.", "danger")
            return render_template("login.html")
        session["user_id"] = int(row["id"])
        next_url = request.args.get("next") or url_for("home")
        return redirect(next_url)
    return render_template("login.html")


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        if len(username) < 3 or len(password) < 4:
            flash("Username must be 3+ chars and password 4+ chars.", "danger")
            return render_template("register.html")
        conn = _db()
        try:
            conn.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, generate_password_hash(password), datetime.utcnow().isoformat()),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            flash("That username is already taken.", "danger")
            return render_template("register.html")
        finally:
            conn.close()
        flash("Account created. Please login.", "success")
        return redirect(url_for("login"))
    return render_template("register.html")


@app.route('/logout')
def logout():
    session.pop("user_id", None)
    return redirect(url_for("home"))


# ---------------- Product APIs (history / stats / report / upload) ----------------

@app.route("/api/history")
def api_history():
    limit = int(request.args.get("limit", "50") or 50)
    return jsonify({"items": _get_history(limit=limit)})


@app.route("/api/history.csv")
def api_history_csv():
    items = _get_history(limit=5000)
    if not items:
        df = pd.DataFrame(columns=["id", "created_at", "model_key", "prediction_text", "score"])
    else:
        df = pd.DataFrame(items)
    bio = io.BytesIO()
    df.to_csv(bio, index=False)
    bio.seek(0)
    return send_file(bio, mimetype="text/csv", as_attachment=True, download_name="prediction_history.csv")


@app.route("/api/stats")
def api_stats():
    items = _get_history(limit=1000)
    total = len(items)
    last_created_at = items[0]["created_at"] if items else None
    loan_items = [x for x in items if x.get("model_key") == "loan"]
    loan_approved_rate = None
    if loan_items:
        loan_approved_rate = sum(1 for x in loan_items if x.get("prediction_text") == "Approved") / len(loan_items)
    return jsonify(
        {
            "total_predictions": total,
            "loan_approved_rate": loan_approved_rate,
            "last_created_at": last_created_at,
            "recent": items[:10],
        }
    )


@app.route("/api/report/<int:history_id>.pdf")
def api_report_pdf(history_id: int):
    conn = _db()
    try:
        uid = session.get("user_id")
        if uid:
            row = conn.execute(
                "SELECT * FROM prediction_history WHERE id = ? AND user_id = ?",
                (history_id, uid),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM prediction_history WHERE id = ? AND user_id IS NULL",
                (history_id,),
            ).fetchone()
    finally:
        conn.close()
    if not row:
        return jsonify({"error": "Not found"}), 404

    model_key = row["model_key"]
    prediction_text = row["prediction_text"]
    score = row["score"]
    created_at = row["created_at"]
    input_dict = {}
    try:
        input_dict = _json.loads(row["input_json"])
    except Exception:
        input_dict = {}

    # Build a compact PDF report that looks like a product artifact.
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    w, h = letter
    y = h - 48

    c.setFont("Helvetica-Bold", 18)
    c.drawString(48, y, "AI Ethics Lab — Report")
    y -= 18
    c.setFont("Helvetica", 10)
    c.drawString(48, y, f"Generated at: {datetime.utcnow().isoformat()}Z")
    y -= 18
    c.setFont("Helvetica", 11)
    c.drawString(48, y, f"History ID: {history_id}")
    y -= 14
    c.drawString(48, y, f"Model: {model_key}")
    y -= 14
    c.drawString(48, y, f"Prediction time: {created_at}")
    y -= 14
    c.drawString(48, y, f"Prediction: {prediction_text}")
    y -= 14
    c.drawString(48, y, f"Score: {score if score is not None else '—'}")

    y -= 24
    c.setFont("Helvetica-Bold", 13)
    c.drawString(48, y, "Inputs")
    y -= 16
    c.setFont("Helvetica", 9)
    for k in sorted(input_dict.keys()):
        v = input_dict.get(k)
        line = f"{k}: {v}"
        c.drawString(48, y, line[:110])
        y -= 12
        if y < 72:
            c.showPage()
            y = h - 48
            c.setFont("Helvetica", 9)

    y -= 12
    c.setFont("Helvetica-Bold", 13)
    c.drawString(48, y, "Explainability + Bias snapshot (summary)")
    y -= 16
    c.setFont("Helvetica", 9)

    # For loan: add a bias snapshot male vs female for same input
    if model_key == "loan" and pipeline is not None and raw_feature_names is not None:
        try:
            base = dict(input_dict)
            base["Gender"] = "Male"
            df_m = pd.DataFrame([base], columns=raw_feature_names)
            pm = float(pipeline.predict_proba(df_m)[0, 1])
            base["Gender"] = "Female"
            df_f = pd.DataFrame([base], columns=raw_feature_names)
            pf = float(pipeline.predict_proba(df_f)[0, 1])
            c.drawString(48, y, f"Bias snapshot (Male vs Female) approved probability: {pm:.3f} vs {pf:.3f} (gap {pm-pf:+.3f})")
            y -= 12
        except Exception:
            pass
        c.drawString(48, y, "Explainability available in-app via SHAP and LIME endpoints.")
        y -= 12
        c.drawString(48, y, "Ethics note: sensitive attributes may influence outcomes; validate fairness before real deployment.")
        y -= 12
    else:
        c.drawString(48, y, "Explainability available in-app via SHAP and LIME endpoints.")
        y -= 12
        c.drawString(48, y, "Ethics note: validate performance and group errors on your deployment population.")
        y -= 12

    c.showPage()
    c.save()
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf", as_attachment=True, download_name=f"ai_ethics_report_{history_id}.pdf")


@app.route("/api/upload_predict", methods=["POST"])
def api_upload_predict():
    if "file" not in request.files:
        return jsonify({"error": "Missing file"}), 400
    model_key = (request.form.get("model_key") or "loan").strip()
    f = request.files["file"]
    if not f or not f.filename:
        return jsonify({"error": "Missing file"}), 400

    try:
        df = pd.read_csv(f)
    except Exception:
        return jsonify({"error": "Could not read CSV"}), 400

    df = df.head(200).copy()
    items = []
    explanation_preview = None

    if model_key == "loan":
        if pipeline is None or raw_feature_names is None:
            return jsonify({"error": "Loan model not loaded"}), 500
        # Align columns (missing columns will become NaN and be imputed by pipeline)
        for col in raw_feature_names:
            if col not in df.columns:
                df[col] = np.nan
        df = df[raw_feature_names]
        try:
            probs = pipeline.predict_proba(df)[:, 1]
            preds = (probs >= 0.5).astype(int)
            for i in range(len(df)):
                items.append(
                    {
                        "prediction_text": "Approved" if int(preds[i]) == 1 else "Rejected",
                        "score": float(probs[i]),
                    }
                )
            if len(df) >= 1:
                # Quick explanation preview: top 1-2 SHAP drivers (text only)
                Xp = pipeline.named_steps["preprocess"].transform(df.iloc[[0]])
                if hasattr(Xp, "toarray"):
                    Xp = Xp.toarray()
                Xp = np.asarray(Xp)
                vals = shap_explainer.shap_values(Xp)
                if isinstance(vals, list):
                    vals = vals[1]
                v = np.asarray(vals)[0]
                top_idx = np.argsort(np.abs(v))[::-1][:2]
                top_feats = [processed_feature_names[j] for j in top_idx]
                explanation_preview = "Top drivers (approx): " + ", ".join(top_feats)
        except Exception:
            return jsonify({"error": "Prediction failed"}), 500

    elif model_key == "house":
        if house_pipeline is None or house_raw_feature_names is None:
            return jsonify({"error": "House model not loaded"}), 500
        for col in house_raw_feature_names:
            if col not in df.columns:
                df[col] = np.nan
        df = df[house_raw_feature_names]
        try:
            prices = house_pipeline.predict(df)
            for i in range(len(df)):
                items.append({"prediction_text": f"${float(prices[i]):,.0f}", "score": float(prices[i])})
            if len(df) >= 1:
                Xp = house_pipeline.named_steps["preprocess"].transform(df.iloc[[0]])
                if hasattr(Xp, "toarray"):
                    Xp = Xp.toarray()
                Xp = np.asarray(Xp)
                v = np.asarray(house_shap_explainer.shap_values(Xp))[0]
                top_idx = np.argsort(np.abs(v))[::-1][:2]
                top_feats = [house_processed_feature_names[j] for j in top_idx]
                explanation_preview = "Top drivers (approx): " + ", ".join(top_feats)
        except Exception:
            return jsonify({"error": "Prediction failed"}), 500
    else:
        return jsonify({"error": "Unknown model"}), 400

    return jsonify({"n_rows": int(df.shape[0]), "items": items, "explanation_preview": explanation_preview})

@app.route('/house')
def house_page():
    return render_template('house.html')

@app.route('/predict', methods=['POST'])
def predict():
    if pipeline is None:
        return jsonify({'error': 'Model not loaded'})
    
    data = request.form
    df = preprocess_input(data)
    validation = _validate_inputs(df)
    safeguards = _ethical_safeguards(df)
    
    # Predict
    prob = pipeline.predict_proba(df)[0]
    prediction = int(pipeline.predict(df)[0])  # 0 or 1
    
    result = {
        'prediction': 'Approved' if prediction == 1 else 'Rejected',
        'probability': float(prob[1]), # Prob of Approved
        'input_processed': df.to_dict(orient='records')[0],
        'validation_warnings': validation,
        'ethical_safeguards': safeguards
    }
    try:
        _store_history(
            model_key="loan",
            input_dict=result["input_processed"],
            prediction_text=result["prediction"],
            score=result["probability"],
        )
    except Exception:
        # History should never break prediction
        pass
    return jsonify(result)

@app.route('/explain/shap', methods=['POST'])
def explain_shap():
    if pipeline is None or shap_explainer is None:
        return jsonify({'error': 'Model not loaded'}), 500
    data = request.form
    df = preprocess_input(data)
    validation = _validate_inputs(df)
    safeguards = _ethical_safeguards(df)

    Xp = pipeline.named_steps['preprocess'].transform(df)
    if hasattr(Xp, "toarray"):
        Xp = Xp.toarray()
    Xp = np.asarray(Xp)
    
    # Calculate SHAP values
    shap_values = shap_explainer.shap_values(Xp)
    
    # shap_values for binary classification might be a list of arrays (one for each class) or single array
    # For LinearExplainer with sklearn LR, it usually returns numpy array
    
    # Prepare data for chart
    # If shap_values is list, take index 1 (Approved)
    vals = shap_values
    if isinstance(vals, list):
        vals = vals[1]
        
    # If it's (1, n_features), flatten it
    if len(vals.shape) > 1:
        vals = vals[0]
        
    # Aggregate SHAP back to original features for readability
    agg = {}
    for i, fname in enumerate(processed_feature_names):
        orig = _original_feature_from_processed_name(fname)
        meta_key = _metadata_key_from_original_feature(orig)
        agg[meta_key] = agg.get(meta_key, 0.0) + float(vals[i])

    total_abs = sum(abs(v) for v in agg.values()) or 1.0
    explanation = []
    for orig, shap_val in agg.items():
        meta = FEATURE_METADATA.get(orig, {'name': orig, 'desc': '', 'positive': '', 'negative': ''})
        impact_desc = meta['positive'] if shap_val > 0 else meta['negative']
        why = impact_desc
        if orig in df.columns and not pd.isna(df.iloc[0][orig]):
            why = f"{impact_desc} (your value: {df.iloc[0][orig]})"
        explanation.append({
            'feature': orig,
            'shap_value': float(shap_val),
            'percent': float(abs(shap_val) / total_abs * 100.0),
            'meta': {
                'name': meta.get('name', orig),
                'description': meta.get('desc', ''),
                'impact_meaning': impact_desc,
                'why': why
            }
        })
    explanation.sort(key=lambda x: abs(x['shap_value']), reverse=True)
    
    return jsonify({
        'data': explanation,
        'info': EXPLANATIONS['shap'],
        'validation_warnings': validation,
        'ethical_safeguards': safeguards
    })

@app.route('/explain/lime', methods=['POST'])
def explain_lime():
    if pipeline is None or lime_explainer is None:
        return jsonify({'error': 'Model not loaded'}), 500
    data = request.form
    df = preprocess_input(data)
    validation = _validate_inputs(df)
    safeguards = _ethical_safeguards(df)

    Xp = pipeline.named_steps['preprocess'].transform(df)
    if hasattr(Xp, "toarray"):
        Xp = Xp.toarray()
    Xp = np.asarray(Xp)

    exp = lime_explainer.explain_instance(
        Xp[0],
        pipeline.named_steps['model'].predict_proba,
        num_features=5
    )
    
    # Enhance LIME output with metadata
    enhanced_lime = []
    for item in exp.as_list():
        # item is (feature_condition, weight)
        # We need to extract the feature name roughly to get metadata
        # LIME strings are like "ApplicantIncome <= 2500"
        raw_condition, weight = item
        raw_condition = str(raw_condition)

        # Make LIME conditions user-friendly by removing transformer prefixes.
        # Examples: "cat__Married_Yes <= 0.00" -> "Married_Yes <= 0.00"
        #           "num__ApplicantIncome > 0.50" -> "ApplicantIncome > 0.50"
        condition = raw_condition.replace("cat__", "").replace("num__", "")
        
        # Extract the feature token from the condition (best-effort)
        # Examples:
        #   "ApplicantIncome > 0.50" -> "ApplicantIncome"
        #   "0.00 < Married_Yes <= 1.00" -> "Married_Yes"
        feat_token = None
        try:
            # Split on common operators and whitespace
            for sep in ["<=", ">=", "<", ">", "="]:
                if sep in condition:
                    left = condition.split(sep, 1)[0].strip()
                    break
            else:
                left = condition.strip()
            # If left begins with a number (range form), take the next non-operator token
            parts = left.split()
            if parts and parts[0].replace(".", "", 1).isdigit() and len(parts) >= 2:
                for tok in parts[1:]:
                    if tok not in ("<", ">", "<=", ">=", "="):
                        feat_token = tok
                        break
            elif parts:
                feat_token = parts[0]
        except Exception:
            feat_token = None

        matched_feat = _metadata_key_from_original_feature(feat_token) if feat_token else None
        
        meta_info = {}
        if matched_feat:
            meta = FEATURE_METADATA.get(matched_feat, {'name': matched_feat, 'desc': '', 'positive': '', 'negative': ''})
            impact = meta.get('positive', '') if weight > 0 else meta.get('negative', '')
            why = impact or "This condition influenced the prediction locally."
            # Add applicant-specific value when available
            if matched_feat in df.columns and not pd.isna(df.iloc[0][matched_feat]):
                why = f"{why} (your value: {df.iloc[0][matched_feat]})"
            meta_info = {
                'name': meta.get('name', matched_feat),
                'description': meta.get('desc', ''),
                'impact_meaning': impact,
                'why': why
            }
        else:
            meta_info = {
                'name': feat_token or 'Unknown feature',
                'description': '',
                'impact_meaning': '',
                'why': 'This condition influenced the prediction locally.'
            }
            
        enhanced_lime.append({
            'feature': matched_feat or feat_token or None,
            'condition': condition,
            'weight': weight,
            'meta': meta_info
        })

    total_abs = sum(abs(float(x.get('weight', 0.0))) for x in enhanced_lime) or 1.0
    for x in enhanced_lime:
        x['percent'] = float(abs(float(x.get('weight', 0.0))) / total_abs * 100.0)

    return jsonify({
        'data': enhanced_lime,
        'info': EXPLANATIONS['lime'],
        'validation_warnings': validation,
        'ethical_safeguards': safeguards
    })

@app.route('/fairness', methods=['GET'])
def fairness():
    if pipeline is None:
        return jsonify({'error': 'Model not loaded'}), 500
    if fairness_report is None:
        return jsonify({'error': 'Fairness report not available. Re-run train_model.py to include test split artifacts.'}), 500
    # Add a plain-language guide for the UI
    out = dict(fairness_report)
    out["simple_explanations"] = {
        "n": "n: the number of examples in that group in the held-out test split.",
        "pred_positive_rate": "Pred+ rate: the percentage of cases the model predicts as Approved in each group. Large gaps can suggest demographic parity issues.",
        "tpr": "TPR (true positive rate): among truly approved cases, how often the model predicts Approved. Gaps can suggest unequal opportunity.",
        "fpr": "FPR (false positive rate): among truly rejected cases, how often the model predicts Approved. Gaps can indicate uneven error rates.",
        "diffs": "Diff values are max–min gaps across groups (bigger = more disparity).",
        "how_percentages": "Percentages are computed from counts. Example: Pred+ rate = (# predictions == Approved) / n. TPR = TP / (TP+FN). FPR = FP / (FP+TN)."
    }
    return jsonify(out)

# ---------------- House endpoints ----------------

def _house_preprocess_input(form_data):
    if house_raw_feature_names is None:
        raise RuntimeError("House model not initialized.")
    data = {}
    numeric_cols = {'Area', 'Bedrooms', 'Bathrooms', 'Floors', 'YearBuilt'}
    for col in house_raw_feature_names:
        val = form_data.get(col)
        if col in numeric_cols:
            data[col] = float(val) if val not in (None, "") else np.nan
        else:
            data[col] = val if val not in ("", None) else np.nan
    return pd.DataFrame([data], columns=house_raw_feature_names)

def _house_validate_inputs(df_raw: pd.DataFrame):
    warnings = []
    if house_raw_feature_names is None:
        return warnings
    missing = [c for c in house_raw_feature_names if c not in df_raw.columns or pd.isna(df_raw.iloc[0][c])]
    if missing:
        warnings.append({
            "type": "missing_inputs",
            "message": "Some inputs are missing; the model will impute defaults. This can reduce reliability.",
            "fields": missing
        })
    # OOD numeric check
    if house_X_train_raw_df is not None:
        for c in ['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'YearBuilt']:
            if c not in house_X_train_raw_df.columns:
                continue
            try:
                val = float(df_raw.iloc[0][c])
            except Exception:
                continue
            train_col = pd.to_numeric(house_X_train_raw_df[c], errors='coerce')
            mu = float(np.nanmean(train_col))
            sigma = float(np.nanstd(train_col))
            if sigma > 0:
                z = abs((val - mu) / sigma)
                if z >= 3.0:
                    warnings.append({
                        "type": "out_of_distribution",
                        "message": f"'{c}' looks far from typical training values (|z|≈{z:.1f}). Explanations may be less reliable.",
                        "field": c,
                        "value": val
                    })
    return warnings

def _house_ethical_safeguards(df_raw: pd.DataFrame):
    # For this toy dataset, we treat Neighborhood as a potential proxy feature.
    safeguards = []
    if 'Location' in df_raw.columns and not pd.isna(df_raw.iloc[0]['Location']):
        safeguards.append({
            "type": "proxy_feature_notice",
            "message": "Location can act as a proxy for socio-economic status. Use caution and validate fairness before real deployment.",
            "fields": ["Location"]
        })
    return safeguards

def _house_original_feature_from_processed(name: str) -> str:
    if not isinstance(name, str):
        return str(name)
    base = name
    if "__" in base:
        base = base.split("__", 1)[1]
    if house_raw_feature_names:
        for raw in sorted(house_raw_feature_names, key=len, reverse=True):
            if base == raw or base.startswith(raw + "_"):
                return raw
    return base

def _house_typical_label(feature: str, value):
    """Return a simple low/typical/high label based on training median (best-effort)."""
    if house_X_train_raw_df is None or feature not in house_X_train_raw_df.columns:
        return None
    try:
        v = float(value)
    except Exception:
        return None
    train_col = pd.to_numeric(house_X_train_raw_df[feature], errors='coerce')
    med = float(np.nanmedian(train_col))
    if np.isnan(med):
        return None
    # simple tolerance band around median
    if v >= med * 1.15:
        return "above typical"
    if v <= med * 0.85:
        return "below typical"
    return "around typical"

def _house_why(feature: str, sign: float, df_raw: pd.DataFrame, extra_hint: str = "") -> str:
    """Beginner-friendly 'why' sentence for a factor."""
    meta = HOUSE_FEATURE_METADATA.get(feature, {"name": feature, "desc": "", "positive": "", "negative": ""})
    val = df_raw.iloc[0].get(feature, None) if df_raw is not None else None
    direction = meta["positive"] if sign >= 0 else meta["negative"]
    # Add context label for numeric features
    label = _house_typical_label(feature, val) if feature in {"Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt"} else None
    parts = []
    if direction:
        parts.append(direction)
    if val is not None and not pd.isna(val):
        if label:
            parts.append(f"Your value is {val} ({label}).")
        else:
            parts.append(f"Your value is {val}.")
    if extra_hint:
        parts.append(extra_hint)
    return " ".join(parts).strip()

@app.route('/house/predict', methods=['POST'])
def house_predict():
    if house_pipeline is None:
        return jsonify({'error': 'House model not loaded. Run train_house_model.py'}), 500
    df = _house_preprocess_input(request.form)
    validation = _house_validate_inputs(df)
    safeguards = _house_ethical_safeguards(df)
    price = float(house_pipeline.predict(df)[0])
    try:
        _store_history(
            model_key="house",
            input_dict=df.to_dict(orient="records")[0],
            prediction_text=f"${price:,.0f}",
            score=price,
        )
    except Exception:
        pass
    return jsonify({
        "price": price,
        "validation_warnings": validation,
        "ethical_safeguards": safeguards
    })

@app.route('/house/explain/shap', methods=['POST'])
def house_explain_shap():
    if house_pipeline is None or house_shap_explainer is None:
        return jsonify({'error': 'House model not loaded'}), 500
    df = _house_preprocess_input(request.form)
    validation = _house_validate_inputs(df)
    safeguards = _house_ethical_safeguards(df)
    Xp = house_pipeline.named_steps['preprocess'].transform(df)
    if hasattr(Xp, "toarray"):
        Xp = Xp.toarray()
    Xp = np.asarray(Xp)
    shap_values = house_shap_explainer.shap_values(Xp)
    vals = shap_values[0] if len(np.asarray(shap_values).shape) > 1 else shap_values

    agg = {}
    for i, pname in enumerate(house_processed_feature_names):
        raw = _house_original_feature_from_processed(pname)
        agg[raw] = agg.get(raw, 0.0) + float(vals[i])

    total_abs = sum(abs(v) for v in agg.values()) or 1.0
    data = []
    for raw, v in sorted(agg.items(), key=lambda kv: abs(kv[1]), reverse=True):
        val = df.iloc[0].get(raw, None)
        meta = HOUSE_FEATURE_METADATA.get(raw, {"name": raw, "desc": "", "positive": "", "negative": ""})
        data.append({
            "feature": raw,
            "shap_value": float(v),
            "percent": float(abs(v) / total_abs * 100.0),
            "meta": {
                "name": meta.get("name", raw),
                "description": meta.get("desc", ""),
                "impact_meaning": "If this value pushes the estimate up, it increases price; if it pushes down, it decreases price.",
                "why": _house_why(raw, float(v), df_raw=df)
            }
        })

    return jsonify({
        "data": data,
        "info": {
            "title": "SHAP (House price)",
            "description": "SHAP breaks the predicted price into contributions from each input feature.",
            "details": "Think of SHAP as: baseline price + (feature contributions) = your predicted price. A positive contribution pushes the estimate up; a negative contribution pushes it down.",
            "interpretation": "Use the percentage as a quick “importance share” for this case. Large % means that factor mattered more for this prediction."
        },
        "validation_warnings": validation,
        "ethical_safeguards": safeguards
    })

@app.route('/house/explain/lime', methods=['POST'])
def house_explain_lime():
    if house_pipeline is None or house_lime_explainer is None:
        return jsonify({'error': 'House model not loaded'}), 500
    df = _house_preprocess_input(request.form)
    validation = _house_validate_inputs(df)
    safeguards = _house_ethical_safeguards(df)

    Xp = house_pipeline.named_steps['preprocess'].transform(df)
    if hasattr(Xp, "toarray"):
        Xp = Xp.toarray()
    Xp = np.asarray(Xp)

    exp = house_lime_explainer.explain_instance(
        Xp[0],
        house_pipeline.named_steps['model'].predict,
        num_features=6
    )

    out = []
    for cond, weight in exp.as_list():
        cond = str(cond).replace("cat__", "").replace("num__", "")
        # Try to map back to raw feature by prefix match
        feat = None
        for raw in sorted(house_raw_feature_names, key=len, reverse=True):
            if raw in cond:
                feat = raw
                break
        meta = HOUSE_FEATURE_METADATA.get(feat, {"name": feat or "Factor", "desc": "", "positive": "", "negative": ""})
        out.append({
            "feature": feat,
            "condition": cond,
            "weight": float(weight),
            "meta": {
                "name": meta.get("name", feat or "Factor"),
                "description": meta.get("desc", ""),
                "impact_meaning": "Positive weight tends to increase the local estimate; negative tends to decrease it.",
                "why": _house_why(feat, float(weight), df_raw=df, extra_hint=("LIME focuses only on your case and nearby similar cases." if feat else ""))
            }
        })

    total_abs = sum(abs(float(x.get('weight', 0.0))) for x in out) or 1.0
    for x in out:
        x['percent'] = float(abs(float(x.get('weight', 0.0))) / total_abs * 100.0)

    return jsonify({
        "data": out,
        "info": {
            "title": "LIME (House price)",
            "description": "LIME explains this single prediction by learning a simple local model around your input.",
            "details": "It generates nearby synthetic examples, fits an easy-to-read model locally, then reports which conditions mattered most near your case.",
            "interpretation": "Use the percentage as a share of LIME’s local explanation strength (not a probability). If SHAP and LIME agree on direction, confidence in the explanation is higher."
        },
        "validation_warnings": validation,
        "ethical_safeguards": safeguards
    })

@app.route('/house/explain/counterfactual', methods=['POST'])
def house_explain_counterfactual():
    if house_pipeline is None:
        return jsonify({'error': 'House model not loaded'}), 500
    df = _house_preprocess_input(request.form)
    validation = _house_validate_inputs(df)
    safeguards = _house_ethical_safeguards(df)
    base_price = float(house_pipeline.predict(df)[0])

    # Simple what-if: change SqFt by +/- 200 and Offers by +/- 1
    suggestions = []
    for delta in [200, -200, 500, -500]:
        if 'SqFt' in df.columns and not pd.isna(df.iloc[0]['SqFt']):
            tmp = df.copy()
            tmp['SqFt'] = float(tmp['SqFt'].iloc[0]) + delta
            price = float(house_pipeline.predict(tmp)[0])
            suggestions.append(f"If SqFt changes by {delta:+}, predicted price becomes ~${price:,.0f} (from ~${base_price:,.0f}).")
    for delta in [1, -1]:
        if 'Offers' in df.columns and not pd.isna(df.iloc[0]['Offers']):
            tmp = df.copy()
            tmp['Offers'] = max(0, int(float(tmp['Offers'].iloc[0]) + delta))
            price = float(house_pipeline.predict(tmp)[0])
            suggestions.append(f"If Offers changes by {delta:+}, predicted price becomes ~${price:,.0f} (from ~${base_price:,.0f}).")

    return jsonify({
        "data": suggestions[:6],
        "info": {
            "title": "Counterfactuals (House price)",
            "description": "What-if changes and how they would change the predicted price.",
            "details": "These are simple perturbations, not an optimization-based counterfactual.",
            "interpretation": "Use these as sensitivity checks."
        },
        "validation_warnings": validation,
        "ethical_safeguards": safeguards
    })

@app.route('/house/explain/anchor', methods=['POST'])
def house_explain_anchor():
    if house_pipeline is None:
        return jsonify({'error': 'House model not loaded'}), 500
    df = _house_preprocess_input(request.form)
    validation = _house_validate_inputs(df)
    safeguards = _house_ethical_safeguards(df)

    # Prefer the real ALiBi/AnchorTabular Anchors algorithm when available.
    # AnchorTabular is a classification explainer, so we explain the "high price vs low price"
    # bucket based on the median of y_test.
    pred_price = float(house_pipeline.predict(df)[0])
    bucket_threshold = house_anchor_price_threshold
    bucket_label = "high price" if bucket_threshold is not None and pred_price >= bucket_threshold else "low price"

    if house_anchor_explainer is None:
        # AnchorTabular import may fail in some environments (dependency issues).
        # When that happens, we still provide a real "anchor-like" rule by running
        # a sampling-based sufficient-condition search (same idea as Anchors).
        numeric_cols = ['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'YearBuilt']
        categorical_cols = ['Location', 'Condition', 'Garage']

        if house_X_train_raw_df is None or house_X_train_processed is None:
            # Ultimate fallback: coefficient-based rule (keeps the UI working).
            coefs = np.asarray(house_pipeline.named_steps['model'].coef_)
            importance = {}
            for i, pname in enumerate(house_processed_feature_names):
                raw = _house_original_feature_from_processed(pname)
                importance[raw] = importance.get(raw, 0.0) + float(abs(coefs[i]))
            top_raw = [k for k, _ in sorted(importance.items(), key=lambda kv: kv[1], reverse=True)][:3]
            conds = [f"{k} = {df.iloc[0].get(k)}" for k in top_raw]
            rule = "IF " + " AND ".join(conds) + " THEN predicted price is " + f"${pred_price:,.0f}"
            note = "Coefficient fallback (anchor search unavailable)."
            return jsonify({
                "data": {"rule": rule, "note": note},
                "info": {
                    "title": "Anchors (House price)",
                    "description": "Rule summary for this case.",
                    "details": "AnchorTabular was not available, so we used a coefficient-derived fallback rule.",
                    "interpretation": "Use as a high-level summary, not a guarantee."
                },
                "validation_warnings": validation,
                "ethical_safeguards": safeguards
            })

        target_bucket = 1 if bucket_threshold is not None and pred_price >= bucket_threshold else 0

        # Precompute training bucket predictions once.
        train_prices = np.asarray(house_pipeline.predict(house_X_train_raw_df), dtype=float)
        train_buckets = (train_prices >= float(bucket_threshold)).astype(int) if bucket_threshold is not None else np.zeros_like(train_prices, dtype=int)

        def _numeric_predicate(feature: str, instance_value: float):
            col = pd.to_numeric(house_X_train_raw_df[feature], errors='coerce')
            q1, q2, q3 = np.nanpercentile(col.to_numpy(dtype=float), [25, 50, 75])
            v = float(instance_value)
            # 3-bin split: low / typical-ish / high
            if v <= q1:
                return {"feature": feature, "kind": "num", "bin": "low", "text": f"{feature} <= {q1:.2f}", "mask_fn": ("<=", q1)}
            if v > q3:
                return {"feature": feature, "kind": "num", "bin": "high", "text": f"{feature} > {q3:.2f}", "mask_fn": (">", q3)}
            return {"feature": feature, "kind": "num", "bin": "typical", "text": f"{q1:.2f} < {feature} <= {q3:.2f}", "mask_fn": ("between", (q1, q3))}

        def _categorical_predicate(feature: str, instance_value):
            inst = str(instance_value)
            return {"feature": feature, "kind": "cat", "value": inst, "text": f"{feature} = {inst}", "mask_fn": ("eq", inst)}

        instance_row = df.iloc[0]
        preds_by_feature = []
        for f in numeric_cols:
            if f in instance_row.index and instance_row[f] is not None and not pd.isna(instance_row[f]):
                preds_by_feature.append(_numeric_predicate(f, instance_row[f]))
        for f in categorical_cols:
            if f in instance_row.index and instance_row[f] is not None and not pd.isna(instance_row[f]):
                preds_by_feature.append(_categorical_predicate(f, instance_row[f]))

        # Greedy anchor search: build a small set of predicates that keeps bucket stable.
        precision_target = 0.95
        max_anchor_size = 3

        # Start with empty anchor.
        anchor_preds = []
        best_precision = -1.0
        best_coverage = 0.0

        def _apply_pred_mask(pred, train_df: pd.DataFrame):
            f = pred["feature"]
            kind = pred["kind"]
            if kind == "cat":
                _, inst = pred["mask_fn"]
                return train_df[f].astype(str).to_numpy() == str(inst)
            # numeric
            col = pd.to_numeric(train_df[f], errors='coerce').to_numpy(dtype=float)
            op = pred["mask_fn"][0]
            if op == "<=":
                return col <= float(pred["mask_fn"][1])
            if op == ">":
                return col > float(pred["mask_fn"][1])
            if op == "between":
                low, high = pred["mask_fn"][1]
                return (col > float(low)) & (col <= float(high))
            return np.ones_like(col, dtype=bool)

        remaining = preds_by_feature[:]
        for _ in range(max_anchor_size):
            improved = False
            best_candidate = None
            best_candidate_precision = best_precision
            best_candidate_coverage = best_coverage

            for cand in remaining:
                # Combine masks: anchor_preds + cand
                mask = np.ones(len(house_X_train_raw_df), dtype=bool)
                for p in anchor_preds + [cand]:
                    mask &= _apply_pred_mask(p, house_X_train_raw_df)
                    if not mask.any():
                        break
                if not mask.any():
                    continue
                precision = float((train_buckets[mask] == target_bucket).mean())
                coverage = float(mask.mean())

                # Prefer meeting precision_target first; then maximize coverage.
                if precision >= precision_target:
                    if (best_candidate is None) or (coverage > best_candidate_coverage):
                        best_candidate = cand
                        best_candidate_precision = precision
                        best_candidate_coverage = coverage
                        improved = True
                else:
                    # If nothing meets the target yet, keep the best precision.
                    if (best_candidate is None) or (precision > best_candidate_precision) or (precision == best_candidate_precision and coverage > best_candidate_coverage):
                        best_candidate = cand
                        best_candidate_precision = precision
                        best_candidate_coverage = coverage

            if best_candidate is None:
                break

            anchor_preds.append(best_candidate)
            remaining = [p for p in remaining if p is not best_candidate]
            best_precision = best_candidate_precision
            best_coverage = best_candidate_coverage

            if best_precision >= precision_target:
                break

            # If we didn't improve at all in this step, stop.
            if not improved and best_precision < precision_target:
                # still allow 1 predicate if it exists; otherwise exit
                pass

        cond_texts = [p["text"] for p in anchor_preds if p.get("text")]
        rule = "IF " + (" AND ".join(cond_texts) if cond_texts else "conditions not determined") + f" THEN model predicts {bucket_label} bucket"
        rule += f" (anchor-like precision ~{best_precision:.2f}, coverage ~{best_coverage:.2f})"

        factors = []
        for p in anchor_preds:
            raw_feat = p["feature"]
            meta = HOUSE_FEATURE_METADATA.get(raw_feat, {"name": raw_feat, "desc": "", "positive": "", "negative": ""})
            your_val = instance_row.get(raw_feat, None)
            why = f"If this condition stays true, it keeps the prediction in the same '{bucket_label}' bucket for most similar training examples."
            if your_val is not None and not pd.isna(your_val):
                why += f" Your {meta.get('name', raw_feat)} is {your_val}."
            factors.append({
                "name": meta.get("name", raw_feat),
                "feature": raw_feat,
                "description": p.get("text", ""),
                "why": why
            })

        return jsonify({
            "data": {
                "rule": rule,
                "note": "Anchor-like (ALiBi concept) rule via sampling-based sufficient-condition search (AnchorTabular not available).",
                "factors": factors
            },
            "info": {
                "title": "Anchors (House price)",
                "description": "A rule summary that keeps the same prediction bucket.",
                "details": "We search for a small set of sufficient conditions using sampling from training data. This is meant to be an Anchors-style explanation.",
                "interpretation": "Use this as a local, case-specific rule (not a global truth)."
            },
            "validation_warnings": validation,
            "ethical_safeguards": safeguards
        })

    # --- Real AnchorTabular explanation ---
    try:
        Xp = house_pipeline.named_steps['preprocess'].transform(df)
        if hasattr(Xp, "toarray"):
            Xp = Xp.toarray()
        Xp = np.asarray(Xp, dtype=np.float32)

        exp = house_anchor_explainer.explain(Xp, threshold=0.95, delta=0.1)
        anchor_data = exp.data if hasattr(exp, "data") else {}
        anchor_conditions = anchor_data.get("anchor", []) if isinstance(anchor_data, dict) else []
        precision = anchor_data.get("precision", None) if isinstance(anchor_data, dict) else None
        coverage = anchor_data.get("coverage", None) if isinstance(anchor_data, dict) else None

        # Convert anchor to readable conditions.
        cond_texts = []
        if isinstance(anchor_conditions, (list, tuple)):
            for c in anchor_conditions:
                cond_texts.append(str(c))
        else:
            cond_texts = [str(anchor_conditions)]

        def _clean_cond(s: str) -> str:
            # Remove transformer prefixes like cat__/num__ to keep it beginner-friendly.
            return s.replace("cat__", "").replace("num__", "")

        cleaned_conds = [_clean_cond(c) for c in cond_texts if str(c).strip()]
        anchor_str = " AND ".join(cleaned_conds) if cleaned_conds else "conditions not shown"

        rule = f"IF {anchor_str} THEN model predicts {bucket_label} bucket"
        if precision is not None:
            rule += f" (anchor precision ~{float(precision):.2f})"

        # Build factor cards for the UI.
        factors = []
        for cond in cond_texts:
            cond_clean = _clean_cond(str(cond))

            matched_processed = None
            if isinstance(cond, str):
                for pname in house_processed_feature_names or []:
                    if pname and pname in cond:
                        matched_processed = pname
                        break

            raw_feat = _house_original_feature_from_processed(matched_processed) if matched_processed else None
            if raw_feat is None:
                # Best-effort: try the first token before an operator
                token = cond_clean.split()[0] if cond_clean else ''
                raw_feat = _house_original_feature_from_processed(token) if token else token

            meta = HOUSE_FEATURE_METADATA.get(raw_feat, {"name": raw_feat, "desc": "", "positive": "", "negative": ""})
            your_val = df.iloc[0].get(raw_feat) if raw_feat in df.columns else None
            why = f"This condition is part of the ALiBi/AnchorTabular anchor. If it stays true, the model is more likely to keep predicting the '{bucket_label}' bucket. "
            if your_val is not None and not pd.isna(your_val):
                why += f"Your {meta.get('name', raw_feat)} is {your_val}."

            factors.append({
                "name": meta.get("name", raw_feat),
                "feature": raw_feat,
                "description": cond_clean,
                "why": why.strip()
            })

        return jsonify({
            "data": {
                "rule": rule,
                "note": "ALiBi AnchorTabular: a real anchors rule for this case.",
                "factors": factors
            },
            "info": {
                "title": "Anchors (House price)",
                "description": "A rule summary that keeps the same prediction bucket.",
                "details": "We explain whether the model predicts a high vs low price bucket. The anchor rule is a set of sufficient conditions for this case.",
                "interpretation": "Use this as a local, case-specific rule (not a global truth)."
            },
            "validation_warnings": validation,
            "ethical_safeguards": safeguards
        })
    except Exception as e:
        # If anchor computation fails for any reason, don't break the app.
        print("House AnchorTabular explain failed:", str(e))
        return jsonify({
            "data": {"rule": "IF ... THEN ...", "note": "Anchor explanation failed; showing a placeholder rule."},
            "info": {
                "title": "Anchors (House price)",
                "description": "Rule summary for this case.",
                "details": "AnchorTabular explain step failed; check server logs for details.",
                "interpretation": "Use as a best-effort output."
            },
            "validation_warnings": validation,
            "ethical_safeguards": safeguards
        })

@app.route('/house/fairness', methods=['GET'])
def house_fairness():
    if house_pipeline is None:
        return jsonify({'error': 'House model not loaded'}), 500
    if house_fairness_report is None:
        return jsonify({'error': 'Fairness report not available. Run train_house_model.py'}), 500
    return jsonify(house_fairness_report)

@app.route('/explain/counterfactual', methods=['POST'])
def explain_counterfactual():
    if pipeline is None:
        return jsonify({'error': 'Model not loaded'}), 500
    # Simple manual Counterfactual since Alibi is missing
    # Perturb features to find minimal change to flip decision
    
    data = request.form
    df_orig = preprocess_input(data)
    current_pred = int(pipeline.predict(df_orig)[0])
    target_pred = 1 - current_pred
    
    # Try increasing/decreasing numerical features
    # ApplicantIncome, CoapplicantIncome, LoanAmount
    # Try flip Credit_History
    
    changes = []
    
    # Check Credit History first (strongest usually)
    df_temp = df_orig.copy()
    current_ch = df_temp['Credit_History'].values[0]
    target_ch = 1.0 if current_ch == 0.0 else 0.0
    df_temp['Credit_History'] = target_ch
    if int(pipeline.predict(df_temp)[0]) == target_pred:
        changes.append(f"Change Credit History to {target_ch}")
        
    # Check Income
    # Try increasing income by steps
    step = 1000
    df_temp = df_orig.copy()
    current_inc = df_temp['ApplicantIncome'].values[0]
    
    found = False
    for i in range(1, 20): # Try up to +20000
        new_inc = current_inc + (i * step)
        df_temp['ApplicantIncome'] = new_inc
        if int(pipeline.predict(df_temp)[0]) == target_pred:
            changes.append(f"Increase Applicant Income to {new_inc} (by {i*step})")
            found = True
            break
            
    if not found and current_pred == 0:
        # Maybe CoapplicantIncome
        pass

    if not changes:
        changes.append("Multiple changes required (Complex case)")
        
    return jsonify({
        'data': changes,
        'info': EXPLANATIONS['counterfactual']
    })

@app.route('/explain/anchor', methods=['POST'])
def explain_anchor():
    if pipeline is None:
        return jsonify({'error': 'Model not loaded'}), 500
    data = request.form
    df = preprocess_input(data)
    validation = _validate_inputs(df)
    safeguards = _ethical_safeguards(df)

    # Build a human-readable "anchor-like" rule by selecting the most influential
    # ORIGINAL (raw) features based on aggregated absolute coefficients.
    coefs = np.asarray(pipeline.named_steps['model'].coef_[0])
    importance = {}
    for i, pname in enumerate(processed_feature_names):
        raw = _metadata_key_from_original_feature(_original_feature_from_processed_name(pname))
        importance[raw] = importance.get(raw, 0.0) + float(abs(coefs[i]))

    top_raw = [k for k, _ in sorted(importance.items(), key=lambda kv: kv[1], reverse=True)][:3]

    # Helpers to describe values
    numeric_cols = {'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History'}
    factors = []
    conds = []

    for raw in top_raw:
        meta = FEATURE_METADATA.get(raw, {'name': raw, 'desc': '', 'positive': '', 'negative': ''})
        val = df.iloc[0].get(raw, None)

        if raw in numeric_cols:
            # Compare to training median for a simple "low/high" phrasing.
            label = None
            try:
                v = float(val)
                train_med = None
                if X_train_raw_df is not None and raw in X_train_raw_df.columns:
                    train_med = float(pd.to_numeric(X_train_raw_df[raw], errors='coerce').median())
                if train_med is not None and not np.isnan(train_med):
                    label = "high" if v >= train_med else "low"
            except Exception:
                pass
            if label:
                conds.append(f"{meta.get('name', raw)} is {label} ({val})")
            else:
                conds.append(f"{meta.get('name', raw)} = {val}")
        else:
            conds.append(f"{meta.get('name', raw)} = {val}")

        factors.append({
            "feature": raw,
            "name": meta.get("name", raw),
            "value": None if pd.isna(val) else val,
            "description": meta.get("desc", ""),
            "why": meta.get("positive", "") if int(pipeline.predict(df)[0]) == 1 else meta.get("negative", "")
        })

    prediction = "Approved" if int(pipeline.predict(df)[0]) == 1 else "Rejected"
    rule = "IF " + " AND ".join(conds) + f" THEN {prediction}"

    return jsonify({
        'data': {
            'rule': rule,
            'prediction': prediction,
            'factors': factors,
            'note': 'This is a simplified, human-readable rule derived from the most influential model features. It is not a guaranteed logical rule for all cases.'
        },
        'info': EXPLANATIONS['anchor'],
        'validation_warnings': validation,
        'ethical_safeguards': safeguards
    })

if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'false').lower() == 'true'
    app.run(host='0.0.0.0', port=port, debug=debug)
