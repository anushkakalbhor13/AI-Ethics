from flask import Flask, request, jsonify, render_template, send_file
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

app = Flask(__name__)

# Globals (initialized after model load)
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

# ---- House price model bundle (separate) ----
house_pipeline = None
house_raw_feature_names = None
house_processed_feature_names = None
house_X_train_raw_df = None
house_X_train_processed = None
house_X_test_raw_df = None
house_y_test = None
house_shap_explainer = None
house_lime_explainer = None
house_fairness_report = None

# Beginner-friendly metadata for house features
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
    with open('models/loan_model.pkl', 'rb') as f:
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
    # Precompute processed training data for explainers
    X_train_processed = pipeline.named_steps['preprocess'].transform(X_train_raw_df)
    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()
    X_train_processed = np.asarray(X_train_processed)
    if processed_feature_names is None:
        # Fallback: generate best-effort names
        processed_feature_names = [f"f{i}" for i in range(X_train_processed.shape[1])]
    
    # Initialize Explainers

    # SHAP (linear model on processed features)
    shap_explainer = shap.LinearExplainer(pipeline.named_steps['model'], X_train_processed)

    # LIME (on processed features)
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train_processed),
        feature_names=processed_feature_names,
        class_names=['Rejected', 'Approved'],
        mode='classification'
    )

    # Precompute fairness report (held-out test set) if available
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

    # Human-Readable Feature Metadata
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
    # Log detailed error so it is easy to debug in any environment
    error_msg = f"Error loading model: {e}"
    print(error_msg)
    traceback.print_exc()
    try:
        with open('model_load_error.log', 'w', encoding='utf-8') as ef:
            ef.write(error_msg + '\\n')
            ef.write(traceback.format_exc())
    except Exception:
        # If even logging fails, we still want the app to start
        pass
    pipeline = None

# Load house model artifacts (optional)
try:
    with open('models/house_model.pkl', 'rb') as f:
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

@app.route('/')
def index():
    return render_template('index.html')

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

    # Anchor-like simple rule using the most influential raw features (abs coef aggregation)
    coefs = np.asarray(house_pipeline.named_steps['model'].coef_)
    importance = {}
    for i, pname in enumerate(house_processed_feature_names):
        raw = _house_original_feature_from_processed(pname)
        importance[raw] = importance.get(raw, 0.0) + float(abs(coefs[i]))
    top_raw = [k for k, _ in sorted(importance.items(), key=lambda kv: kv[1], reverse=True)][:3]
    conds = [f"{k} = {df.iloc[0].get(k)}" for k in top_raw]
    rule = "IF " + " AND ".join(conds) + " THEN predicted price is " + f"${float(house_pipeline.predict(df)[0]):,.0f}"

    return jsonify({
        "data": {"rule": rule, "note": "Simplified rule derived from top model features for this case."},
        "info": {
            "title": "Anchors (House price)",
            "description": "A simplified if-then rule for this case.",
            "details": "Derived from model coefficients aggregated to raw features.",
            "interpretation": "Use as a high-level summary, not a guarantee."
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
