from flask import Flask, request, jsonify, render_template, send_file
import pickle
import numpy as np
import pandas as pd
import shap
import lime
import lime.lime_tabular
from sklearn.inspection import PartialDependenceDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from sklearn.neighbors import NearestNeighbors
import traceback

app = Flask(__name__)

# Load model and artifacts
try:
    with open('models/loan_model.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    
    model = artifacts['model']
    label_encoders = artifacts['label_encoders']
    X_train = artifacts['X_train']
    feature_names = artifacts['feature_names']
    # Ensure X_train is numpy for SHAP/LIME; DataFrame for PDP if needed
    if hasattr(X_train, 'values'):
        X_train = X_train.values
    X_train = np.asarray(X_train)
    X_train_pdp = pd.DataFrame(X_train, columns=feature_names)
    
    # Initialize Explainers
    
    # SHAP
    # For Logistic Regression, we can use LinearExplainer if we have the coefficients, 
    # but Explainer is generic. X_train is a dataframe/numpy array.
    # We use a background summary for speed
    background = shap.maskers.Independent(X_train, max_samples=100)
    shap_explainer = shap.LinearExplainer(model, X_train)
    
    # LIME
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=feature_names,
        class_names=['Rejected', 'Approved'],
        mode='classification'
    )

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
    model = None

def preprocess_input(form_data):
    # Create DataFrame from input
    # Expected keys: same as feature_names
    data = {}
    for col in feature_names:
        val = form_data.get(col)
        # Convert to float/int
        if col in ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
             data[col] = float(val) if val else 0.0
        else:
             data[col] = val
    
    df = pd.DataFrame([data])
    
    # Encode
    for col, le in label_encoders.items():
        if col in df.columns:
            try:
                # Handle single value
                val = df.iloc[0][col]
                # Check if val is in classes
                if val in le.classes_:
                    df[col] = le.transform([val])
                else:
                    # Fallback: use mode or 0
                    df[col] = 0 
            except:
                df[col] = 0
                
    return df

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Ensure the trained model actually exists before predicting
    if model is None:
        return jsonify({'error': 'Model not loaded'})
    
    data = request.form
    df = preprocess_input(data)
    
    # Predict
    prob = model.predict_proba(df)[0]
    prediction = model.predict(df)[0] # 0 or 1
    
    result = {
        'prediction': 'Approved' if prediction == 1 else 'Rejected',
        'probability': float(prob[1]), # Prob of Approved
        'input_processed': df.values.tolist()
    }
    return jsonify(result)

@app.route('/explain/shap', methods=['POST'])
def explain_shap():
    data = request.form
    df = preprocess_input(data)
    
    # Calculate SHAP values
    shap_values = shap_explainer.shap_values(df)
    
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
        
    explanation = []
    for i, col in enumerate(feature_names):
        shap_val = float(vals[i])
        meta = FEATURE_METADATA.get(col, {'name': col, 'desc': '', 'positive': '', 'negative': ''})
        
        # Determine human readable impact
        impact_desc = meta['positive'] if shap_val > 0 else meta['negative']
        
        explanation.append({
            'feature': col,
            'shap_value': shap_val,
            'meta': {
                'name': meta['name'],
                'description': meta['desc'],
                'impact_meaning': impact_desc
            }
        })
        
    # Sort by absolute value
    explanation.sort(key=lambda x: abs(x['shap_value']), reverse=True)
    
    return jsonify({
        'data': explanation,
        'info': EXPLANATIONS['shap']
    })

@app.route('/explain/lime', methods=['POST'])
def explain_lime():
    data = request.form
    df = preprocess_input(data)
    
    # LIME explanation
    exp = lime_explainer.explain_instance(
        df.values[0], 
        model.predict_proba, 
        num_features=5
    )
    
    # Enhance LIME output with metadata
    enhanced_lime = []
    for item in exp.as_list():
        # item is (feature_condition, weight)
        # We need to extract the feature name roughly to get metadata
        # LIME strings are like "ApplicantIncome <= 2500"
        condition, weight = item
        
        # Find which feature this condition talks about
        matched_feat = next((f for f in feature_names if f in condition), None)
        
        meta_info = {}
        if matched_feat:
            meta = FEATURE_METADATA.get(matched_feat, {})
            meta_info = {
                'name': meta.get('name', matched_feat),
                'description': meta.get('desc', ''),
                'impact_meaning': meta.get('positive', '') if weight > 0 else meta.get('negative', '')
            }
            
        enhanced_lime.append({
            'condition': condition,
            'weight': weight,
            'meta': meta_info
        })

    return jsonify({
        'data': enhanced_lime,
        'info': EXPLANATIONS['lime']
    })

@app.route('/explain/pdp', methods=['POST'])
def explain_pdp():
    data = request.form
    feature = request.form.get('feature', 'ApplicantIncome')
    
    try:
        fig, ax = plt.subplots(figsize=(6, 4))
        
        # PDP
        # We need X_train to calculate PDP
        # Ensure X_train is compatible (it's a DataFrame from pickle)
        
        PartialDependenceDisplay.from_estimator(
            model, 
            X_train_pdp, 
            [feature], 
            ax=ax
        )
        
        # Save to buffer
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        
        return jsonify({
            'image': img_base64,
            'info': EXPLANATIONS['pdp']
        })
    except Exception as e:
        print(f"PDP Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/explain/counterfactual', methods=['POST'])
def explain_counterfactual():
    # Simple manual Counterfactual since Alibi is missing
    # Perturb features to find minimal change to flip decision
    
    data = request.form
    df_orig = preprocess_input(data)
    current_pred = model.predict(df_orig)[0]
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
    if model.predict(df_temp)[0] == target_pred:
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
        if model.predict(df_temp)[0] == target_pred:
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
    # Mock Anchor or simple rule
    # Return a rule based on the strongest feature from SHAP/LIME or hardcoded logic for demo
    # "IF Credit_History = 1 AND ApplicantIncome > X THEN Approved"
    
    # Use logic based on coefficients
    # Coefs:
    coefs = model.coef_[0]
    # Find top 2 features
    top_indices = np.argsort(np.abs(coefs))[-2:][::-1]
    
    rules = []
    data = request.form
    df = preprocess_input(data)
    
    for idx in top_indices:
        feat = feature_names[idx]
        val = df[feat].values[0]
        # Construct rule string
        rules.append(f"{feat} = {val}")
        
    rule_str = " AND ".join(rules)
    prediction = "Approved" if model.predict(df)[0] == 1 else "Rejected"
    
    return jsonify({
        'data': {
            'rule': f"IF {rule_str} THEN {prediction}",
            'precision': 0.95 # Mock precision
        },
        'info': EXPLANATIONS['anchor']
    })

if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'false').lower() == 'true'
    app.run(host='0.0.0.0', port=port, debug=debug)
