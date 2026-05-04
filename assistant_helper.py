"""
assistant_helper.py

Lightweight assistant responder implementing the AI Ethics Lab behavior rules.
Provides `generate_assistant_response` used by the Flask app.

Keep responses short by default; adapt explanation level: beginner/intermediate/advanced.
"""
from typing import Any, Dict, Optional
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()



BIAS_DIFF_THRESHOLD = 0.10  # heuristic for flagging large metric gaps


def _short(text: str, limit: int = 600) -> str:
    if not text:
        return ""
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _fmt_score(score: Optional[float]) -> str:
    if score is None:
        return "(score not available)"
    try:
        return f"{float(score):.2f}"
    except Exception:
        return str(score)


def _detect_bias(simulation_data: Dict[str, Any]) -> Optional[str]:
    if not simulation_data:
        return None
    # Look for fairness_report by convention
    fr = simulation_data.get("fairness_report") or simulation_data.get("fairness") or {}
    if not fr:
        return None
    # Check some common summary keys
    for k in ("demographic_parity_diff", "equal_opportunity_diff", "fpr_diff"):
        v = None
        try:
            v = fr.get("summary", {}).get(k) if isinstance(fr, dict) else None
        except Exception:
            v = None
        if v is not None and isinstance(v, (int, float)) and abs(v) >= BIAS_DIFF_THRESHOLD:
            return f"Detected disparity in `{k}` ≈ {v:.2f}. This may indicate group-level unfairness."
    return None


def fallback_answer(query: str) -> str:
    """Offline rule-based responder. Returns a short explanation plus one example.

    Always returns a non-empty, user-friendly string.
    """
    if not query:
        return "That's a great question! Could you say a bit more — model behavior, explanations, or ethics?"

    q = query.lower()

    # Greetings / help
    if any(x in q for x in ("hello", "hi", "hey")):
        return "Hi there — happy to help. For example, ask: 'Explain SHAP for my prediction.'"
    if 'help' in q:
        return "Ask about AI concepts, model outputs, explainability, or fairness. For example: 'What is overfitting?'"
    if any(x in q for x in ("confused", "don't understand", "dont understand", "not sure", "unclear")):
        return "Let's take it step by step. Tell me whether it's about model performance, feature importance, or data quality. For example: 'I'm confused about precision vs recall.'"

    # Core definitions
    if 'what is ai' in q or 'what is artificial intelligence' in q or q.strip() == 'ai':
        return "AI is machines performing tasks that normally require human intelligence. For example, recommendation systems suggest movies based on user history."
    if 'what is ml' in q or 'what is machine learning' in q or q.strip() == 'ml':
        return "Machine learning teaches systems to learn patterns from data to make predictions. For example, spam filters learn from labeled emails to spot spam."
    if 'neural network' in q or 'deep learning' in q or q.strip() == 'nn':
        return "Neural networks are layered models that learn complex patterns from data. For example, convolutional nets identify objects in images."

    # Explainability
    if 'shap' in q:
        return "SHAP assigns credit for a prediction to input features using Shapley values. For example, SHAP might show that income increased loan approval probability by 10%."
    if 'lime' in q:
        return "LIME explains a single prediction by fitting a simple model near that example. For example, LIME can list top features driving one loan decision."
    if 'xai' in q or 'explainability' in q:
        return "Explainability techniques reveal why models make decisions. For example, SHAP gives feature attributions; LIME gives local approximations."

    # Ethics / fairness
    if 'bias' in q or 'fairness' in q or 'transparency' in q:
        return "Bias means model errors affect groups unevenly; fairness checks compare metrics across groups. For example, compare false negative rates between groups to spot disparities."

    # Comparisons
    if 'ai vs ml' in q or 'ai versus ml' in q or 'ai vs. ml' in q:
        return "AI is the broad field; ML is the data-driven subset. For example, rule-based systems are AI; learned classifiers are ML."
    if 'classification vs regression' in q or 'classification vs. regression' in q:
        return "Classification predicts categories; regression predicts continuous values. For example, predicting spam is classification; predicting price is regression."
    if 'ml vs dl' in q or 'deep learning vs machine learning' in q:
        return "Deep learning uses large neural networks and lots of data; ML includes simpler models too. For example, image tasks often use deep learning."

    # Model concepts
    if 'overfit' in q or 'overfitting' in q:
        return "Overfitting is when a model learns noise from training data and fails on new data. For example, perfect train accuracy but poor test accuracy indicates overfitting."
    if 'regularization' in q or 'l1' in q or 'l2' in q:
        return "Regularization penalizes complexity to improve generalization. For example, L2 shrinks weights to reduce overfitting."
    if 'cross-validation' in q or 'k-fold' in q or 'cv ' in q:
        return "Cross-validation tests model performance with repeated train/test splits. For example, 5-fold CV averages results across five splits."
    if 'precision' in q and 'recall' in q:
        return "Precision is correctness among positive predictions; recall is coverage of actual positives. For example, high recall finds most cases but may lower precision."
    if 'roc' in q or 'auc' in q:
        return "ROC AUC measures ranking quality across thresholds. For example, AUC=0.9 suggests strong class separation."
    if 'calibration' in q:
        return "Calibration checks if predicted probabilities match observed frequencies. For example, predictions near 0.8 should be right about 80% of the time."

    # Helpful fallback
    return "That's a great question! Could you be a bit more specific — do you mean model behavior, feature importance, or fairness?"
def generate_llm_response(query: str, history: Optional[list] = None, prediction_output: Optional[Dict[str, Any]] = None, simulation_data: Optional[Dict[str, Any]] = None, page: Optional[str] = None, dataset_info: Optional[Dict[str, Any]] = None) -> str:
    """Generate a natural reply using Groq LLM.

    Falls back to `fallback_answer` on any failure, returning a friendly non-empty string.
    """
    print("GROQ LLM CALLED")
    if not query:
        return fallback_answer(query)

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("GROQ API key missing: GROQ_API_KEY is not set")
        return fallback_answer(query)

    try:
        client = Groq(api_key=api_key)
    except Exception as e:
        print("GROQ client init error:", str(e))
        return fallback_answer(query)

    # Normalize and limit history to last N messages
    hist = history or []
    try:
        # accept list of dicts with 'role' and 'content' or 'text'
        hist_msgs = []
        for h in (hist[-10:] if isinstance(hist, list) else []):
            if not isinstance(h, dict):
                continue
            role = h.get('role') or 'user'
            content = h.get('content') or h.get('text') or ''
            if content:
                hist_msgs.append({"role": role, "content": str(content)})
    except Exception:
        hist_msgs = []

    # Build a concise system prompt embedding the page, recent history and prediction context
    sys_parts = [
        "You are a helpful AI assistant inside an AI Ethics platform.",
        f"Current page: {page or 'unknown'}",
        "Give clear, concise answers. Avoid unnecessary repetition and maintain context continuity.",
    ]
    try:
        if dataset_info:
            # include a short dataset summary
            ds_name = dataset_info.get('name') if isinstance(dataset_info, dict) else str(dataset_info)
            ds_rows = dataset_info.get('rows') if isinstance(dataset_info, dict) else None
            ds_cols = dataset_info.get('columns') if isinstance(dataset_info, dict) else None
            sys_parts.append(f"Dataset: {ds_name}.")
            if ds_rows:
                sys_parts.append(f"Rows: {ds_rows}.")
            if ds_cols and isinstance(ds_cols, (list, tuple)):
                sys_parts.append("Columns: " + ", ".join([str(c) for c in ds_cols[:20]]))
    except Exception:
        pass
    try:
        if prediction_output:
            sys_parts.append("Current prediction: " + _short(str(prediction_output)))
    except Exception:
        pass
    try:
        if simulation_data:
            sys_parts.append("Simulation data: " + _short(str(simulation_data)))
    except Exception:
        pass

    # Page-specific guidance
    try:
        p = (page or "").lower()
        if 'loan' in p:
            sys_parts.append("Page context: This is the loan prediction page — focus on approval, features, and risk. Explain which features influenced the prediction and mitigation steps.")
        elif 'simulator' in p:
            sys_parts.append("Page context: This is the simulator — explain simulation outputs, scenarios, and sensitivities.")
        elif 'bias' in p or 'fair' in p:
            sys_parts.append("Page context: This is the bias analysis page — discuss group metrics, disparities, and fairness interventions.")
        else:
            sys_parts.append("Page context: General AI/ML assistant — answer technical or conceptual questions clearly.")
    except Exception:
        pass

    # Include a short history summary in the system prompt to help with follow-ups
    if hist_msgs:
        history_summary = []
        for m in hist_msgs:
            # show short form
            history_summary.append(f"{m['role']}: {_short(m['content'], limit=200)}")
        sys_parts.append("Conversation history:\n" + "\n".join(history_summary))

    messages = [{"role": "system", "content": "\n".join(sys_parts)}]
    # append each recent history message as message entries to preserve turn order
    messages.extend(hist_msgs)
    messages.append({"role": "user", "content": query})

    # If we have a prediction, prefer a concise prediction-analysis system prompt
    if prediction_output:
        try:
            pred_text = _short(str(prediction_output), limit=800)
            sim_text = _short(str(simulation_data), limit=800) if simulation_data else "(no input data provided)"
            pred_sys = (
                "You are an AI assistant analyzing a model prediction.\n\n"
                f"Prediction:\n{pred_text}\n\n"
                f"Input data:\n{sim_text}\n\n"
                "User question will follow.\n\n"
                "Instructions:\n"
                "- Explain why the prediction was made.\n"
                "- Mention important features and their influence.\n"
                "- Interpret the confidence score.\n"
                "- Be specific to this platform and avoid generic answers.\n"
            )
            # replace system prompt with prediction-focused one
            messages[0] = {"role": "system", "content": pred_sys}
        except Exception:
            pass

    try:
        print("GROQ LLAMA-3.3-70B-VERSATILE MODEL USED")
        resp = client.chat.completions.create(model="llama-3.3-70b-versatile", messages=messages)
        # Try to extract content per spec
        content = None
        try:
            content = resp.choices[0].message.content
        except Exception:
            try:
                # dict-like fallback
                content = resp["choices"][0]["message"]["content"]
            except Exception:
                content = None
        if content and isinstance(content, str) and content.strip():
            # Truncate to max 4 lines for concise responses
            lines = content.strip().splitlines()
            if len(lines) > 4:
                content = "\n".join(lines[:4])
            return content.strip()
        # empty response -> fallback
        print("GROQ returned empty response, using fallback")
        return fallback_answer(query)
    except Exception as e:
        print("GROQ error:", str(e))
        return fallback_answer(query)
    
def generate_assistant_response(
    page: Optional[str] = None,
    user_action: Optional[str] = None,
    dataset_info: Optional[Dict[str, Any]] = None,
    simulation_data: Optional[Dict[str, Any]] = None,
    prediction_output: Optional[Dict[str, Any]] = None,
    level: str = "beginner",
    history: Optional[list] = None,
) -> Dict[str, Any]:
    """Generate a short, structured assistant response following behavior rules.

    Inputs are optional; the responder will be conservative and state uncertainty when needed.
    Returns a dict with keys: explanation, example, ethical_concern, improvement, follow_up.
    """
    level = (level or "beginner").lower()
    explanation = ""
    example = ""
    ethical = None
    improvement = None
    follow_up = None

    q = (user_action or "")
    q_low = q.lower() if isinstance(q, str) else ""

    # Helper: detect if the user explicitly refers to 'this prediction/result/model output'
    def _explicit_context_request(text: str) -> bool:
        if not text:
            return False
        markers = ["this prediction", "this result", "this model output", "this output", "this decision"]
        for m in markers:
            if m in text:
                return True
        return False

    # Always attempt to detect bias signals from simulation_data
    bias_msg = _detect_bias(simulation_data) if isinstance(simulation_data, dict) else None

    # Dataset-aware responses: if user asks about dataset, return rows, columns, and per-feature meanings when possible
    ds_q = False
    if isinstance(q, str):
        qlow = q.lower()
        if any(phrase in qlow for phrase in ("what dataset", "explain loan dataset", "explain house dataset", "what dataset is used", "what dataset is")):
            ds_q = True
    if ds_q:
        # Use dataset_info if provided, else try to infer from page
        ds = dataset_info or {}
        name = ds.get('name') if isinstance(ds, dict) and ds.get('name') else ("unknown dataset")
        rows = ds.get('rows') if isinstance(ds, dict) else None
        cols = ds.get('columns') if isinstance(ds, dict) else None

        # Provide feature descriptions for known datasets
        loan_feature_desc = {
            "Loan_ID": "Unique loan application identifier.",
            "Gender": "Applicant gender (Male/Female).",
            "Married": "Marital status of applicant (Yes/No).",
            "Dependents": "Number of dependents claimed by applicant.",
            "Education": "Education level (Graduate/Not Graduate).",
            "Self_Employed": "Whether applicant is self-employed (Yes/No).",
            "ApplicantIncome": "Applicant's monthly income in dollars.",
            "CoapplicantIncome": "Co-applicant's monthly income in dollars.",
            "LoanAmount": "Requested loan amount (in thousands).",
            "Loan_Amount_Term": "Repayment term (in months).",
            "Credit_History": "Indicator of past loan repayment (1.0 = good, 0.0 = poor).",
            "Property_Area": "Type of property area (Urban/Semiurban/Rural).",
            "Loan_Status": "Target label indicating approval (Y/N).",
        }

        house_feature_desc = {
            "House_ID": "Unique identifier for the house record.",
            "Bedrooms": "Number of bedrooms.",
            "Bathrooms": "Number of bathrooms.",
            "SquareFootage": "Living area size in square feet.",
            "Location": "Geographic area or neighborhood.",
            "Price": "Target house sale price.",
            "Garage": "Whether the house has a garage (Yes/No or number of spaces).",
            "YearBuilt": "Year the house was built.",
        }

        # Build answer
        lines = []
        if rows:
            lines.append(f"The {name} contains {rows} records.")
        else:
            lines.append(f"The dataset is {name}.")
        if cols and isinstance(cols, (list, tuple)):
            lines.append(f"It has {len(cols)} features: {', '.join(cols)}.")
            # provide per-column meanings when known
            details = []
            for c in cols:
                desc = loan_feature_desc.get(c) or house_feature_desc.get(c) or "(no description available)"
                details.append(f"{c}: {desc}")
            lines.append("Feature descriptions:\n" + "\n".join(details))
        else:
            lines.append("Column information not available.")

        return {
            "explanation": _short("\n".join(lines), limit=1500),
            "example": None,
            "ethical_concern": None,
            "improvement": None,
            "follow_up": None,
            "metadata": {"page": page, "dataset_info": ds}
        }


    # If user explicitly asked about "this prediction/result/..." but no prediction available
    if _explicit_context_request(q_low) and not (prediction_output and isinstance(prediction_output, dict)):
        # Only ask for prediction when context is explicitly required
        explanation = "Please run a prediction first so I can explain it."
        follow_up = "Run the prediction on this page and then ask me to explain the result."
        return {
            "explanation": _short(explanation),
            "example": _short(example),
            "ethical_concern": None,
            "improvement": None,
            "follow_up": follow_up,
            "metadata": {"level": level, "page": page, "user_action": user_action},
        }

    # If prediction present, prioritize contextual explanation but still answer general queries
    if prediction_output and isinstance(prediction_output, dict):
        label = prediction_output.get("label") or prediction_output.get("prediction")
        score = prediction_output.get("score") or prediction_output.get("probability")
        # Basic contextual summary
        if label is not None:
            if level == "beginner":
                explanation = f"Model prediction: {label}. Confidence: {_fmt_score(score)}."
            elif level == "intermediate":
                explanation = f"Prediction: {label} (confidence {_fmt_score(score)}). Use local explanations (LIME/SHAP) for feature contributions." 
            else:
                explanation = f"Predicted: {label} (score {_fmt_score(score)}). Check calibration and local attributions for deeper analysis." 
        else:
            explanation = "The model returned a result but no explicit label was provided."

        # If user asked a specific question beyond just 'explain this', always call Groq LLM
        if q_low:
            llm_resp = generate_llm_response(q, history=history, prediction_output=prediction_output, simulation_data=simulation_data, page=page)
            explanation += "\n\n" + _short(llm_resp)

        # Add bias note when available
        if bias_msg:
            ethical = _short(bias_msg)
            improvement = _short("Check group metrics, consider removing sensitive features or applying fairness-aware training, and validate post-retrain metrics.")
        elif simulation_data and isinstance(simulation_data, dict) and simulation_data.get("uses_sensitive_features"):
            ethical = "Model uses sensitive attributes; consider removing them and evaluating fairness by group."
            improvement = _short("Retrain without sensitive features, measure fairness metrics (TPR gap, demographic parity), and add transparency and recourse.")

        follow_up = None

        return {
            "explanation": _short(explanation),
            "example": _short(example),
            "ethical_concern": ethical,
            "improvement": _short(improvement),
            "follow_up": follow_up,
            "metadata": {"level": level, "page": page, "user_action": user_action},
        }

    # No prediction present -> answer general or technical questions normally
    # Provide canned/explanatory responses for common AI/ML terms; otherwise give a sensible generic reply.
    if q_low:
        # Use Groq LLM for general questions (falls back internally if needed)
        general = generate_llm_response(q, history=history, prediction_output=prediction_output, simulation_data=simulation_data, page=page)
        explanation = general
        follow_up = None
        # Add bias guidance if simulation_data suggests issues
        if bias_msg:
            ethical = _short(bias_msg)
            improvement = _short("Investigate group metrics and consider fairness interventions such as reweighting or constraints.")
        return {
            "explanation": _short(explanation),
            "example": _short(example),
            "ethical_concern": ethical,
            "improvement": _short(improvement),
            "follow_up": follow_up,
            "metadata": {"level": level, "page": page, "user_action": user_action},
        }

    # Fallback: no query provided — give a helpful prompt
    explanation = "Ask a technical question or run a prediction to get contextual insights."
    follow_up = None
    return {
        "explanation": _short(explanation),
        "example": _short(example),
        "ethical_concern": ethical,
        "improvement": _short(improvement),
        "follow_up": follow_up,
        "metadata": {"level": level, "page": page, "user_action": user_action},
    }
