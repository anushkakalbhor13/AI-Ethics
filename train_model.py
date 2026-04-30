import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, classification_report

def train():
    # Load dataset
    df = pd.read_csv('Dataset/loan_data.csv')

    # Drop Loan_ID
    df = df.drop(columns=['Loan_ID'])

    # Split features and target
    X = df.drop(columns=['Loan_Status'])
    # Convert Loan_Status to 0/1 (N -> 0, Y -> 1)
    y = df['Loan_Status'].map({'N': 0, 'Y': 1}).astype(int)

    # Column types
    numeric_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
    categorical_features = [c for c in X.columns if c not in numeric_features]

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Preprocessing
    numeric_transformer = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
        ],
        remainder='drop'
    )

    # Model (balanced helps if approvals/rejections are imbalanced)
    model = LogisticRegression(max_iter=5000, class_weight='balanced')
    pipeline = Pipeline(steps=[('preprocess', preprocessor), ('model', model)])

    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)
    y_proba_test = pipeline.predict_proba(X_test)[:, 1]
    print(f"Train Accuracy: {accuracy_score(y_train, y_pred_train):.4f}")
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred_test):.4f}")
    print(f"Test Balanced Accuracy: {balanced_accuracy_score(y_test, y_pred_test):.4f}")
    try:
        print(f"Test ROC AUC: {roc_auc_score(y_test, y_proba_test):.4f}")
    except Exception:
        pass
    print("Classification report (test):")
    print(classification_report(y_test, y_pred_test, digits=4))

    # Save Artifacts
    # Keep raw training matrix as numpy + raw feature names (more robust than pickling a DataFrame)
    raw_feature_names = list(X.columns)
    X_train_raw = X_train.to_numpy()
    X_test_raw = X_test.to_numpy()
    y_test_arr = y_test.to_numpy()

    # Persist transformed feature names for XAI
    try:
        processed_feature_names = pipeline.named_steps['preprocess'].get_feature_names_out().tolist()
    except Exception:
        processed_feature_names = None

    artifacts = {
        'pipeline': pipeline,
        'raw_feature_names': raw_feature_names,
        'processed_feature_names': processed_feature_names,
        'X_train_raw': X_train_raw,
        'X_test_raw': X_test_raw,
        'y_test': y_test_arr
    }

    with open('models/loan_model.pkl', 'wb') as f:
        pickle.dump(artifacts, f)

    print("Model and artifacts saved to models/loan_model.pkl")

if __name__ == "__main__":
    print("Starting training...")
    try:
        train()
    except Exception as e:
        print(f"Error: {e}")
