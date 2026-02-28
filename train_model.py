import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

def train():
    # Load dataset
    df = pd.read_csv('Dataset/loan_data.csv')

    # Drop Loan_ID
    df = df.drop(columns=['Loan_ID'])

    # Handle Missing Values
    # Categorical: Mode
    cat_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History', 'Loan_Amount_Term']
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Numerical: Mean
    num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount']
    for col in num_cols:
        df[col] = df[col].fillna(df[col].mean())

    # Encode Categorical Variables
    # We use Label Encoding for simplicity to keep 1 column per feature for XAI interpretability
    label_encoders = {}
    cols_to_encode = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']
    
    for col in cols_to_encode:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    # Split features and target
    X = df.drop(columns=['Loan_Status'])
    y = df['Loan_Status']

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Evaluate
    print(f"Train Accuracy: {model.score(X_train, y_train)}")
    print(f"Test Accuracy: {model.score(X_test, y_test)}")

    # Save Artifacts (use numpy for X_train to avoid pandas version issues when loading)
    feature_names = list(X.columns)
    artifacts = {
        'model': model,
        'label_encoders': label_encoders,
        'X_train': X_train.values,
        'X_test': X_test.values,
        'y_train': y_train.values,
        'feature_names': feature_names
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
