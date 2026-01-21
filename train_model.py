#!/usr/bin/env python3
"""
Breast Cancer Prediction Model Training Script
Student: Sule Esther Oluwaseun
Matric Number: 22CD032200
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import os

def main():
    print("=" * 70)
    print("BREAST CANCER PREDICTION MODEL TRAINING")
    print("Student: Sule Esther Oluwaseun")
    print("Matric Number: 22CD032200")
    print("=" * 70)
    
    # Load the dataset
    print("\n1. Loading dataset...")
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['diagnosis'] = data.target
    print(f"   Dataset shape: {df.shape}")
    print(f"   Total samples: {len(df)}")
    
    # Select features (5 features as required)
    print("\n2. Selecting features...")
    selected_features = ['mean radius', 'mean texture', 'mean perimeter', 
                         'mean area', 'mean concavity']
    X = df[selected_features]
    y = df['diagnosis']
    print(f"   Selected features: {selected_features}")
    
    # Check for missing values
    print("\n3. Checking data quality...")
    print(f"   Missing values: {X.isnull().sum().sum()}")
    print(f"   Class distribution:")
    print(f"     Malignant (0): {sum(y==0)} samples")
    print(f"     Benign (1): {sum(y==1)} samples")
    
    # Split the data
    print("\n4. Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Training samples: {X_train.shape[0]}")
    print(f"   Testing samples: {X_test.shape[0]}")
    
    # Feature scaling
    print("\n5. Applying feature scaling...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("   Scaling completed!")
    
    # Train the model
    print("\n6. Training Logistic Regression model...")
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)
    print("   Training completed!")
    
    # Evaluate the model
    print("\n7. Evaluating model performance...")
    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)
    
    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    test_precision = precision_score(y_test, y_pred_test)
    test_recall = recall_score(y_test, y_pred_test)
    test_f1 = f1_score(y_test, y_pred_test)
    
    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE METRICS")
    print("=" * 70)
    print(f"\nTraining Accuracy:  {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"\nTesting Performance:")
    print(f"  Accuracy:   {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"  Precision:  {test_precision:.4f} ({test_precision*100:.2f}%)")
    print(f"  Recall:     {test_recall:.4f} ({test_recall*100:.2f}%)")
    print(f"  F1-Score:   {test_f1:.4f} ({test_f1*100:.2f}%)")
    print("=" * 70)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_test)
    print("\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"              Mal    Ben")
    print(f"Actual Mal  [{cm[0][0]:4d}  {cm[0][1]:4d}]")
    print(f"       Ben  [{cm[1][0]:4d}  {cm[1][1]:4d}]")
    
    # Save the model and scaler
    print("\n8. Saving model files...")
    model_dir = 'model'
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, 'breast_cancer_model.pkl')
    scaler_path = os.path.join(model_dir, 'scaler.pkl')
    features_path = os.path.join(model_dir, 'feature_names.pkl')
    
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(selected_features, features_path)
    
    print(f"   ✓ Model saved to: {model_path}")
    print(f"   ✓ Scaler saved to: {scaler_path}")
    print(f"   ✓ Features saved to: {features_path}")
    
    # Test loading the model
    print("\n9. Verifying saved model...")
    loaded_model = joblib.load(model_path)
    loaded_scaler = joblib.load(scaler_path)
    
    # Test with sample data
    sample_benign = np.array([[12.5, 18.2, 82.0, 490.0, 0.08]])
    sample_scaled = loaded_scaler.transform(sample_benign)
    prediction = loaded_model.predict(sample_scaled)[0]
    probability = loaded_model.predict_proba(sample_scaled)[0]
    
    print(f"   ✓ Model loaded successfully!")
    print(f"   ✓ Test prediction: {'Benign' if prediction == 1 else 'Malignant'}")
    print(f"   ✓ Confidence: Malignant={probability[0]*100:.2f}%, Benign={probability[1]*100:.2f}%")
    
    print("\n" + "=" * 70)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\nNext steps:")
    print("  1. Run the Flask app: python app.py")
    print("  2. Open browser to: http://localhost:5000")
    print("=" * 70)

if __name__ == "__main__":
    main()