"""
Breast Cancer Prediction System - Flask Web Application
Student: Sule Esther Oluwaseun
Matric Number: 22CD032200
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the trained model, scaler, and feature names
MODEL_PATH = os.path.join('model', 'breast_cancer_model.pkl')
SCALER_PATH = os.path.join('model', 'scaler.pkl')
FEATURES_PATH = os.path.join('model', 'feature_names.pkl')

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    print("✓ Model loaded successfully!")
    print(f"✓ Features: {feature_names}")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    print("  Run 'python train_model.py' first to create model files")
    model = None
    scaler = None
    feature_names = None

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html', feature_names=feature_names)

@app.route('/predict', methods=['POST'])
def predict():
    """Make prediction based on user input"""
    try:
        if model is None or scaler is None:
            return jsonify({
                'error': 'Model not loaded. Please run train_model.py first.'
            }), 500
        
        # Get input data from the form
        features = []
        for feature in feature_names:
            value = float(request.form.get(feature, 0))
            features.append(value)
        
        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)
        
        # Scale the features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        prediction_proba = model.predict_proba(features_scaled)[0]
        
        # Prepare result
        result = {
            'prediction': 'Benign' if prediction == 1 else 'Malignant',
            'prediction_class': int(prediction),
            'confidence': {
                'malignant': float(prediction_proba[0] * 100),
                'benign': float(prediction_proba[1] * 100)
            },
            'input_values': {name: val for name, val in zip(feature_names, features)}
        }
        
        return jsonify(result)
    
    except ValueError as e:
        return jsonify({
            'error': f'Invalid input: {str(e)}. Please ensure all values are numeric.'
        }), 400
    except Exception as e:
        return jsonify({
            'error': f'Prediction error: {str(e)}'
        }), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'student': 'Sule Esther Oluwaseun',
        'matric': '22CD032200'
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("\n" + "=" * 70)
    print("BREAST CANCER PREDICTION SYSTEM")
    print("Student: Sule Esther Oluwaseun")
    print("Matric Number: 22CD032200")
    print("=" * 70)
    print(f"\n🌐 Server starting on http://localhost:{port}")
    print("📝 Press CTRL+C to quit\n")
    app.run(host='0.0.0.0', port=port, debug=True)