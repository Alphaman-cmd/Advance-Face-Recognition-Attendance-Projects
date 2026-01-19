# Import necessary libraries
from flask import Flask, request, jsonify
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

app = Flask(__name__)

# Load the data and train the model
def train_model():
    # Load data from Excel
    data = pd.read_excel('health_data.xlsx')
    
    # Preprocessing
    X = data.drop('target', axis=1)  # Feature columns
    y = data['target']               # Target column

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train a Decision Tree or Random Forest model
    model = RandomForestClassifier()  # or DecisionTreeClassifier() for a single decision tree
    model.fit(X_train, y_train)
    
    # Test accuracy
    y_pred = model.predict(X_test)
    print("Model Accuracy:", accuracy_score(y_test, y_pred))

    # Save the model for later use
    joblib.dump(model, 'jaundice_model.pkl')

# Endpoint to predict jaundice risk
@app.route('/predict', methods=['POST'])
def predict():
    # Load the saved model
    model = joblib.load('jaundice_model.pkl')
    
    # Get the input data
    input_data = request.get_json()
    input_df = pd.DataFrame([input_data])  # Convert to DataFrame
    
    # Predict
    prediction = model.predict(input_df)[0]
    
    # Return prediction as JSON
    return jsonify({'jaundice_risk': prediction})

if __name__ == '__main__':
    # Train the model initially
    train_model()
    
    # Run the Flask app
    app.run(host='0.0.0.0', port=5000)
