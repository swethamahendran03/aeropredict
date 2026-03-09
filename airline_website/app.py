from flask import Flask, render_template, request, jsonify, redirect, url_for
import joblib
import json
import os
import numpy as np
import pandas as pd
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

app = Flask(__name__)

try:
    model = joblib.load('models/delay_model.pkl')
    le_airline = joblib.load('models/le_airline.pkl')
    le_origin = joblib.load('models/le_origin.pkl')
    le_dest = joblib.load('models/le_dest.pkl')
    le_weather = joblib.load('models/le_weather.pkl')
    
    with open('models/model_info.json', 'r') as f:
        model_info = json.load(f)
    with open('models/stats.json', 'r') as f:
        stats = json.load(f)
    try:
        with open('models/feature_importance.json', 'r') as f:
            feature_importance = json.load(f)
    except:
        feature_importance = {}
    print("Models loaded successfully!")
except Exception as e:
    print(f"Warning: Models not loaded - {e}")
    model_info = {'best_model': 'Random Forest', 'accuracy': 0.919}
    stats = {}
    feature_importance = {}

def predict_delay(airline, origin, destination, scheduled_hour, day_of_week,
                  month, distance_km, weather, air_traffic_level,
                  previous_flight_delay, aircraft_age_years):
    try:
        airline_enc = le_airline.transform([airline])[0]
        origin_enc = le_origin.transform([origin])[0]
        dest_enc = le_dest.transform([destination])[0]
        weather_enc = le_weather.transform([weather])[0]
        
        feature_columns = model_info['feature_columns']
        features = pd.DataFrame([[
            airline_enc, origin_enc, dest_enc, int(scheduled_hour),
            int(day_of_week), int(month), int(distance_km), weather_enc,
            int(air_traffic_level), int(previous_flight_delay), int(aircraft_age_years)
        ]], columns=feature_columns)
        
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]
        delay_prob = float(probability[1]) * 100
        return int(prediction), round(delay_prob, 1), None
    except Exception as e:
        return None, None, str(e)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/flights')
def flights():
    return render_template('flights.html')

@app.route('/offers')
def offers():
    return render_template('offers.html')

@app.route('/predict')
def predict_page():
    return render_template('predict.html', 
                         airlines=model_info.get('airlines', []),
                         origins=model_info.get('origins', []),
                         destinations=model_info.get('destinations', []),
                         weather_types=model_info.get('weather_types', []),
                         stats=stats, model_info=model_info)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.json
        prediction, delay_prob, error = predict_delay(
            data.get('airline'), data.get('origin'), data.get('destination'),
            data.get('scheduled_hour'), data.get('day_of_week'), data.get('month'),
            data.get('distance_km'), data.get('weather'), data.get('air_traffic_level'),
            data.get('previous_flight_delay'), data.get('aircraft_age_years'))
        
        if error:
            return jsonify({'success': False, 'error': error}), 400
        
        result = {
            'success': True,
            'prediction': prediction,
            'delay_prob': delay_prob,
            'status': 'DELAYED' if prediction == 1 else 'ON TIME',
            'message': f"Flight predicted to be {'delayed' if prediction == 1 else 'on time'} with {delay_prob}% probability."
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500
    
@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')


if __name__ == '__main__':
    print("\n" + "="*60)
    print("AeroAirlines - Flight Booking Website")
    print("="*60)
    print("Starting server...")
    print("Open: http://localhost:5000")
    print("="*60 + "\n")
    app.run(debug=True, port=5000, host='0.0.0.0')

