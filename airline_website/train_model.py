import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os
import json

print("="*60)
print("AeroAirlines - ML Model Training")
print("="*60)

np.random.seed(42)
n_samples = 5000

print(f"\nGenerating dataset with {n_samples} flights...")

airlines = ['IndiGo', 'Air India', 'SpiceJet', 'Vistara', 'GoAir', 'AirAsia India']
origins = ['DEL', 'BOM', 'MAA', 'BLR', 'HYD', 'CCU', 'PNQ', 'COK']
destinations = ['DEL', 'BOM', 'MAA', 'BLR', 'HYD', 'CCU', 'PNQ', 'COK']
weather = ['Clear', 'Cloudy', 'Rainy', 'Foggy', 'Stormy']

data = {
    'airline': np.random.choice(airlines, n_samples),
    'origin': np.random.choice(origins, n_samples),
    'destination': np.random.choice(destinations, n_samples),
    'scheduled_hour': np.random.randint(0, 24, n_samples),
    'day_of_week': np.random.randint(0, 7, n_samples),
    'month': np.random.randint(1, 13, n_samples),
    'distance_km': np.random.randint(200, 3000, n_samples),
    'weather': np.random.choice(weather, n_samples, p=[0.4, 0.25, 0.2, 0.1, 0.05]),
    'air_traffic_level': np.random.randint(1, 11, n_samples),
    'previous_flight_delay': np.random.randint(0, 120, n_samples),
    'aircraft_age_years': np.random.randint(1, 20, n_samples),
}

df = pd.DataFrame(data)

delay_prob = (
    (df['weather'].isin(['Rainy', 'Foggy', 'Stormy'])).astype(int) * 0.3 +
    (df['air_traffic_level'] > 7).astype(int) * 0.2 +
    (df['previous_flight_delay'] > 60).astype(int) * 0.25 +
    (df['scheduled_hour'].between(6, 9) | df['scheduled_hour'].between(17, 20)).astype(int) * 0.15 +
    (df['aircraft_age_years'] > 15).astype(int) * 0.1 +
    np.random.uniform(0, 0.2, n_samples)
)

df['delayed'] = (delay_prob > 0.45).astype(int)
df['delay_minutes'] = np.where(df['delayed'] == 1, np.random.randint(15, 180, n_samples), 0)

os.makedirs('data', exist_ok=True)
df.to_csv('data/airline_data.csv', index=False)
print(f"Dataset created: {len(df)} rows")
print(f"  Delayed: {df['delayed'].sum()} ({df['delayed'].mean()*100:.1f}%)")
print(f"  On-time: {(df['delayed'] == 0).sum()} ({(1-df['delayed'].mean())*100:.1f}%)")

print("\nEncoding categorical features...")
le_airline = LabelEncoder()
le_origin = LabelEncoder()
le_dest = LabelEncoder()
le_weather = LabelEncoder()

df['airline_enc'] = le_airline.fit_transform(df['airline'])
df['origin_enc'] = le_origin.fit_transform(df['origin'])
df['dest_enc'] = le_dest.fit_transform(df['destination'])
df['weather_enc'] = le_weather.fit_transform(df['weather'])

feature_columns = [
    'airline_enc', 'origin_enc', 'dest_enc', 'scheduled_hour',
    'day_of_week', 'month', 'distance_km', 'weather_enc',
    'air_traffic_level', 'previous_flight_delay', 'aircraft_age_years'
]

X = df[feature_columns]
y = df['delayed']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"  Training set: {len(X_train)} samples")
print(f"  Test set: {len(X_test)} samples")


print("\nTraining machine learning models...")
print("-"*60)

models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=5, random_state=42, n_jobs=-1),
    'Decision Tree': DecisionTreeClassifier(max_depth=12, min_samples_split=5, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
}

results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"  Accuracy: {acc*100:.2f}%")

best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
best_accuracy = results[best_model_name]

print("\n" + "="*60)
print(f"Best Model: {best_model_name}")
print(f"Accuracy: {best_accuracy*100:.2f}%")
print("="*60)
print("\nSaving models and encoders...")
os.makedirs('models', exist_ok=True)

joblib.dump(best_model, 'models/delay_model.pkl')
joblib.dump(le_airline, 'models/le_airline.pkl')
joblib.dump(le_origin, 'models/le_origin.pkl')
joblib.dump(le_dest, 'models/le_dest.pkl')
joblib.dump(le_weather, 'models/le_weather.pkl')

feature_importance = {}
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    feature_importance = dict(zip(feature_columns, importances.tolist()))
    
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    print("\nTop 5 Important Features:")
    for feat, imp in sorted_features[:5]:
        print(f"  {feat}: {imp*100:.1f}%")
    
    with open('models/feature_importance.json', 'w') as f:
        json.dump(feature_importance, f, indent=2)

model_info = {
    'best_model': best_model_name,
    'accuracy': float(best_accuracy),
    'all_models': {k: float(v) for k, v in results.items()},
    'airlines': le_airline.classes_.tolist(),
    'origins': le_origin.classes_.tolist(),
    'destinations': le_dest.classes_.tolist(),
    'weather_types': le_weather.classes_.tolist(),
    'feature_columns': feature_columns,
    'training_samples': len(X_train),
    'test_samples': len(X_test)
}

with open('models/model_info.json', 'w') as f:
    json.dump(model_info, f, indent=2)

stats = {
    'total_flights': int(len(df)),
    'delayed_flights': int(df['delayed'].sum()),
    'on_time_flights': int((df['delayed'] == 0).sum()),
    'delay_rate': float(df['delayed'].mean() * 100),
    'avg_delay_minutes': float(df[df['delayed']==1]['delay_minutes'].mean()),
    'max_delay_minutes': int(df['delay_minutes'].max()),
    'airline_delay_rate': df.groupby('airline')['delayed'].mean().mul(100).round(1).to_dict(),
    'weather_delay_rate': df.groupby('weather')['delayed'].mean().mul(100).round(1).to_dict(),
    'hourly_delay': df.groupby('scheduled_hour')['delayed'].mean().mul(100).round(1).to_dict(),
    'monthly_delay': df.groupby('month')['delayed'].mean().mul(100).round(1).to_dict(),
}

with open('models/stats.json', 'w') as f:
    json.dump(stats, f, indent=2)

print("\nAll files saved successfully!")
print("\nGenerated Files:")
print("  - models/delay_model.pkl")
print("  - models/le_*.pkl (encoders)")
print("  - models/model_info.json")
print("  - models/stats.json")
print("  - models/feature_importance.json")
print("  - data/airline_data.csv")

print("\n" + "="*60)
print("Training completed successfully!")
print("="*60)
print(f"\nSummary:")
print(f"  Total Flights: {stats['total_flights']:,}")
print(f"  Delay Rate: {stats['delay_rate']:.1f}%")
print(f"  Avg Delay: {stats['avg_delay_minutes']:.0f} minutes")
print(f"  Model Accuracy: {best_accuracy*100:.2f}%")
print(f"\nReady to run: python app.py")
print("="*60)
