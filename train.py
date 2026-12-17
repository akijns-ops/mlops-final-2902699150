
import pandas as pd
import json
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'data' / 'ai4i2020.csv'
MODEL_PATH = BASE_DIR / 'model.joblib'
METRICS_PATH = BASE_DIR / 'metrics.json'
config = {
    'n_estimators': 50,
    'max_depth': 10,
    'random_state': 42
}
def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.rename(columns={
        'Air temperature [K]': 'air_temp_k',
        'Process temperature [K]': 'process_temp_k',
        'Rotational speed [rpm]': 'rotational_speed_rpm',
        'Torque [Nm]': 'torque_nm',
        'Tool wear [min]': 'tool_wear_min'
    })
    X = df.drop([
        'UDI', 'Machine failure', 'Product ID',
        'Type', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF'
    ], axis=1)
    y = df['Machine failure']
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    return X_train, X_test, y_train, y_test
def train_model(X_train, y_train):
    model = RandomForestClassifier(**config)
    model.fit(X_train, y_train)
    return model
def main():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    joblib.dump(model, MODEL_PATH)
    metrics = {
        'accuracy': float(accuracy),
        'f1_score': float(f1)
    }
    with open(METRICS_PATH, 'w') as file:
        json.dump(metrics, file, indent=4)
    print('Accuracy:', accuracy)
    print('F1 Score:', f1)
if __name__ == '__main__':
    main()
