# Simple Sales Forecasting Project

A simple sales forecasting project with clean structure.

## Project Structure
```
Sales-forecasting/
├── data/
│   ├── train.csv
│   └── daily_sales.csv
├── notebooks/
│   ├── explore.ipynb
│   ├── preprocess.ipynb
│   ├── train.ipynb
│   └── evaluate.ipynb
├── src/
│   ├── process.py
│   ├── models.py
│   ├── pipeline.py
│   └── api.py
├── models/
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## File Contents

### requirements.txt
```txt
pandas
numpy
scikit-learn
matplotlib
seaborn
jupyter
fastapi
uvicorn
joblib
```

### src/process.py
```python
import pandas as pd
import numpy as np

def load_data():
    """Load the training data"""
    df = pd.read_csv('data/train.csv')
    df['date'] = pd.to_datetime(df['date'])
    return df

def create_daily_sales(df):
    """Convert to daily sales totals"""
    daily = df.groupby('date')['sales'].sum().reset_index()
    daily.columns = ['date', 'total_sales']
    return daily.sort_values('date')

def add_features(df):
    """Add simple features for prediction"""
    df = df.copy()
    
    # Time features
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['dayofweek'] = df['date'].dt.dayofweek
    df['is_weekend'] = (df['date'].dt.dayofweek >= 5).astype(int)
    
    # Lag features
    df['sales_yesterday'] = df['total_sales'].shift(1)
    df['sales_last_week'] = df['total_sales'].shift(7)
    
    # Moving averages
    df['sales_avg_7d'] = df['total_sales'].rolling(7).mean()
    df['sales_avg_30d'] = df['total_sales'].rolling(30).mean()
    
    return df

def get_features():
    """Return list of feature columns"""
    return ['year', 'month', 'day', 'dayofweek', 'is_weekend', 
            'sales_yesterday', 'sales_last_week', 'sales_avg_7d', 'sales_avg_30d']

def save_daily_sales(df):
    """Save processed daily sales"""
    df.to_csv('data/daily_sales.csv', index=False)
    print("Saved daily_sales.csv")
```

### src/models.py
```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import joblib

class SalesModel:
    def __init__(self):
        self.models = {
            'linear': LinearRegression(),
            'forest': RandomForestRegressor(n_estimators=50, random_state=42)
        }
        self.best_model = None
        self.best_name = None
    
    def train(self, X_train, y_train, X_test, y_test):
        """Train models and pick the best one"""
        results = {}
        
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            pred = np.maximum(pred, 0)  # No negative sales
            
            mae = mean_absolute_error(y_test, pred)
            results[name] = mae
            
            print(f"{name}: MAE = ${mae:,.0f}")
        
        # Pick best model
        self.best_name = min(results, key=results.get)
        self.best_model = self.models[self.best_name]
        
        print(f"Best model: {self.best_name}")
        return results
    
    def predict(self, X):
        """Make predictions"""
        pred = self.best_model.predict(X)
        return np.maximum(pred, 0)
    
    def save(self):
        """Save the best model"""
        joblib.dump(self.best_model, 'models/best_model.pkl')
        print("Model saved!")
```

### src/pipeline.py
```python
import pandas as pd
from src.process import *
from src.models import SalesModel

def run_pipeline():
    """Main forecasting pipeline"""
    print("=== Sales Forecasting Pipeline ===\n")
    
    # 1. Load and process data
    print("1. Loading data...")
    df = load_data()
    daily_sales = create_daily_sales(df)
    
    print(f"   Data: {len(daily_sales)} days")
    print(f"   Range: {daily_sales['date'].min()} to {daily_sales['date'].max()}")
    print(f"   Avg daily sales: ${daily_sales['total_sales'].mean():,.0f}")
    
    # 2. Create features
    print("\n2. Creating features...")
    df_features = add_features(daily_sales)
    save_daily_sales(df_features)
    
    # 3. Prepare training data
    print("\n3. Preparing training data...")
    feature_cols = get_features()
    
    # Remove rows with missing data
    df_clean = df_features.dropna()
    
    # Split: last 30 days for testing
    split_date = df_clean['date'].max() - pd.DateOffset(days=30)
    train_data = df_clean[df_clean['date'] < split_date]
    test_data = df_clean[df_clean['date'] >= split_date]
    
    X_train = train_data[feature_cols]
    y_train = train_data['total_sales']
    X_test = test_data[feature_cols]
    y_test = test_data['total_sales']
    
    print(f"   Train: {len(X_train)} days")
    print(f"   Test: {len(X_test)} days")
    
    # 4. Train models
    print("\n4. Training models...")
    model = SalesModel()
    results = model.train(X_train, y_train, X_test, y_test)
    
    # 5. Save model
    print("\n5. Saving model...")
    model.save()
    
    # 6. Make future predictions
    print("\n6. Making future predictions...")
    last_row = df_clean.iloc[-1].copy()
    predictions = []
    
    for i in range(7):  # Next 7 days
        next_date = last_row['date'] + pd.DateOffset(days=1)
        
        # Update features
        last_row['date'] = next_date
        last_row['year'] = next_date.year
        last_row['month'] = next_date.month
        last_row['day'] = next_date.day
        last_row['dayofweek'] = next_date.dayofweek
        last_row['is_weekend'] = 1 if next_date.dayofweek >= 5 else 0
        
        # Predict
        X_pred = last_row[feature_cols].values.reshape(1, -1)
        pred = model.predict(X_pred)[0]
        
        predictions.append({
            'date': next_date,
            'predicted_sales': pred
        })
        
        # Update for next iteration
        last_row['sales_yesterday'] = pred
    
    # Show predictions
    print("\nNext 7 days forecast:")
    for pred in predictions:
        date_str = pred['date'].strftime('%Y-%m-%d %A')
        sales = pred['predicted_sales']
        print(f"   {date_str}: ${sales:,.0f}")
    
    print("\n=== Pipeline Complete! ===")

if __name__ == "__main__":
    run_pipeline()
```

### src/api.py
```python
from fastapi import FastAPI
import pandas as pd
import joblib
import numpy as np

app = FastAPI(title="Sales Forecasting API")

# Load model on startup
model = None

@app.on_event("startup")
def load_model():
    global model
    try:
        model = joblib.load('models/best_model.pkl')
        print("Model loaded successfully!")
    except:
        print("No model found. Train the model first.")

@app.get("/")
def home():
    return {"message": "Sales Forecasting API", "status": "running"}

@app.get("/predict")
def predict_sales(
    year: int = 2023,
    month: int = 9,
    day: int = 15,
    dayofweek: int = 4,
    is_weekend: int = 0,
    sales_yesterday: float = 50000,
    sales_last_week: float = 48000,
    sales_avg_7d: float = 49000,
    sales_avg_30d: float = 47000
):
    """Predict sales for given features"""
    if model is None:
        return {"error": "Model not loaded"}
    
    # Create feature array
    features = np.array([[year, month, day, dayofweek, is_weekend, 
                         sales_yesterday, sales_last_week, sales_avg_7d, sales_avg_30d]])
    
    # Make prediction
    prediction = model.predict(features)[0]
    prediction = max(prediction, 0)  # No negative sales
    
    return {
        "predicted_sales": round(prediction, 2),
        "date_info": f"{year}-{month:02d}-{day:02d}",
        "is_weekend": bool(is_weekend)
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}
```

### notebooks/explore.ipynb
```python
# Cell 1: Load and explore data
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('../data/train.csv')
df['date'] = pd.to_datetime(df['date'])

print(f"Data shape: {df.shape}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"Columns: {df.columns.tolist()}")

# Cell 2: Daily sales analysis
daily_sales = df.groupby('date')['sales'].sum().reset_index()
daily_sales.columns = ['date', 'total_sales']

print(f"Daily sales stats:")
print(daily_sales['total_sales'].describe())

# Cell 3: Visualizations
plt.figure(figsize=(15, 10))

# Time series plot
plt.subplot(2, 2, 1)
plt.plot(daily_sales['date'], daily_sales['total_sales'])
plt.title('Daily Sales Over Time')
plt.xlabel('Date')
plt.ylabel('Total Sales')
plt.xticks(rotation=45)

# Distribution
plt.subplot(2, 2, 2)
plt.hist(daily_sales['total_sales'], bins=30)
plt.title('Sales Distribution')
plt.xlabel('Daily Sales')
plt.ylabel('Frequency')

# Day of week pattern
daily_sales['dayofweek'] = daily_sales['date'].dt.dayofweek
weekly_pattern = daily_sales.groupby('dayofweek')['total_sales'].mean()

plt.subplot(2, 2, 3)
plt.bar(range(7), weekly_pattern)
plt.title('Average Sales by Day of Week')
plt.xlabel('Day (0=Monday)')
plt.ylabel('Average Sales')
plt.xticks(range(7), ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])

# Monthly pattern
daily_sales['month'] = daily_sales['date'].dt.month
monthly_pattern = daily_sales.groupby('month')['total_sales'].mean()

plt.subplot(2, 2, 4)
plt.bar(monthly_pattern.index, monthly_pattern.values)
plt.title('Average Sales by Month')
plt.xlabel('Month')
plt.ylabel('Average Sales')

plt.tight_layout()
plt.show()

# Save daily sales
daily_sales.to_csv('../data/daily_sales.csv', index=False)
print("Saved daily_sales.csv")
```

### notebooks/preprocess.ipynb
```python
# Cell 1: Load daily sales data
import pandas as pd
import numpy as np
from datetime import datetime

df = pd.read_csv('../data/daily_sales.csv')
df['date'] = pd.to_datetime(df['date'])

print(f"Shape: {df.shape}")
print(df.head())

# Cell 2: Add time features
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['day'] = df['date'].dt.day
df['dayofweek'] = df['date'].dt.dayofweek
df['is_weekend'] = (df['date'].dt.dayofweek >= 5).astype(int)

print("Added time features")

# Cell 3: Add lag features
df = df.sort_values('date')
df['sales_yesterday'] = df['total_sales'].shift(1)
df['sales_last_week'] = df['total_sales'].shift(7)

print("Added lag features")

# Cell 4: Add moving averages
df['sales_avg_7d'] = df['total_sales'].rolling(7).mean()
df['sales_avg_30d'] = df['total_sales'].rolling(30).mean()

print("Added moving averages")

# Cell 5: Check for missing values
print("Missing values:")
print(df.isnull().sum())

# Cell 6: Save processed data
df.to_csv('../data/daily_sales.csv', index=False)
print("Saved processed data")
print(f"Final shape: {df.shape}")
```

### notebooks/train.ipynb
```python
# Cell 1: Load processed data
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

df = pd.read_csv('../data/daily_sales.csv')
df['date'] = pd.to_datetime(df['date'])

print(f"Data shape: {df.shape}")

# Cell 2: Prepare features
feature_cols = ['year', 'month', 'day', 'dayofweek', 'is_weekend', 
                'sales_yesterday', 'sales_last_week', 'sales_avg_7d', 'sales_avg_30d']

# Remove missing values
df_clean = df.dropna()
print(f"Clean data shape: {df_clean.shape}")

# Cell 3: Train/test split
split_date = df_clean['date'].max() - pd.DateOffset(days=30)
train_data = df_clean[df_clean['date'] < split_date]
test_data = df_clean[df_clean['date'] >= split_date]

X_train = train_data[feature_cols]
y_train = train_data['total_sales']
X_test = test_data[feature_cols]
y_test = test_data['total_sales']

print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# Cell 4: Train models
models = {
    'Linear': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=50, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    pred = np.maximum(pred, 0)
    
    mae = mean_absolute_error(y_test, pred)
    results[name] = mae
    
    print(f"{name} MAE: ${mae:,.0f}")

# Cell 5: Pick best model and save
best_model_name = min(results, key=results.get)
best_model = models[best_model_name]

import joblib
joblib.dump(best_model, '../models/best_model.pkl')

print(f"Best model: {best_model_name}")
print("Model saved!")
```

### notebooks/evaluate.ipynb
```python
# Cell 1: Load model and data
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

model = joblib.load('../models/best_model.pkl')
df = pd.read_csv('../data/daily_sales.csv')
df['date'] = pd.to_datetime(df['date'])

print("Model and data loaded")

# Cell 2: Prepare test data
feature_cols = ['year', 'month', 'day', 'dayofweek', 'is_weekend', 
                'sales_yesterday', 'sales_last_week', 'sales_avg_7d', 'sales_avg_30d']

df_clean = df.dropna()
split_date = df_clean['date'].max() - pd.DateOffset(days=30)
test_data = df_clean[df_clean['date'] >= split_date]

X_test = test_data[feature_cols]
y_test = test_data['total_sales']
y_pred = model.predict(X_test)
y_pred = np.maximum(y_pred, 0)

# Cell 3: Calculate metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"MAE: ${mae:,.0f}")
print(f"RMSE: ${rmse:,.0f}")
print(f"R²: {r2:.3f}")

# Cell 4: Visualizations
plt.figure(figsize=(15, 5))

# Time series comparison
plt.subplot(1, 2, 1)
plt.plot(test_data['date'], y_test, label='Actual', marker='o')
plt.plot(test_data['date'], y_pred, label='Predicted', marker='s')
plt.title('Actual vs Predicted Sales')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.legend()
plt.xticks(rotation=45)

# Scatter plot
plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Sales')
plt.ylabel('Predicted Sales')
plt.title('Scatter Plot')

plt.tight_layout()
plt.show()

# Cell 5: Feature importance (if Random Forest)
try:
    importance = model.feature_importances_
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    print("Feature Importance:")
    print(feature_importance)
    
    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance['feature'], feature_importance['importance'])
    plt.title('Feature Importance')
    plt.xlabel('Importance')
    plt.show()
except:
    print("Feature importance not available for this model")
```

### Dockerfile
```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy all files
COPY . .

# Create models directory
RUN mkdir -p models

# Run pipeline by default
CMD ["python", "src/pipeline.py"]
```

### README.md

## Simple Sales Forecasting

A clean, simple sales forecasting project.

### Quick Start

1. **Install requirements:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Add your data:**
   - Put `train.csv` in `data/` folder
   - Should have columns: `date`, `sales`

3. **Run pipeline:**
   ```bash
   python src/pipeline.py
   ```

4. **Explore with notebooks:**
   ```bash
   jupyter notebook notebooks/
   ```

5. **Start API:**
   ```bash
   uvicorn src.api:app --reload
   ```

### What it does:

1. **Loads** train.csv
2. **Creates** daily_sales.csv
3. **Adds** time and lag features  
4. **Trains** Linear and Random Forest models
5. **Picks** best model based on MAE
6. **Predicts** next 7 days
7. **Saves** model and provides API

### Files created:
- `data/daily_sales.csv` - Processed daily sales with features
- `models/best_model.pkl` - Trained model

### API endpoints:
- `GET /` - API info
- `GET /predict` - Make predictions
- `GET /health` - Health check

Simple and effective! 📈