# Pharmaceutical Sales Forecasting using Machine Learning

A machine learning project to predict future pharmaceutical sales using time-series analysis and ensemble methods.

## 📌 Project Overview

This project analyzes 6 years of pharmaceutical sales data across 8 medication categories and builds ML models to forecast future sales. It demonstrates data preprocessing, feature engineering, and model comparison techniques.

> **Note:** This project uses **simulated data** for demonstration purposes.

## 🔧 Technologies Used

- **Python 3.x**
- **pandas** - Data manipulation
- **NumPy** - Numerical computing
- **scikit-learn** - Machine learning
- **XGBoost** - Gradient boosting
- **matplotlib** - Visualization
- **plotly** - Interactive charts

## 📊 Dataset

| Feature | Description |
|---------|-------------|
| Period | 2014-01-01 to 2019-12-31 (6 years) |
| Products | 8 medication categories |
| Medications | M01AB, M01AE, N02BA, N02BE, N05B, N05C, R03, R06 |

## 🔄 Pipeline

```
1. Data Collection     → Load/generate sales data
2. Outlier Treatment   → IQR method to handle outliers
3. Feature Engineering → Create time-based features
4. Visualization       → Analyze yearly & seasonal trends
5. Model Training      → Train 3 regression models
6. Evaluation          → Compare R² scores
7. Prediction          → Forecast January 2020 sales
```

## 📈 Feature Engineering

### Outlier Treatment (IQR Method)
```
Q1 = 25th percentile
Q3 = 75th percentile
IQR = Q3 - Q1
Lower bound = Q1 - 1.5 * IQR
Upper bound = Q3 + 1.5 * IQR
```

### Time-based Features
| Feature | Description |
|---------|-------------|
| `lag_1_month` | Sales from previous month |
| `lag_2_month` | Sales from 2 months ago |
| `month_sin/cos` | Cyclical encoding of month |
| `Season_*` | One-hot encoded seasons |

## 🤖 Models Implemented

### 1. Random Forest Regressor
- Ensemble of decision trees
- Good for capturing non-linear patterns

### 2. XGBoost Regressor
- Gradient boosting algorithm
- Handles missing values well

### 3. Voting Regressor (Ensemble)
- Combines XGBoost + Random Forest + Gradient Boosting
- Reduces variance through averaging

## 📊 Sample Results

| Medication | Random Forest R² | XGBoost R² | Voting R² |
|------------|------------------|------------|-----------|
| M01AB | 0.54 | 0.57 | 0.61 |
| N02BE | 0.76 | 0.79 | 0.80 |
| R06 | 0.64 | 0.65 | 0.61 |

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn xgboost matplotlib plotly
```

### 2. Run the script
```bash
python pharma_sales_forecasting.py
```

### 3. Output Files
- `yearly_sales.png` - Yearly sales trends
- `seasonal_sales.png` - Seasonal sales analysis
- `model_comparison.png` - Model performance comparison

## 📁 Project Structure

```
pharma-sales-forecasting/
├── README.md
├── requirements.txt
├── pharma_sales_forecasting.py
├── yearly_sales.png
├── seasonal_sales.png
└── model_comparison.png
```

## 💡 Key Learnings

1. **IQR Method** is effective for detecting and treating outliers in sales data
2. **Lag features** capture temporal dependencies in time-series
3. **Cyclical encoding** (sin/cos) preserves the circular nature of months
4. **Ensemble methods** (Voting Regressor) often outperform individual models
5. **Seasonal patterns** significantly impact pharmaceutical sales

## 🔮 Future Improvements

- [ ] Use real pharmaceutical sales data
- [ ] Add more features (holidays, promotions, weather)
- [ ] Implement LSTM for sequence prediction
- [ ] Add confidence intervals for predictions
- [ ] Create interactive dashboard

## 👥 Team

Group 4 - Machine Learning Course Project

## 📝 License

This project is for educational purposes only.

---

*Built as an academic project to demonstrate ML techniques for sales forecasting*
