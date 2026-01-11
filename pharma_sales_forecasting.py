# ==============================================================================
#    Pharmaceutical Sales Forecasting using Machine Learning
#    ทำนายยอดขายยาในอนาคตโดยใช้ Machine Learning
# ==============================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.metrics import r2_score
import xgboost as xgb
import matplotlib.pyplot as plt
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# STEP 1: Generate Sample Data (จำลองข้อมูลยอดขายยา 6 ปี)
# ==============================================================================

def generate_pharma_data():
    """
    สร้างข้อมูลจำลองยอดขายยา 8 ชนิด ตั้งแต่ปี 2014-2019
    """
    print("=" * 60)
    print("STEP 1: Generate Sample Pharmaceutical Sales Data")
    print("=" * 60)
    
    np.random.seed(42)
    
    # สร้างวันที่ 6 ปี
    dates = pd.date_range('2014-01-01', '2019-12-31', freq='D')
    
    # รายชื่อยา 8 ชนิด
    medications = ['M01AB', 'M01AE', 'N02BA', 'N02BE', 'N05B', 'N05C', 'R03', 'R06']
    
    # สร้างข้อมูล
    data = {'datum': dates}
    
    for med in medications:
        # Base sales + seasonal pattern + trend + noise
        base = np.random.randint(50, 200)
        seasonal = 30 * np.sin(2 * np.pi * np.arange(len(dates)) / 365)
        trend = np.linspace(0, 20, len(dates))
        noise = np.random.normal(0, 15, len(dates))
        
        sales = base + seasonal + trend + noise
        sales = np.maximum(sales, 0)  # ไม่ให้ติดลบ
        data[med] = sales.astype(int)
    
    df = pd.DataFrame(data)
    
    print(f"Generated {len(df)} days of sales data")
    print(f"Medications: {medications}")
    print(f"Period: 2014-01-01 to 2019-12-31")
    
    return df, medications

# ==============================================================================
# STEP 2: Outlier Detection & Treatment using IQR
# ==============================================================================

def treat_outliers_iqr(df, medications):
    """
    จัดการ Outliers โดยใช้วิธี IQR (Interquartile Range)
    - Q1 = 25th percentile
    - Q3 = 75th percentile
    - IQR = Q3 - Q1
    - Lower bound = Q1 - 1.5 * IQR
    - Upper bound = Q3 + 1.5 * IQR
    """
    print("\n" + "=" * 60)
    print("STEP 2: Outlier Treatment using IQR Method")
    print("=" * 60)
    
    df = df.copy()
    
    for med in medications:
        # คำนวณ Q1, Q3, IQR
        Q1 = df[med].quantile(0.25)
        Q3 = df[med].quantile(0.75)
        IQR = Q3 - Q1
        
        # กำหนดขอบเขต
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # นับ outliers ก่อนจัดการ
        outliers_count = ((df[med] < lower_bound) | (df[med] > upper_bound)).sum()
        
        # แทนที่ outliers ด้วยค่าขอบเขต
        df[med] = np.where(df[med] > upper_bound, upper_bound, df[med])
        df[med] = np.where(df[med] < lower_bound, lower_bound, df[med])
        
        print(f"{med}: {outliers_count} outliers treated (bounds: {lower_bound:.1f} - {upper_bound:.1f})")
    
    return df

# ==============================================================================
# STEP 3: Feature Engineering
# ==============================================================================

def create_features(df):
    """
    สร้าง Features สำหรับ Time Series:
    - Year, Month
    - Season (Winter, Spring, Summer, Autumn)
    - Lag features
    - Cyclical features (sin/cos)
    """
    print("\n" + "=" * 60)
    print("STEP 3: Feature Engineering")
    print("=" * 60)
    
    df = df.copy()
    
    # แปลงวันที่
    df['datum'] = pd.to_datetime(df['datum'])
    df['Year'] = df['datum'].dt.year
    df['Month'] = df['datum'].dt.month
    
    # สร้าง Season
    def get_season(month):
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Autumn'
    
    df['Season'] = df['Month'].apply(get_season)
    
    print("Features created:")
    print("- Year, Month")
    print("- Season (Winter, Spring, Summer, Autumn)")
    
    return df

# ==============================================================================
# STEP 4: Visualization - Sales Analysis
# ==============================================================================

def visualize_sales(df, medications):
    """
    สร้างกราฟวิเคราะห์ยอดขาย:
    1. ยอดขายรายปี
    2. ยอดขายตามฤดู
    """
    print("\n" + "=" * 60)
    print("STEP 4: Sales Visualization")
    print("=" * 60)
    
    # 4.1 Yearly Sales
    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    axes = axes.flatten()
    
    for i, med in enumerate(medications):
        yearly = df.groupby('Year')[med].sum()
        axes[i].plot(yearly.index, yearly.values, marker='o', linewidth=2)
        axes[i].set_title(f'Yearly Sales of {med}')
        axes[i].set_xlabel('Year')
        axes[i].set_ylabel('Total Sales')
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('yearly_sales.png', dpi=150)
    print("Saved: yearly_sales.png")
    
    # 4.2 Seasonal Sales
    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    axes = axes.flatten()
    
    season_order = ['Winter', 'Spring', 'Summer', 'Autumn']
    
    for i, med in enumerate(medications):
        seasonal = df.groupby(['Year', 'Season'])[med].sum().unstack()
        seasonal = seasonal[season_order]
        seasonal.plot(kind='bar', ax=axes[i], width=0.8)
        axes[i].set_title(f'Seasonal Sales of {med}')
        axes[i].set_xlabel('Year')
        axes[i].set_ylabel('Total Sales')
        axes[i].legend(title='Season', loc='upper right')
        axes[i].tick_params(axis='x', rotation=0)
    
    plt.tight_layout()
    plt.savefig('seasonal_sales.png', dpi=150)
    print("Saved: seasonal_sales.png")
    
    plt.close('all')

# ==============================================================================
# STEP 5: Prepare Data for ML
# ==============================================================================

def prepare_ml_data(df, medication):
    """
    เตรียมข้อมูลสำหรับ ML:
    - รวมยอดขายรายวันเป็นรายเดือน
    - สร้าง Lag features
    - สร้าง Cyclical features
    - One-hot encoding สำหรับ Season
    """
    # รวมยอดขายรายเดือน
    monthly_sales = df.groupby(['Year', 'Month', 'Season'])[medication].sum().reset_index()
    
    # สร้าง Lag Features (ยอดขายเดือนก่อน)
    monthly_sales['lag_1_month'] = monthly_sales[medication].shift(1)
    monthly_sales['lag_2_month'] = monthly_sales[medication].shift(2)
    
    # สร้าง Cyclical Features (sin/cos ของเดือน)
    monthly_sales['month_sin'] = np.sin(2 * np.pi * monthly_sales['Month'] / 12)
    monthly_sales['month_cos'] = np.cos(2 * np.pi * monthly_sales['Month'] / 12)
    
    # One-Hot Encoding สำหรับ Season
    season_dummies = pd.get_dummies(monthly_sales['Season'], prefix='Season', drop_first=True)
    monthly_sales = pd.concat([monthly_sales, season_dummies], axis=1)
    
    # ลบแถวที่มีค่า NaN
    monthly_sales.dropna(inplace=True)
    
    return monthly_sales

# ==============================================================================
# STEP 6: Train Models
# ==============================================================================

def train_random_forest(X_train, X_test, y_train, y_test):
    """Train Random Forest Regressor"""
    rfr = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    rfr.fit(X_train, y_train)
    y_pred = rfr.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    return rfr, r2

def train_xgboost(X_train, X_test, y_train, y_test):
    """Train XGBoost Regressor"""
    xgbr = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    )
    xgbr.fit(X_train, y_train)
    y_pred = xgbr.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    return xgbr, r2

def train_voting_regressor(X_train, X_test, y_train, y_test):
    """Train Voting Regressor (Ensemble of XGBoost, RF, GB)"""
    reg1 = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, 
                            learning_rate=0.1, max_depth=5, random_state=42)
    reg2 = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    reg3 = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, 
                                     max_depth=5, random_state=42)
    
    ereg = VotingRegressor(estimators=[('xgb', reg1), ('rf', reg2), ('gb', reg3)])
    ereg.fit(X_train, y_train)
    y_pred = ereg.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    return ereg, r2

# ==============================================================================
# STEP 7: Main Training Pipeline
# ==============================================================================

def train_all_models(df, medications):
    """
    Train และเปรียบเทียบ 3 models สำหรับยาแต่ละชนิด
    """
    print("\n" + "=" * 60)
    print("STEP 5-6: Model Training & Evaluation")
    print("=" * 60)
    
    # สร้าง DataFrame เก็บผลลัพธ์
    results_rf = pd.DataFrame(columns=['Medication', 'R2 Score', 'Predicted Sales (Jan 2020)'])
    results_xgb = pd.DataFrame(columns=['Medication', 'R2 Score', 'Predicted Sales (Jan 2020)'])
    results_voting = pd.DataFrame(columns=['Medication', 'R2 Score', 'Predicted Sales (Jan 2020)'])
    
    for medication in medications:
        print(f"\n--- Training models for: {medication} ---")
        
        # เตรียมข้อมูล
        monthly_sales = prepare_ml_data(df, medication)
        
        # กำหนด Features และ Target
        feature_cols = ['lag_1_month', 'lag_2_month', 'month_sin', 'month_cos']
        feature_cols += [col for col in monthly_sales.columns if col.startswith('Season_')]
        
        X = monthly_sales[feature_cols]
        y = monthly_sales[medication]
        
        # แบ่งข้อมูล Train/Test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train Models
        rf_model, rf_r2 = train_random_forest(X_train, X_test, y_train, y_test)
        xgb_model, xgb_r2 = train_xgboost(X_train, X_test, y_train, y_test)
        voting_model, voting_r2 = train_voting_regressor(X_train, X_test, y_train, y_test)
        
        # พยากรณ์ยอดขายเดือน มกราคม 2020
        last_two_sales = monthly_sales.iloc[-2:][medication].values
        future_data = pd.DataFrame({
            'lag_1_month': [last_two_sales[1]],
            'lag_2_month': [last_two_sales[0]],
            'month_sin': [np.sin(2 * np.pi * 1/12)],
            'month_cos': [np.cos(2 * np.pi * 1/12)]
        })
        
        # เพิ่ม Season columns (มกราคม = Winter)
        for col in X.columns:
            if col not in future_data.columns:
                future_data[col] = 0
        future_data['Season_Winter'] = 1 if 'Season_Winter' in X.columns else 0
        future_data = future_data[X.columns]
        
        # Predict
        rf_pred = rf_model.predict(future_data)[0]
        xgb_pred = xgb_model.predict(future_data)[0]
        voting_pred = voting_model.predict(future_data)[0]
        
        # บันทึกผลลัพธ์
        results_rf.loc[len(results_rf)] = [medication, round(rf_r2, 2), round(rf_pred, 2)]
        results_xgb.loc[len(results_xgb)] = [medication, round(xgb_r2, 2), round(xgb_pred, 2)]
        results_voting.loc[len(results_voting)] = [medication, round(voting_r2, 2), round(voting_pred, 2)]
        
        print(f"  Random Forest R²: {rf_r2:.2f}")
        print(f"  XGBoost R²: {xgb_r2:.2f}")
        print(f"  Voting Regressor R²: {voting_r2:.2f}")
    
    return results_rf, results_xgb, results_voting

# ==============================================================================
# STEP 8: Display Results
# ==============================================================================

def display_results(results_rf, results_xgb, results_voting):
    """แสดงผลลัพธ์การทำนายทั้ง 3 models"""
    
    print("\n" + "=" * 60)
    print("Model Performance & Predicted Sales for January 2020")
    print("=" * 60)
    
    print("\n--- Random Forest ---")
    print(results_rf.to_string(index=False))
    
    print("\n--- XGBoost ---")
    print(results_xgb.to_string(index=False))
    
    print("\n--- Voting Regressor ---")
    print(results_voting.to_string(index=False))
    
    # สร้างกราฟเปรียบเทียบ R² Score
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(results_rf))
    width = 0.25
    
    bars1 = ax.bar(x - width, results_rf['R2 Score'], width, label='Random Forest', color='#3498db')
    bars2 = ax.bar(x, results_xgb['R2 Score'], width, label='XGBoost', color='#e74c3c')
    bars3 = ax.bar(x + width, results_voting['R2 Score'], width, label='Voting Regressor', color='#2ecc71')
    
    ax.set_xlabel('Medication')
    ax.set_ylabel('R² Score')
    ax.set_title('Model Performance Comparison by Medication')
    ax.set_xticks(x)
    ax.set_xticklabels(results_rf['Medication'])
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150)
    print("\nSaved: model_comparison.png")
    
    plt.close()

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("=" * 60)
    print("   PHARMACEUTICAL SALES FORECASTING")
    print("   Using Machine Learning")
    print("=" * 60)
    
    # Step 1: Generate/Load Data
    df, medications = generate_pharma_data()
    
    # Step 2: Treat Outliers
    df = treat_outliers_iqr(df, medications)
    
    # Step 3: Create Features
    df = create_features(df)
    
    # Step 4: Visualize Sales
    visualize_sales(df, medications)
    
    # Step 5-6: Train Models
    results_rf, results_xgb, results_voting = train_all_models(df, medications)
    
    # Step 7: Display Results
    display_results(results_rf, results_xgb, results_voting)
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"• Data: 6 years (2014-2019)")
    print(f"• Medications: {len(medications)} products")
    print(f"• Models: Random Forest, XGBoost, Voting Regressor")
    print(f"• Best performing model varies by medication")
    print("• Visualizations saved: yearly_sales.png, seasonal_sales.png, model_comparison.png")
    print("=" * 60)

if __name__ == '__main__':
    main()
