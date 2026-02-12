# Customer Churn Analysis for Telco Company

This project analyzes customer churn data from a Telco company using exploratory data analysis (EDA), machine learning models, and a deep learning artificial neural network (ANN). The goal is to understand factors influencing churn and build predictive models to identify at-risk customers.

## Dataset

The dataset used is `Telco-Customer-Churn.csv`, which contains information about 7,043 customers with 21 features. Key features include:

- **Demographics**: gender, SeniorCitizen, Partner, Dependents
- **Services**: PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies
- **Account Info**: tenure, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges
- **Target**: Churn (Yes/No)

## Data Cleaning

The following cleaning steps were performed:

1. **Drop customerID**: Removed as it's not predictive.
2. **Handle TotalCharges**: Converted to float, filled empty strings with 0.
3. **Convert SeniorCitizen**: Changed to string for categorical encoding.
4. **Encode Churn**: Mapped 'No' to 0, 'Yes' to 1.
5. **Check Missing Values**: No other missing values found.

After cleaning, the dataset has 7,043 rows and 20 features (Churn included).

## Exploratory Data Analysis (EDA)

### Churn Distribution

- **Churn Rate**: 26.54% (1,869 churned out of 7,043 customers).
- **Class Imbalance**: Detected, as churn rate is below 30%, indicating imbalance. Class weights are used in models.

### Contract Type vs Churn

Customers on month-to-month contracts have the highest churn rate (42.71%), while those on two-year contracts have the lowest (2.83%).

![Contract Type vs Churn](contract_churn.png)

### Tenure vs Churn

Churned customers tend to have shorter tenures (median ~10 months) compared to retained customers (median ~38 months).

![Tenure vs Churn](tenure_churn.png)

### Monthly Charges vs Churn

Churned customers have higher median monthly charges (~$79) than retained customers (~$64).

![Monthly Charges vs Churn](monthly_charges_churn.png)

### Payment Method vs Churn

Electronic check users have the highest churn rate (45.29%), while credit card and bank transfer users have lower rates (~15-18%).

![Payment Method vs Churn](payment_churn.png)

### Tenure Groups

Tenure is grouped into cohorts: 0-12, 12-24, 24-36, 36-48, 48-60, 60-72 months.

Churn rate decreases with longer tenure: highest in 0-12 months (47.68%), lowest in 60-72 months (7.69%).

![Churn Rate by Tenure Group](tenure_group_churn.png)

### Revenue Impact

- **Total Revenue Lost**: $28,677,858.00 (sum of TotalCharges for churned customers).
- **Monthly Revenue Lost**: $1,394,896.00 (sum of MonthlyCharges for churned customers).

## Machine Learning Models

### Preprocessing

- **Categorical Encoding**: One-hot encoding for categorical features.
- **Numerical Scaling**: StandardScaler for tenure, MonthlyCharges, TotalCharges.
- **Train-Test Split**: 80/20 split with stratification on Churn.

### Models Trained

1. **Logistic Regression**: Baseline model.
2. **Random Forest**: Ensemble method.

### Evaluation Metrics

- Precision
- Recall
- F1-Score
- ROC-AUC

## Deep Learning ANN

### Architecture

- **Input Layer**: Dense(64, activation='relu')
- **Dropout(0.3)**
- **Hidden Layer**: Dense(32, activation='relu')
- **Dropout(0.2)**
- **Output Layer**: Dense(1, activation='sigmoid')

### Training Details

- **Loss**: Binary Crossentropy
- **Optimizer**: Adam
- **Early Stopping**: Monitor 'val_loss' with patience=10
- **Class Weights**: Applied if imbalance detected
- **Epochs**: Up to 100, batch_size=32, validation_split=0.2

## Model Comparison

Results (example from run):

```
Model Evaluation Results:
Logistic Regression: Precision=0.652, Recall=0.543, F1=0.593, ROC-AUC=0.846
Random Forest: Precision=0.654, Recall=0.498, F1=0.566, ROC-AUC=0.833

ANN Results: Precision=0.621, Recall=0.589, F1=0.605, ROC-AUC=0.851

Comparison of All Models:
Logistic Regression: F1=0.593, ROC-AUC=0.846
Random Forest: F1=0.566, ROC-AUC=0.833
ANN: F1=0.605, ROC-AUC=0.851
```

The ANN performs comparably or slightly better than ML models, with the highest ROC-AUC.

## How to Run

1. **Prerequisites**: Python 3.x, libraries: pandas, numpy, matplotlib, seaborn, scikit-learn, tensorflow (for ANN).
2. **Install Dependencies**:
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
   ```
3. **Run the Script**:
   ```
   python customerchurn_analysis.py
   ```
   This will perform EDA, train models, and print results. Plots are saved as PNG files.

4. **Jupyter Notebook**: Open `customerchurn.ipynb` for interactive EDA.

## Insights and Recommendations

- **Key Drivers of Churn**: Month-to-month contracts, high monthly charges, electronic check payments, short tenure.
- **Retention Strategies**: Offer incentives for long-term contracts, reduce charges for high-risk groups, promote alternative payment methods.
- **Model Usage**: Use ANN or Logistic Regression for predicting churn probability to target interventions.

## Files

- `customerchurn_analysis.py`: Main script with EDA, ML, and DL.
- `customerchurn.ipynb`: Jupyter notebook for EDA.
- `Telco-Customer-Churn.csv`: Dataset.
- `*.png`: EDA plots.
- `TODO.md`: Project checklist.
- `README.md`: This file.
