# TODO: Customer Churn Data Cleaning and Analysis

## Data Cleaning
- [x] Load the CSV data into pandas DataFrame
- [x] Drop the 'customerID' column
- [x] Convert 'TotalCharges' to float, handle empty strings by filling with 0
- [x] Convert 'SeniorCitizen' to string (categorical)
- [x] Convert 'Churn' to integer (0 for No, 1 for Yes)
- [x] Check for any other missing values and handle if needed

## Data Analysis
- [x] Churn Distribution: Calculate % churn vs retained, check class imbalance
- [x] Contract Type vs Churn: Crosstab and visualization
- [x] Tenure vs Churn: Boxplot or histogram
- [x] Monthly Charges vs Churn: Boxplot
- [x] Payment Method vs Churn: Crosstab and visualization

## Additional Analysis
- [x] Cohort-style tenure grouping (0–12 months, 12–24, etc.)
- [x] Churn rate by tenure group
- [x] Revenue lost due to churn

## Phase 4: Machine Learning Models
- [x] Encode categorical variables
- [x] Handle missing values (TotalCharges already handled)
- [x] Create tenure groups (already done)
- [x] Scale numerical features
- [x] Train Logistic Regression (baseline)
- [x] Train Random Forest
- [x] Train XGBoost
- [x] Evaluate models using Precision, Recall, F1, ROC-AUC

## Phase 5: Deep Learning
- [x] Build ANN using Keras with specified architecture
- [x] Use Binary crossentropy, Early stopping, Class weights if imbalance
- [x] Compare performance with ML models
- [x] Updated code to use Keras Sequential model instead of MLPClassifier

## Followup
- [x] Create Jupyter notebook with cleaning and analysis code
- [x] Run the notebook to verify cleaning and analysis
- [x] Adjust based on output if needed
- [x] Extend customerchurn_analysis.py with ML and DL code
- [x] Run the extended script to verify models
