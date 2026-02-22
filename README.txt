Customer Churn Prediction

Problem Statement
Customer churn significantly impacts revenue in subscription-based businesses. This project builds a predictive model to classify whether a customer will churn based on demographic, service, and account-related features.

Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

Approach
1. Data Cleaning: Converted 'Total Charges' to numeric and removed missing values.
2. Feature Engineering: Applied one-hot encoding and feature scaling using StandardScaler.
3. Model Development: Implemented Logistic Regression (with class balancing) and Random Forest Classifier.
4. Model Evaluation: Used Accuracy, Precision, Recall, ROC-AUC Score, and Confusion Matrix.
5. Model Persistence: Saved trained models and scaler using joblib.

Results
- ~80% Accuracy
- ~0.84 ROC-AUC Score
- Identified significant churn predictors via coefficients and feature importance.

Project Structure
customer_churn_prediction/
├── data/
├── models/
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
    ├── newchurn.py
├── main.py
├── requirements.txt
└── README.md

How To Run
1. Clone the repository.
2. Install dependencies using: pip install -r requirements.txt
3. Run the project using: python main.py

Key Learnings
- Proper preprocessing and encoding
- Handling class imbalance
- Model comparison using ROC-AUC
- Structured ML project design

Future Improvements
- Cross-validation
- Hyperparameter tuning
- Streamlit deployment
- Model explainability (SHAP)

