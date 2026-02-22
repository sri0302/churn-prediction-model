from src.preprocess import load_and_preprocess
from src.training import train_model
from src.evaluation import evaluate_model

def main():
    X, y = load_and_preprocess("data/telco churn.csv")
    model, scaler, X_test, y_test = train_model(X, y)
    evaluate_model(model, X_test, y_test)

if __name__ == "__main__":
    main()