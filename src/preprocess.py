import pandas as pd
from IPython.utils import data


def load_and_preprocess(path):
    df = pd.read_csv("data/telco churn.csv")

    # Clean
    df['Total Charges'] = pd.to_numeric(df['Total Charges'], errors='coerce')
    df = df.dropna()

    y = df["Churn Value"]
    X = df.drop("Churn Value", axis=1)

    # One-hot encoding
    X = pd.get_dummies(X, drop_first=True)

    return X, y