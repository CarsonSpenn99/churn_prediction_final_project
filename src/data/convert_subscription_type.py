import pandas as pd
from .load_data import load_dataset


def convert_subscription_type(df: pd.DataFrame)->None:
    """INPLACE: Converts subscription type from str to int"""
    key={"Basic":0,
         "Standard":1,
         "Premium":2}
    df["Subscription Type"]=df["Subscription Type"].replace(key).astype(int)


if __name__ == "__main__":
    raw = load_dataset("data/train.csv")
    convert_subscription_type(raw)
    print(raw[["Subscription Type"]].head())