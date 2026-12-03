import pandas as pd
from .load_data import load_dataset

def clean_support_calls(df: pd.DataFrame)->None:
    """INPLACE: Converts "none" str in Support Calls to 0"""
    df["Support Calls"]=df["Support Calls"].replace("none",0)


if __name__ == "__main__":
    raw = load_dataset("data/train.csv")
    clean_support_calls(raw)
    print(raw[["Support Calls"]].head())