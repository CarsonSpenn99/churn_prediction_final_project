import pandas as pd
from .load_data import load_dataset

def convert_date(df: pd.DataFrame)->None:
    """INPLACE Converts both dates from str to int"""
    df["Last Due Date"]=df["Last Due Date"].str.replace("-","").astype(int)
    df["Last Payment Date"]=df["Last Payment Date"].str.replace("-","").astype(int)


if __name__ == "__main__":
    raw = load_dataset("data/train.csv")
    convert_date(raw)
    print(raw[["Last Due Date","Last Payment Date"]].head())