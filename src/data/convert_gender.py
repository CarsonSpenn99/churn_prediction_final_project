import pandas as pd
from .load_data import load_dataset

def convert_gender(df: pd.DataFrame)->None:
    """INPLACE: Converts Gender column from str to int"""
    key={"Female":0,
         "Male":1}
    df["Gender"]=df["Gender"].replace(key).astype(int)


if __name__ == "__main__":
    raw = load_dataset("data/train.csv")
    convert_gender(raw)
    print(raw[["Gender"]].head())