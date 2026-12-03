import pandas as pd
from .load_data import load_dataset

def convert_contract_len(df: pd.DataFrame)->None:
    """INPLACE: Converts Contract Length from str to int"""
    key={"Monthly":0,
         "Quarterly":1,
         "Annual":2}
    df["Contract Length"]=df["Contract Length"].replace(key).astype(int)

if __name__ == "__main__":
    raw = load_dataset("data/train.csv")
    convert_contract_len(raw)
    print(raw[["Contract Length"]].head())
