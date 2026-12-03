import pandas as pd
from .load_data import load_dataset

def convert_customer_status(df:pd.DataFrame)->None:
    """INPLACE: Converts customer status from str to int"""
    key={"active":1,
         "inactive":0}
    df["Customer Status"]=df["Customer Status"].replace(key).astype(int)


if __name__ == "__main__":
    raw = load_dataset("data/train.csv")
    convert_customer_status(raw)
    print(raw[["Customer Status"]].head())