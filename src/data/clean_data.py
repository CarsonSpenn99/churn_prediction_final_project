import pandas as pd
from convert_gender import convert_gender
from clean_support_calls import clean_support_calls
from load_data import load_dataset








if __name__=="__main__":
    raw = load_dataset("data/train.csv")
    convert_gender(raw)
    clean_support_calls(raw)
    convert_subscription_type(raw)
    print(raw.head())