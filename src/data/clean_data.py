import pandas as pd
from .convert_gender import convert_gender
from .clean_support_calls import clean_support_calls
from .convert_subscription_type import convert_subscription_type
from .convert_contract_len import convert_contract_len
from .convert_customer_status import convert_customer_status
from .convert_date import convert_date
from .load_data import load_dataset


def clean_data(df:pd.DataFrame)->None:
    """INPLACE: Cleans data calling all data cleaning functions"""
    convert_gender(df)
    clean_support_calls(df)
    convert_subscription_type(df)
    convert_contract_len(df)
    convert_customer_status(df)
    convert_date(df)




if __name__=="__main__":
    raw = load_dataset("data/train.csv")
    clean_data(raw)
    print(raw.info())