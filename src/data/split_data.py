import pandas as pd
from .load_data import load_dataset
from sklearn.model_selection import train_test_split

def split_data(df: pd.DataFrame)->tuple:
    """Splits the dataset into train and test"""
    X=df[["Age",
              "Gender",
              "Tenure",
              "Usage Frequency",
              "Support Calls",
              "Payment Delay",
              "Subscription Type",
              "Contract Length",
              "Total Spend",
              "Last Interaction",
              "Customer Status",
              "Last Due Date",
              "Last Payment Date"]]
    y=df["Churn"]
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.3,random_state=99)
    return X_train,X_test,y_train,y_test

if __name__ == "__main__":
    raw = load_dataset("data/train.csv")
    X_train,X_test,y_train,y_test = split_data(raw)
    print("X_train Shape:",X_train.shape)
    print("X_test Shape:",X_test.shape)
    print("y_train Shape:",y_train.shape)
    print("y_test Shape:",y_test.shape)
