import pandas as pd
from sklearn.pipeline import Pipeline

def export_answers(df:pd.DataFrame,test_df:pd.DataFrame,model:Pipeline,features:list[str])->None:
    model.fit(df[features],df["Churn"])
    fin_y_test_prob_dt=model.predict_proba(test_df[features])
    fin_y_test_prob_dt=pd.DataFrame(fin_y_test_prob_dt)[[1]].rename({1:"Churn"},axis=1)
    test_df[['CustomerID']].merge(fin_y_test_prob_dt,left_index=True,right_index=True).set_index("CustomerID").to_csv("data/predictions.csv")


if __name__ == "__main__":
    pass