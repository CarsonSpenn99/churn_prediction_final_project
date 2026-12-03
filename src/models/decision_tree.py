import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.tree import DecisionTreeClassifier
from .help_functions import display_metrics, predict_prob, predict, get_weights

features=["Age",
             'Gender',
             "Support Calls",
             "Tenure",
             "Usage Frequency",
             "Subscription Type",
             "Contract Length",
             "Total Spend",
             "Last Due Date",
             "Last Payment Date",
             "Last Interaction"]

def make_dt(X_train:pd.DataFrame,y_train:pd.DataFrame,df:pd.DataFrame)->Pipeline:
    decisionTree=DecisionTreeClassifier(criterion="entropy",
                                        max_depth=14,
                                        min_samples_leaf=92,
                                        min_samples_split=423,
                                        class_weight=get_weights(df),
                                        ccp_alpha=0)
    pipeline=make_pipeline(
        SimpleImputer(add_indicator=True),
        decisionTree
    )
    pipeline.fit(X_train[features],y_train)
    return pipeline

def run_dt(X_train:pd.DataFrame,y_train:pd.DataFrame,X_test:pd.DataFrame,y_test:pd.DataFrame,df:pd.DataFrame)->tuple:
    pipeline = make_dt(X_train,y_train,df)
    y_train_pred, y_test_pred = predict(pipeline, X_train, X_test, features)
    y_train_prob, y_test_prob = predict_prob(pipeline, X_train, X_test, features)
    auc=display_metrics(y_train, y_test, y_train_prob, y_test_prob, y_train_pred, y_test_pred)
    return pipeline, auc, features

if __name__ == "__main__":
    pass