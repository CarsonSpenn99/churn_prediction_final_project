import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.impute import SimpleImputer
from ..utils.help_functions import predict, predict_prob, display_metrics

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

def make_dummy(X_train:pd.DataFrame,y_train:pd.DataFrame)->Pipeline:
    """Creates a dummy model pipeline"""
    dummy=DummyClassifier()
    pipeline=make_pipeline(
            SimpleImputer(add_indicator=True),
            dummy
        )
    pipeline.fit(X_train[features],y_train)
    return pipeline

def run_dummy(X_train:pd.DataFrame,y_train:pd.DataFrame,X_test:pd.DataFrame,y_test:pd.DataFrame)->tuple:
    """Runs dummy model and returns results"""
    pipeline = make_dummy(X_train,y_train)
    y_test_pred = predict(pipeline, X_test, features)
    y_test_prob = predict_prob(pipeline, X_test, features)
    auc=display_metrics(y_test, y_test_prob, y_test_pred)
    return pipeline, auc, features

if __name__ == "__main__":
    pass