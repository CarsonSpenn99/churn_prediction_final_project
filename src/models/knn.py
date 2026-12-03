import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.compose import make_column_transformer, ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from .display_metrics import display_metrics

features=["Age",
          "Gender",
          "Tenure",
          "Usage Frequency",
          "Support Calls",
          "Subscription Type",
          "Contract Length",
          "Total Spend",
          "Last Interaction"]

def make_knn(X_train:pd.DataFrame,y_train:pd.DataFrame)->ColumnTransformer:
    preprocessor = make_column_transformer(
        (SimpleImputer(),["Support Calls","Last Interaction","Tenure"]),
        remainder = "passthrough"
    )
    knn=KNeighborsClassifier(n_neighbors=10)
    pipeline = make_pipeline(preprocessor,StandardScaler(),knn)
    pipeline.fit(X_train[features],y_train)
    return pipeline

def predict_knn(pipeline:Pipeline, X_train:pd.DataFrame,X_test:pd.DataFrame)->tuple:
    y_train_pred=pipeline.predict(X_train[features])
    y_test_pred=pipeline.predict(X_test[features])
    return y_train_pred, y_test_pred

def predict_prob_knn(pipeline:Pipeline, X_train:pd.DataFrame, X_test:pd.DataFrame)->tuple:
    y_train_prob=pipeline.predict_proba(X_train[features])
    y_test_prob=pipeline.predict_proba(X_test[features])
    y_test_prob=pd.DataFrame(y_test_prob)[[1]].rename({1:"Churn"},axis=1).rename_axis("CustomerID")
    y_train_prob=pd.DataFrame(y_train_prob)[[1]].rename({1:"Churn"},axis=1).rename_axis("CustomerID")
    return y_test_prob, y_train_prob



def run_knn(X_train:pd.DataFrame,y_train:pd.DataFrame,X_test:pd.DataFrame,y_test:pd.DataFrame)->None:
    pipeline = make_knn(X_train,y_train)
    y_train_pred, y_test_pred = predict_knn(pipeline,X_train,X_test)
    y_test_prob, y_train_prob = predict_prob_knn(pipeline, X_train, X_test)
    display_metrics(y_train,y_test,y_train_prob,y_test_prob,y_train_pred,y_test_pred)


if __name__ == "__main__":
    pass