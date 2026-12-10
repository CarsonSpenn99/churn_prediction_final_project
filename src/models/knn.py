import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from ..utils.help_functions import display_metrics, predict, predict_prob

features=["Age",
          "Gender",
          "Tenure",
          "Usage Frequency",
          "Support Calls",
          "Subscription Type",
          "Contract Length",
          "Total Spend",
          "Last Interaction"]

def make_knn(X_train:pd.DataFrame,y_train:pd.DataFrame)->Pipeline:
    """Makes a knn pipeline"""
    preprocessor = make_column_transformer(
        (SimpleImputer(),["Support Calls","Last Interaction","Tenure"]),
        remainder = "passthrough"
    )
    knn=KNeighborsClassifier(n_neighbors=10)
    pipeline = make_pipeline(preprocessor,StandardScaler(),knn)
    pipeline.fit(X_train[features],y_train)
    return pipeline

def run_knn(X_train:pd.DataFrame,y_train:pd.DataFrame,X_test:pd.DataFrame,y_test:pd.DataFrame)->tuple:
    """Creates a knn model and returns performance metrics"""
    pipeline = make_knn(X_train,y_train)
    y_test_pred = predict(pipeline, X_test, features)
    y_test_prob = predict_prob(pipeline, X_test, features)
    auc=display_metrics(y_test,y_test_prob,y_test_pred)
    return pipeline, auc, features


if __name__ == "__main__":
    pass