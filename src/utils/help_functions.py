import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, roc_curve,accuracy_score,precision_score,recall_score


def display_metrics(y_test:pd.DataFrame,y_test_prob:pd.DataFrame,y_test_pred:pd.DataFrame)->int:
    """Displays performance metrics for a model"""
    roc_auc=roc_auc_score(y_test,y_test_prob)
    f1=f1_score(y_test,y_test_pred)
    accuracy=accuracy_score(y_test,y_test_pred)
    precision=precision_score(y_test,y_test_pred)
    recall=recall_score(y_test,y_test_pred)


    print("--- Performance Metrics ---")
    print("Roc Auc:",roc_auc)
    print("Accuracy:",accuracy)
    print("Precision:",precision)
    print("Recall:",recall)
    print("F1-Score:",f1)

    matrix=confusion_matrix(y_test,y_test_pred,normalize='all')
    cm_heat=sns.heatmap(matrix,annot=True)
    cm_heat.set_title("Confussion Matrix")
    plt.show()

    fpr,tpr,_=roc_curve(y_test,y_test_prob,)
    curve_plot=sns.lineplot(x=fpr,y=tpr)
    curve_plot.set_title("ROC Curve")
    plt.show()
    return roc_auc

def predict(pipeline:Pipeline, X_test:pd.DataFrame,features:list[str])->pd.DataFrame:
    """Returns the predictions of a model"""
    y_test_pred=pipeline.predict(X_test[features])
    return y_test_pred

def predict_prob(pipeline:Pipeline, X_test:pd.DataFrame,features:list[str])->pd.DataFrame:
    """Returns the prediction probabilities of a model"""
    y_test_prob=pipeline.predict_proba(X_test[features])
    y_test_prob=pd.DataFrame(y_test_prob)[[1]].rename({1:"Churn"},axis=1).rename_axis("CustomerID")
    return  y_test_prob

def get_weights(df:pd.DataFrame)->dict:
    """Gets the class weights of a dataframe"""
    prob_0=len(df[df["Churn"]==0])/len(df)
    prob_1=len(df[df["Churn"]==1])/len(df)
    return {0:prob_0,1:prob_1}

if __name__ == "__main__":
    pass