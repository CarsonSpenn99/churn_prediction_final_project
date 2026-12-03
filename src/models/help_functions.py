import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, roc_curve


def display_metrics(y_train:pd.DataFrame,y_test:pd.DataFrame,y_train_prob:pd.DataFrame,y_test_prob:pd.DataFrame,y_train_pred:pd.DataFrame,y_test_pred:pd.DataFrame)->int:
    train_roc_auc=roc_auc_score(y_train,y_train_prob)
    test_roc_auc=roc_auc_score(y_test,y_test_prob)
    train_f1=f1_score(y_train,y_train_pred)
    test_f1=f1_score(y_test,y_test_pred)
    
    print("\n--- Performance Metrics ---")
    print("Train Roc Auc:",train_roc_auc)
    print("Test Roc Auc:",test_roc_auc)
    print("Train F1-Score:",train_f1)
    print("Test F1-Score:",test_f1)

    matrix=confusion_matrix(y_test,y_test_pred,normalize='all')
    cm_heat=sns.heatmap(matrix,annot=True)
    cm_heat.set_title("Confussion Matrix")
    plt.show()

    fpr,tpr,_=roc_curve(y_test,y_test_prob,)
    curve_plot=sns.lineplot(x=fpr,y=tpr)
    curve_plot.set_title("ROC Curve")
    plt.show()
    return test_roc_auc

def predict(pipeline:Pipeline, X_train:pd.DataFrame,X_test:pd.DataFrame,features:list[str])->tuple:
    y_train_pred=pipeline.predict(X_train[features])
    y_test_pred=pipeline.predict(X_test[features])
    return y_train_pred, y_test_pred

def predict_prob(pipeline:Pipeline, X_train:pd.DataFrame, X_test:pd.DataFrame,features:list[str])->tuple:
    y_train_prob=pipeline.predict_proba(X_train[features])
    y_test_prob=pipeline.predict_proba(X_test[features])
    y_test_prob=pd.DataFrame(y_test_prob)[[1]].rename({1:"Churn"},axis=1).rename_axis("CustomerID")
    y_train_prob=pd.DataFrame(y_train_prob)[[1]].rename({1:"Churn"},axis=1).rename_axis("CustomerID")
    return y_train_prob, y_test_prob

def get_weights(df:pd.DataFrame)->dict:
    prob_0=len(df[df["Churn"]==0])/len(df)
    prob_1=len(df[df["Churn"]==1])/len(df)
    return {0:prob_0,1:prob_1}

if __name__ == "__main__":
    pass