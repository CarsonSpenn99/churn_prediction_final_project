import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, roc_curve


def display_metrics(y_train:pd.DataFrame,y_test:pd.DataFrame,y_train_prob:pd.DataFrame,y_test_prob:pd.DataFrame,y_train_pred:pd.DataFrame,y_test_pred:pd.DataFrame)->None:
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


if __name__ == "__main__":
    pass