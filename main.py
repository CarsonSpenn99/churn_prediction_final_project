from src.data.load_data import load_dataset
from src.data.clean_data import clean_data
from src.data.split_data import split_data
from src.visualization.eda import plot_eda
from src.models.knn import run_knn
from src.models.decision_tree import run_dt
from src.models.dummy import run_dummy

def main()->None:
    print("---Loading Data...")
    raw_df = load_dataset("data/raw/train.csv")
    testing_df = load_dataset("data/raw/test.csv")

    #Print the shape of the raw and testing datasets
    print(f"Raw dataset shape;{raw_df.shape}")
    print(f"Testing dataset shape:{testing_df.shape}")

    #Cleans the data
    print("\n---Cleaning Data...")
    clean_data(raw_df)
    clean_data(testing_df)
    raw_df.info()
    print()
    testing_df.info()

    #Plots and EDA of the data using rww df
    print("\n---Plotting EDA...")
    #plot_eda(raw_df)

    #Splits the data into train and test dfs
    print("\n---Split Data...")
    X_train,X_test,y_train,y_test=split_data(raw_df)
    print("X_train Shape:",X_train.shape)
    print("X_test Shape:",X_test.shape)
    print("y_train Shape:",y_train.shape)
    print("y_test Shape:",y_test.shape)

    #Runs Dummy model and displays metrics
    print("\n---Fitting data to Dummy Model...")
    knn_model,knn_auc,knn_features=run_dummy(X_train,y_train,X_test,y_test)

    #Runs KNN model and displays metrics
    print("\n---Fitting data to KNN Model...")
    knn_model,knn_auc,knn_features=run_knn(X_train,y_train,X_test,y_test)

    #Runs Decision Tree model and displays metrics
    print("\n---Fittind data to Decision Tree Model...")
    dt_model,dt_auc,dt_features=run_dt(X_train,y_train,X_test,y_test,raw_df)

    #Exports the best model
    best_model = dt_model if dt_auc>knn_auc else knn_model
    best_features = dt_features if dt_auc>knn_auc else knn_features

    
if __name__ == "__main__":
    main()