from src.data.load_data import load_dataset
from src.data.clean_data import clean_data

def main()->None:
    print("---Loading Data...")
    raw_df = load_dataset("data/train.csv")
    testing_df = load_dataset("data/test.csv")

    #Print the shape of the working and testing datasets
    print(f"Raw dataset shape;{raw_df.shape}")
    print(f"Testing dataset shape:{testing_df.shape}")

    
    print("\n---Cleaning Data...")
    clean_data(raw_df)
    clean_data(testing_df)
    print(raw_df.info())
    print(testing_df.info())

if __name__ == "__main__":
    main()