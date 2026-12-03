from src.data.load_data import load_dataset





def main()->None:
    print("---Loading Data...")
    raw_df = load_dataset("data/train.csv")
    testing_df = load_dataset("data/test.csv")

    #Print the shape of the working and testing datasets
    print(f"Raw dataset shape;{raw_df.shape}")
    print(f"Testing dataset shape:{testing_df.shape}")

if __name__ == "__main__":
    main()