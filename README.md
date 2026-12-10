# Churn Prediction Final Project
By: Carson Spenn
This project was created to predict whether or not customers will churn based on past behavior. 

To run this project simply run the main function.
If you want to run it on your own datasets with a similar structure add your datasets to the `data/raw/` folder. 
Then, change the filenames in line 11 and 12 of main.py to the name of your new files (test and train, respectively).

Things to note:
- `clean_data` cleans the dataframe in place and calls all the functions in all the files in `src/data/`
- All functions beginning with `run_` call `display_metrics`, `predict`, and `predict_prob` from help_functions.py in `src/utils/`
- All functions beginning with `make_` are also called in their corresponding `run_` function
- New data must be in comma-separated files for `load_dataset` to work
- New data must also have the same structure as the default datasets found in the `data/raw/` folder
- Running main will export a clean.csv file to `data/processed/` to prevent an unintentional overwrite rename the destination in lines 25 and 26 
