import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

from src.data.load_data import read_csv
from src.data.preprocess import preprocess_data
from src.data.split_data import split_data_save

RAW = "data/Telco-Customer-Churn.csv"
SEED = 42
OUT = "data/processed"

def main():
    # 1. load raw 
    df = read_csv(RAW)


    # 2. Preprocess (drop id, fix TotalCharges, etc)
    df_preprocessed = preprocess_data(df)

    # sanity checks
    assert df_preprocessed["Churn"].isna().sum() == 0, "Churn has NaNs after preprocess"
    assert set(df_preprocessed["Churn"].unique()) <= {0, 1}, "Churn not 0/1 after preprocess"

    # 3. Split Data and Save
    split_data_save(df_preprocessed, SEED,  output_dir=OUT)
    
    print(f"Successfully saved preprocess data in f{OUT} | Shape: {df_preprocessed}")

if __name__ == "__main__":
    main()
    

    
    

