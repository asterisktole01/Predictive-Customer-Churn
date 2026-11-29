import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
SEED = 42

def load_raw_data(url: str) -> pd.DataFrame:
    print("Loading raw data..")
    df = pd.read_csv(url)
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean dataframe based on EDA:
    - handles missing category
    - maps target to binary
    - drop customerID
    """
    print("Cleaning data..")
    df = df.copy()
    
    # Clean TotalCharges to numeric
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].astype(str).str.strip(), errors='coerce')
    
    # Map target to binary
    df['Churn'] = df['Churn'].map({'No': 0,'Yes': 1 })
    
    # Drop identifier
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
    
    return df

def split_and_save_data(df: pd.DataFrame, output_dir: str = "data/processed"):
    """Splits the data and saves it to disk."""
    print("Splitting and saving data..")
    
    # Create directory if it doesnt exist 
    os.makedirs(output_dir, exist_ok=True)
    
    # Split feature and target
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    
    # Save to CSV
    X_train.to_csv(f"{output_dir}/X_train.csv", index=False)
    X_test.to_csv(f"{output_dir}/X_test.csv", index=False)
    y_train.to_csv(f"{output_dir}/y_train.csv", index=False)
    y_test.to_csv(f"{output_dir}/y_test.csv", index=False)
    
    print(f"Data successfully saved to {output_dir}/")
    
    

if __name__ == "__main__":
    raw_df = load_raw_data(URL)
    clean_df = clean_data(raw_df)
    split_and_save_data(clean_df)
    

    
    

