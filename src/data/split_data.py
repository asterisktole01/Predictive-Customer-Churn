import pandas as pd
from sklearn.model_selection import train_test_split
import os

def split_data_save(df: pd.DataFrame, SEED: int = 42, output_dir: str = "data/processed"):
    """Splits the data."""
    print("Splitting data..")
    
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
    