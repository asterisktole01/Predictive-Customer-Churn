import pandas as pd

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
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