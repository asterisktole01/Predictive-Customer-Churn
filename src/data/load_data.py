from math import e

import pandas as pd
import os

def read_csv(filepath: str) -> pd.DataFrame:
    """
    Load csv to pandas DataFrame
    Return loaded dataset as pd.DataFrame
    """
    print("loading the raw data")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found in {filepath}")
    
    return pd.read_csv(filepath)
    

