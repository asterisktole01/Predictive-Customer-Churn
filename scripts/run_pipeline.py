import pandas as pd
from src.features.build_features import get_preprocessor
from src.features.train_model import train_and_log_model

DATA_DIR = "data/processed"
MODEL_DIR = "models"
SEED = 42

def load_processed_data():
    print("Loading processed data...")
    X_train = pd.read_csv(f"{DATA_DIR}/X_train.csv")
    y_train = pd.read_csv(f"{DATA_DIR}/y_train.csv").squeeze()
    return X_train, y_train

def main():
    # 1. Load data
    X_train, y_train = load_processed_data()
    
    # 2. Identify Feature Types
    numeric_features = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = [c for c in X_train.columns if c not in numeric_features]
    
    
    # 3. Build Preprocessor 
    preprocessor = get_preprocessor(numeric_features, categorical_features)
    
    # 4. Train and save
    train_and_log_model(X_train, y_train, preprocessor, model_dir="models", seed=SEED)
    
    
if __name__ == "__main__":
    main()