import argparse
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def load_data(filepath: str, target_col: str = "Credit Score"):
    """Load preprocessed dataset"""
    df = pd.read_csv(filepath)
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    print(f"Dataset shape: {df.shape}")
    print(f"Features: {X.shape[1]}")
    print(f"Target distribution:\n{y.value_counts()}\n")
    
    return X, y


def train_model(X_train, X_test, y_train, y_test):
    """Train Random Forest model dengan MLflow autolog"""
    
    # Enable autolog untuk scikit-learn
    mlflow.sklearn.autolog()
    
    with mlflow.start_run(run_name="basic_random_forest"):
        # Train model dengan default parameters
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        
        return model


def main():
    parser = argparse.ArgumentParser(description="Train basic model dengan MLflow autolog")
    parser.add_argument(
        "--data",
        default="preprocessing/Credit Score Classification Dataset_preprocessing.csv",
        help="Path ke preprocessed dataset"
    )
    parser.add_argument(
        "--target",
        default="Credit Score",
        help="Nama kolom target"
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set size (default: 0.2)"
    )
    
    args = parser.parse_args()
    
    # Set tracking URI dan experiment name
    mlflow.set_tracking_uri("http://127.0.0.1:5000/")
    mlflow.set_experiment("Latihan Credit Scoring")
    
    # Load data
    X, y = load_data(args.data, args.target)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=42,
        stratify=y
    )
    
    print(f"Train set: {X_train.shape}")
    print(f"Test set: {X_test.shape}\n")
    
    # Train model
    train_model(X_train, X_test, y_train, y_test)
    
    print("\nTraining selesai!")


if __name__ == "__main__":
    main()
