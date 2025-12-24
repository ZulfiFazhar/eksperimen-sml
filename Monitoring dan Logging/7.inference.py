import argparse
import requests
import json
import pandas as pd
import time
from tabulate import tabulate


def load_data(filepath: str, n_samples: int = 5):
    """Load preprocessed dataset"""
    df = pd.read_csv(filepath)
    
    # Ambil sample random
    sample_df = df.sample(n=n_samples, random_state=42)
    
    X = sample_df.drop(columns=["Credit Score"])
    y_true = sample_df["Credit Score"].tolist()
    
    return X, y_true, sample_df


def make_prediction(model_url: str, X: pd.DataFrame):
    """Send prediction request ke MLflow model"""
    
    data = {
        "dataframe_split": {
            "columns": X.columns.tolist(),
            "data": X.values.tolist()
        }
    }
    
    try:
        start_time = time.time()
        
        response = requests.post(
            model_url,
            headers={"Content-Type": "application/json"},
            data=json.dumps(data),
            timeout=30
        )
        
        latency = (time.time() - start_time) * 1000  # ms
        
        if response.status_code == 200:
            predictions = response.json()['predictions']
            return predictions, latency, None
        else:
            return None, latency, f"HTTP {response.status_code}: {response.text}"
            
    except Exception as e:
        return None, 0, str(e)


def main():
    parser = argparse.ArgumentParser(description="Test inference model yang sudah di-deploy")
    parser.add_argument(
        "--model-url",
        default="http://127.0.0.1:5002/invocations",
        help="URL model endpoint"
    )
    parser.add_argument(
        "--data",
        default="../Membangun_model/Credit Score Classification Dataset_preprocessing.csv",
        help="Path ke preprocessed dataset"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Jumlah sample untuk inference"
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("ML Model Inference Test")
    print("="*70)
    print(f"Model URL: {args.model_url}")
    print(f"Dataset: {args.data}")
    print(f"Samples: {args.samples}\n")
    
    # Load data
    print("Loading data...")
    X, y_true, sample_df = load_data(args.data, args.samples)
    
    # Make predictions
    print("Making predictions...\n")
    predictions, latency, error = make_prediction(args.model_url, X)
    
    if error:
        print(f"❌ Error: {error}")
        print("\nPastikan model sudah di-serve:")
        print(f"  mlflow models serve -m \"models:/CreditScoreClassifier/2\" --port 5002 --no-conda")
        return
    
    # Display results
    print("Prediction Success!\n")
    print(f"Latency: {latency:.2f} ms\n")
    
    results = []
    for i, (pred, actual) in enumerate(zip(predictions, y_true)):
        match = "✓" if pred == actual else "✗"
        results.append({
            "Sample": i+1,
            "Predicted": pred,
            "Actual": actual,
            "Match": match
        })
    
    print(tabulate(results, headers="keys", tablefmt="grid"))
    
    # Accuracy
    correct = sum(1 for p, a in zip(predictions, y_true) if p == a)
    accuracy = (correct / len(y_true)) * 100
    
    print(f"\nAccuracy: {correct}/{len(y_true)} ({accuracy:.2f}%)")
    print("="*70)


if __name__ == "__main__":
    main()
