import argparse
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import json

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns


def load_data(filepath: str, target_col: str = "Credit Score"):
    """Load preprocessed dataset"""
    df = pd.read_csv(filepath)
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    print(f"Dataset shape: {df.shape}")
    print(f"Features: {X.shape[1]}")
    print(f"Target distribution:\n{y.value_counts()}\n")
    
    return X, y


def plot_confusion_matrix(y_true, y_pred, labels, save_path="confusion_matrix.png"):
    """Create confusion matrix plot"""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    
    return save_path


def plot_feature_importance(model, feature_names, top_n=20, save_path="feature_importance.png"):
    """Plot top N feature importances"""
    importances = model.feature_importances_
    
    actual_n = min(top_n, len(feature_names))
    indices = np.argsort(importances)[::-1][:actual_n]
    
    plt.figure(figsize=(12, 8))
    plt.title(f'Top {actual_n} Feature Importances')
    plt.barh(range(actual_n), importances[indices])
    plt.yticks(range(actual_n), [feature_names[i] for i in indices])
    plt.xlabel('Importance')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    
    return save_path


def train_model_with_tuning(X_train, X_test, y_train, y_test, feature_names):
    """Train model dengan hyperparameter tuning dan manual logging"""
    
    mlflow.sklearn.autolog(disable=True)
    
    # Hyperparameter grid
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    }
    
    print("Starting hyperparameter tuning dengan GridSearchCV...")
    print(f"Total combinations: {np.prod([len(v) for v in param_grid.values()])}\n")
    
    with mlflow.start_run(run_name="tuned_random_forest"):
        # GridSearchCV
        base_model = RandomForestClassifier(random_state=42, n_jobs=-1)
        
        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Best model
        best_model = grid_search.best_estimator_
        
        # Predictions
        y_train_pred = best_model.predict(X_train)
        y_test_pred = best_model.predict(X_test)
        
        # === MANUAL LOGGING ===
        
        # 1. Log parameters (best params dari tuning)
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_param("cv_folds", 5)
        mlflow.log_param("total_param_combinations", len(grid_search.cv_results_['params']))
        
        # 2. Log metrics - Train & Test
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        
        test_precision = precision_score(y_test, y_test_pred, average='weighted')
        test_recall = recall_score(y_test, y_test_pred, average='weighted')
        test_f1 = f1_score(y_test, y_test_pred, average='weighted')
        
        mlflow.log_metric("train_accuracy", train_accuracy)
        mlflow.log_metric("test_accuracy", test_accuracy)
        mlflow.log_metric("test_precision", test_precision)
        mlflow.log_metric("test_recall", test_recall)
        mlflow.log_metric("test_f1_score", test_f1)
        mlflow.log_metric("best_cv_score", grid_search.best_score_)
        
        # Overfitting check
        overfit_diff = train_accuracy - test_accuracy
        mlflow.log_metric("overfitting_diff", overfit_diff)
        
        print(f"\n{'='*50}")
        print(f"Best Parameters: {grid_search.best_params_}")
        print(f"Best CV Score: {grid_search.best_score_:.4f}")
        print(f"\nTrain Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Precision: {test_precision:.4f}")
        print(f"Test Recall: {test_recall:.4f}")
        print(f"Test F1 Score: {test_f1:.4f}")
        print(f"Overfitting Difference: {overfit_diff:.4f}")
        print(f"{'='*50}\n")
        
        # 3. Log classification report sebagai artifact
        class_report = classification_report(
            y_test, y_test_pred,
            output_dict=True
        )
        class_report_path = "classification_report.json"
        with open(class_report_path, 'w') as f:
            json.dump(class_report, f, indent=2)
        mlflow.log_artifact(class_report_path)
        
        print("Classification Report:")
        print(classification_report(y_test, y_test_pred))
        
        # 4. Log confusion matrix sebagai artifact
        labels = sorted(y_test.unique())
        cm_path = plot_confusion_matrix(y_test, y_test_pred, labels)
        mlflow.log_artifact(cm_path)
        
        # 5. Log feature importance sebagai artifact
        fi_path = plot_feature_importance(best_model, feature_names)
        mlflow.log_artifact(fi_path)
        
        # 6. Log CV results sebagai artifact
        cv_results_df = pd.DataFrame(grid_search.cv_results_)
        cv_results_path = "cv_results.csv"
        cv_results_df.to_csv(cv_results_path, index=False)
        mlflow.log_artifact(cv_results_path)
        
        # 7. Log model
        mlflow.sklearn.log_model(
            best_model,
            "model",
            registered_model_name="CreditScoreClassifier"
        )
        
        print(f"Logged artifacts:")
        print(f"  - {class_report_path}")
        print(f"  - {cm_path}")
        print(f"  - {fi_path}")
        print(f"  - {cv_results_path}")
        print(f"  - model/")
        
        return best_model


def main():
    parser = argparse.ArgumentParser(
        description="Train model dengan hyperparameter tuning dan manual logging"
    )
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
    feature_names = X.columns.tolist()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=42,
        stratify=y
    )
    
    print(f"Train set: {X_train.shape}")
    print(f"Test set: {X_test.shape}\n")
    
    # Train model dengan tuning
    train_model_with_tuning(
        X_train, X_test, y_train, y_test, feature_names
    )
    
    print("\nTraining dengan tuning selesai!")
    print("Cek MLflow UI dengan: mlflow ui")
    print("Buka browser: http://localhost:5000")


if __name__ == "__main__":
    main()
