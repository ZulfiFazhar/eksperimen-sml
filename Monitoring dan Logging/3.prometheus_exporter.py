"""
prometheus_exporter.py - Export metrics dari MLflow model untuk Prometheus

Jalankan:
1. Pastikan model sudah di-serve:
   mlflow models serve -m "models:/CreditScoreClassifier/2" --port 5002 --no-conda

2. Jalankan exporter:
   python prometheus_exporter.py

3. Metrics tersedia di http://localhost:8000/metrics
"""

import time
import requests
import json
import psutil
from prometheus_client import start_http_server, Gauge, Counter, Histogram
import pandas as pd

# Define Prometheus metrics
REQUEST_COUNT = Counter('ml_model_request_total', 'Total number of requests to ML model')
REQUEST_LATENCY = Histogram('ml_model_request_latency_seconds', 'Latency of ML model requests')
PREDICTION_COUNT = Counter('ml_model_prediction_total', 'Total predictions made', ['prediction_class'])
ERROR_COUNT = Counter('ml_model_error_total', 'Total errors during prediction')

# System metrics
CPU_USAGE = Gauge('ml_model_cpu_usage_percent', 'CPU usage percentage')
RAM_USAGE = Gauge('ml_model_ram_usage_percent', 'RAM usage percentage')
RAM_USAGE_MB = Gauge('ml_model_ram_usage_mb', 'RAM usage in MB')

# Model-specific metrics
MODEL_AVAILABILITY = Gauge('ml_model_availability', 'Model availability (1=up, 0=down)')
RESPONSE_SIZE = Gauge('ml_model_response_size_bytes', 'Size of model response in bytes')

# MLflow model endpoint
MODEL_URL = "http://127.0.0.1:5002/invocations"
HEALTH_URL = "http://127.0.0.1:5002/health"


def check_model_health():
    """Check if model is available"""
    try:
        response = requests.get(HEALTH_URL, timeout=5)
        if response.status_code == 200:
            MODEL_AVAILABILITY.set(1)
            return True
        else:
            MODEL_AVAILABILITY.set(0)
            return False
    except:
        MODEL_AVAILABILITY.set(0)
        return False


def get_system_metrics():
    """Collect system resource metrics"""
    cpu_percent = psutil.cpu_percent(interval=1)
    ram = psutil.virtual_memory()
    
    CPU_USAGE.set(cpu_percent)
    RAM_USAGE.set(ram.percent)
    RAM_USAGE_MB.set(ram.used / 1024 / 1024)  # Convert to MB


def make_prediction(sample_data):
    """Make a prediction and record metrics"""
    try:
        REQUEST_COUNT.inc()
        
        # Measure latency
        start_time = time.time()
        
        response = requests.post(
            MODEL_URL,
            headers={"Content-Type": "application/json"},
            data=json.dumps(sample_data),
            timeout=10
        )
        
        latency = time.time() - start_time
        REQUEST_LATENCY.observe(latency)
        
        if response.status_code == 200:
            predictions = response.json()
            
            # Record response size
            RESPONSE_SIZE.set(len(response.content))
            
            # Count predictions by class
            for pred in predictions.get('predictions', []):
                PREDICTION_COUNT.labels(prediction_class=str(pred)).inc()
            
            return True
        else:
            ERROR_COUNT.inc()
            return False
            
    except Exception as e:
        ERROR_COUNT.inc()
        print(f"Error during prediction: {e}")
        return False


def get_sample_data():
    """Load sample data untuk testing"""
    try:
        df = pd.read_csv("../Membangun_model/Credit Score Classification Dataset_preprocessing.csv")
        X_sample = df.drop(columns=["Credit Score"]).head(1)
        
        data = {
            "dataframe_split": {
                "columns": X_sample.columns.tolist(),
                "data": X_sample.values.tolist()
            }
        }
        return data
    except Exception as e:
        print(f"Error loading sample data: {e}")
        return None


def main():
    # Start Prometheus metrics server
    print("Starting Prometheus metrics exporter on port 8000...")
    start_http_server(8000)
    print("Metrics available at http://localhost:8000/metrics")
    print("\nMonitoring metrics:")
    print("  - ml_model_request_total")
    print("  - ml_model_request_latency_seconds")
    print("  - ml_model_prediction_total")
    print("  - ml_model_error_total")
    print("  - ml_model_cpu_usage_percent")
    print("  - ml_model_ram_usage_percent")
    print("  - ml_model_ram_usage_mb")
    print("  - ml_model_availability")
    print("  - ml_model_response_size_bytes")
    print("\nPress Ctrl+C to stop\n")
    
    sample_data = get_sample_data()
    
    # Continuous monitoring loop
    while True:
        try:
            # Check model health
            is_healthy = check_model_health()
            
            # Collect system metrics
            get_system_metrics()
            
            # Make prediction if model is healthy and sample data available
            if is_healthy and sample_data:
                make_prediction(sample_data)
                print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Metrics updated")
            
            # Wait before next collection
            time.sleep(5)  # Update every 5 seconds
            
        except KeyboardInterrupt:
            print("\n\nStopping metrics exporter...")
            break
        except Exception as e:
            print(f"Error in monitoring loop: {e}")
            time.sleep(5)


if __name__ == "__main__":
    main()
