from datetime import datetime
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

from src.predict import predict_transaction

sample = {
    "transaction_id": "TXN0000001",
    "user_id": 123,
    "amount": 5600.0,
    "merchant_name": "PayMart",
    "transaction_time": datetime.now(),
    "location": "Mumbai",
    "device_type": "mobile",
    "transaction_type": "P2M",
    "is_international": 0,
    "previous_transaction_count": 2,
    "avg_transaction_amount": 900.0,
    "otp_attempts": 1,
    "failed_otp_attempts": 0,
    "time_since_last_txn": 90,
}

print(predict_transaction(sample))
