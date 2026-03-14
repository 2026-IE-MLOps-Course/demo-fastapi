import requests

BASE_URL = "http://127.0.0.1:8000"

payload = {
    "customer_id": "C-100",
    "monthly_spend_eur": 20.0,
    "support_tickets_last_30d": 5,
    "late_payments_last_6m": 2,
}

response = requests.post(f"{BASE_URL}/predict", json=payload, timeout=10)

print("Status code:", response.status_code)
print("Response JSON:", response.json())