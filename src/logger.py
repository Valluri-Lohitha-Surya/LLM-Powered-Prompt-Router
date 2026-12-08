import json, os
from datetime import datetime

LOG_PATH = os.path.join(os.path.dirname(__file__), '..', 'logs', 'route_log.jsonl')

def log_route(user_message: str, intent: dict, final_response: str):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "user_message": user_message,
        "intent": intent.get("intent"),
        "confidence": intent.get("confidence"),
        "final_response": final_response
    }
    with open(LOG_PATH, 'a') as f:
        f.write(json.dumps(entry) + '\n')
