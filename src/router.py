import json, os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

CONFIDENCE_THRESHOLD = 0.7

def load_prompts():
    config_path = os.path.join(
        os.path.dirname(__file__), '..', 'config', 'prompts.json'
    )
    with open(config_path, 'r') as f:
        return json.load(f)

def route_and_respond(message: str, intent: dict) -> str:
    prompts = load_prompts()
    label = intent.get("intent", "unclear")
    confidence = intent.get("confidence", 0.0)

    # Confidence threshold check
    if confidence < CONFIDENCE_THRESHOLD:
        label = "unclear"

    # Manual override: detect @code, @data, @writing, @career prefix
    for key in prompts:
        if message.strip().lower().startswith(f"@{key}"):
            label = key
            message = message[len(f"@{key}"):].strip()
            break

    system_prompt = prompts.get(label, prompts["unclear"])

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message}
        ],
        temperature=0.7
    )
    return response.choices[0].message.content.strip()
