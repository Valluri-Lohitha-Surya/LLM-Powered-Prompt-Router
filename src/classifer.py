import os, json
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

CLASSIFIER_PROMPT = """Your task is to classify the user's intent.
Based on the user message below, choose exactly one of these labels:
code, data, writing, career, unclear.

Respond with ONLY a single JSON object with two keys:
- "intent": the label you chose (string)
- "confidence": your certainty as a float from 0.0 to 1.0

Do not include any other text, explanation, or markdown formatting.
Do not wrap in backticks. Just raw JSON only."""

def classify_intent(message: str) -> dict:
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": CLASSIFIER_PROMPT},
                {"role": "user", "content": message}
            ],
            temperature=0
        )
        raw = response.choices[0].message.content.strip()

        # Clean if model wraps in ```json ... ```
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        print(f"🧠 Raw classifier response: {raw}")
        result = json.loads(raw)

        if "intent" not in result or "confidence" not in result:
            raise ValueError("Missing keys")
        return result

    except Exception as e:
        print(f"⚠️ Classifier error: {e}")
        return {"intent": "unclear", "confidence": 0.0}
