"""List Gemini models available to your API key that support generateContent.

Usage: python -m scripts.list_models
"""

from google import genai

from app.config import get_settings

client = genai.Client(api_key=get_settings().gemini_api_key)
for m in client.models.list():
    actions = getattr(m, "supported_actions", None) or []
    if "generateContent" in actions and "gemini" in m.name:
        print(
            f"{m.name.removeprefix('models/'):45s} "
            f"input_limit={m.input_token_limit} output_limit={m.output_token_limit}"
        )
