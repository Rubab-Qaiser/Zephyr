"""Groq client with deterministic status and fallback."""
import hashlib
import os


def generate_text(prompt: str, system_prompt: str = "") -> dict:
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return {
            "text": "LLM unavailable: GROQ_API_KEY is not configured.",
            "prompt_hash": prompt_hash,
            "status": "fallback",
            "error": "GROQ_API_KEY is not configured",
        }
    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages,
            temperature=0.2,
        )
        return {
            "text": response.choices[0].message.content,
            "prompt_hash": prompt_hash,
            "status": "ok",
            "error": None,
        }
    except Exception as exc:
        return {
            "text": "LLM unavailable; returning rule-based fallback.",
            "prompt_hash": prompt_hash,
            "status": "fallback",
            "error": repr(exc),
        }
