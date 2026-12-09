import requests
from typing import List

class Tokenizer:
    def __init__(self, base_url: str):
        self.url = f"{base_url}/tokenize"

    def count_chat(
        self, messages: List[dict], model: str, chat_template_kwargs: dict | None = None
    ) -> dict:
        response = requests.post(self.url, json={
            "model": model,
            "messages": messages,
            "add_generation_prompt": True,
            "chat_template_kwargs": chat_template_kwargs,
        })
        response.raise_for_status()
        return response.json()

    def count_prompt(self, prompt: str, model: str) -> dict:
        response = requests.post(self.url, json={
            "model": model,
            "prompt": prompt,
        })
        response.raise_for_status()
        return response.json()
