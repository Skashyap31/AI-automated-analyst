import requests
import json


class OllamaClient:
    """Wrapper around Ollama's local REST API for Mistral"""

    BASE_URL = "http://localhost:11434"
    MODEL    = "mistral"

    def check_connection(self) -> bool:
        try:
            r = requests.get(f"{self.BASE_URL}/api/tags", timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def chat(self, prompt: str, system: str = "") -> str:
        """
        Send a prompt to Mistral via Ollama and return response text.
        Uses /api/generate (works without chat-format endpoint).
        """
        if system:
            full_prompt = f"[INST]{system}\n\n{prompt}[/INST]"
        else:
            full_prompt = f"[INST] {prompt}[/INST]"

        payload = {
            "model": self.MODEL,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "top_p": 0.9,
                "num_predict": 512,   # Reduced from 1024 — faster, still enough for chat
                "num_ctx": 2048,      # Cap context window to reduce memory pressure
            },
        }
        try:
            r = requests.post(
                f"{self.BASE_URL}/api/generate",
                json=payload,
                timeout=300,          # Increased from 120s to 300s for large datasets
            )
            r.raise_for_status()
            data = r.json()
            return data.get("response", "No response from model").strip()

        except requests.exceptions.ConnectionError:
            return (
                "⚠️ **Ollama is not running.**\n\n"
                "1. Open a terminal\n"
                "2. Run: `ollama serve`\n"
                "3. In another terminal: `ollama pull mistral`\n"
                "4. Refresh this page"
            )
        except requests.exceptions.Timeout:
            return (
                "⚠️ **Request timed out** (5 min limit reached).\n\n"
                "Try these steps:\n"
                "1. Wait 30 seconds for the model to fully load, then retry\n"
                "2. Pre-warm: run `ollama run mistral` once in your terminal, then come back\n"
                "3. On a slow/low-RAM machine, switch to a lighter model: "
                "change MODEL to 'phi' or 'tinyllama' in ollamaclient.py"
            )
        except Exception as e:
            return f"⚠️ Error communicating with Ollama: {str(e)}"