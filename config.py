"""Central settings. No secrets: the model runs locally through Ollama (no API key needed)."""
import os

DEFAULT_MODEL = os.environ.get("CV_MODEL", "gemma3:1b")             # model A "drafter": Gemma 3 1B served by Ollama
REVIEW_MODEL = os.environ.get("CV_REVIEW_MODEL", "llama2")          # model B "reviewer": Llama 2 (7B) served by Ollama
EMBED_MODEL = os.environ.get("CV_EMBED_MODEL", "nomic-embed-text")   # retrieval: LlamaIndex + Ollama embeddings ("bow" = offline)
DEFAULT_HOST = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")
TEMPERATURE = 0.2        # low: extraction / rewriting must stay faithful to the source
NUM_CTX = 8192           # context window requested from Ollama
JSON_RETRIES = 2         # extra attempts when the 1B model returns malformed JSON
MAX_SOURCE_CHARS = 12000 # inputs longer than this are truncated before prompting
NUM_PREDICT = 1536       # hard cap on generated tokens: stops a 1B model from looping forever on a repeated list
REPEAT_PENALTY = 1.1
MAX_BULLETS_PER_JOB = 8
