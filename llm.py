"""LangChain plumbing: ChatOllama (Gemma 3 1B) + prompt | llm | JsonOutputParser chains with retry."""
import json
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate

import config


class LLMFormatError(RuntimeError):
    """The model never produced parseable JSON, even after retries."""


def get_llm(model: str = config.DEFAULT_MODEL, host: Optional[str] = None):
    """ChatOllama in JSON mode (Ollama constrains decoding to valid JSON, which small models need)."""
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model, base_url=host or config.DEFAULT_HOST, temperature=config.TEMPERATURE,
                      num_ctx=config.NUM_CTX, num_predict=config.NUM_PREDICT,
                      repeat_penalty=config.REPEAT_PENALTY, format="json")


def check_ollama(model: str = config.DEFAULT_MODEL, host: Optional[str] = None) -> None:
    """Fail early with an actionable message if Ollama is down or the model is not pulled."""
    host = (host or config.DEFAULT_HOST).rstrip("/")
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=5) as r:
            names = [m.get("name", "") for m in json.load(r).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError):
        raise SystemExit("Cannot reach Ollama at %s.\n  Start it with:  ollama serve\n  (install: https://ollama.com/download)" % host)
    base = model.split(":")[0]
    if not any(n == model or n.split(":")[0] == base and ":" not in model for n in names):
        raise SystemExit("Model '%s' is not available locally.\n  Run:  ollama pull %s" % (model, model))


def run_json(llm, system: str, human: str, variables: Dict[str, Any], retries: int = config.JSON_RETRIES):
    """prompt | llm | JsonOutputParser. Retries with a stricter reminder on malformed output.

    `human` must contain {hint}; braces in examples must be passed in as variables, not written in the template.
    """
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", human)])
    chain = prompt | llm | JsonOutputParser()
    hint = ""
    last: Optional[Exception] = None
    for _ in range(retries + 1):
        try:
            out = chain.invoke({**variables, "hint": hint})
            if isinstance(out, dict):
                return out
            last = ValueError("expected a JSON object, got %s" % type(out).__name__)
        except (OutputParserException, ValueError) as exc:
            last = exc
        hint = "\nIMPORTANT: reply with ONE valid JSON object only, exactly in the requested shape."
    raise LLMFormatError("model returned invalid JSON after %d attempts: %s" % (retries + 1, last))
