"""Thin wrapper over any OpenAI-compatible chat API with robust JSON output."""
import json
import re
import time

import openai
from openai import OpenAI

from .config import Settings


class LLMError(Exception):
    """Recoverable LLM failure (bad output, transient API error). The agent adapts."""


class FatalLLMError(Exception):
    """Unrecoverable setup problem (bad key, retired model). The run must stop."""


def extract_json(raw: str) -> dict:
    """Parse a JSON object out of a model reply (tolerates code fences / chatter)."""
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object found")
        try:
            value = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(str(exc)) from exc
    if not isinstance(value, dict):
        raise ValueError("top-level JSON value must be an object")
    return value


class LLM:
    def __init__(self, settings: Settings):
        if not settings.api_key:
            raise LLMError(
                "No API key found. Copy .env.example to .env and set LLM_API_KEY."
            )
        self.model = settings.model
        self.reasoning_effort = settings.reasoning_effort
        self.client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            max_retries=6,
            timeout=90,
        )

    def text(self, system: str, user: str, temperature: float = 0.3, json_mode: bool = False) -> str:
        kwargs = dict(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if "gpt-oss" in self.model and self.reasoning_effort:
            kwargs["extra_body"] = {"reasoning_effort": self.reasoning_effort}
        try:
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except openai.BadRequestError as exc:
                if self._is_model_problem(exc) or not ("response_format" in kwargs or "extra_body" in kwargs):
                    raise
                # Provider rejected JSON mode / reasoning option, or the model emitted a
                # stray tool call: retry once with plain parameters.
                kwargs.pop("response_format", None)
                kwargs.pop("extra_body", None)
                resp = self.client.chat.completions.create(**kwargs)
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise FatalLLMError(f"API key rejected: {exc}") from exc
        except openai.RateLimitError as exc:
            msg = str(exc)
            if any(w in msg.lower() for w in ("per day", "(tpd)", "(rpd)")):
                raise FatalLLMError(
                    f"Daily quota exhausted for '{self.model}': {msg[:300]}\n"
                    "Wait for the quota to reset, or switch models with --model / LLM_MODEL."
                ) from exc
            raise LLMError(f"rate limited: {msg[:300]}") from exc
        except openai.NotFoundError as exc:
            raise FatalLLMError(self._model_help(exc)) from exc
        except openai.BadRequestError as exc:
            if self._is_model_problem(exc):
                raise FatalLLMError(self._model_help(exc)) from exc
            raise LLMError(f"LLM rejected the request: {exc}") from exc
        except openai.APIError as exc:
            raise LLMError(f"LLM API error: {exc}") from exc
        return resp.choices[0].message.content or ""

    @staticmethod
    def _is_model_problem(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(w in msg for w in ("decommission", "deprecat", "does not exist", "model_not_found", "not found"))

    def available_models(self) -> list[str]:
        try:
            return sorted(m.id for m in self.client.models.list().data)
        except Exception:
            return []

    def _model_help(self, exc: Exception) -> str:
        models = self.available_models()
        hint = ("\nModels available to your key:\n  " + "\n  ".join(models)) if models else ""
        return (
            f"Model '{self.model}' is unavailable ({exc}).\n"
            "Set LLM_MODEL in your .env (or pass --model) to a currently supported model, e.g. "
            f"openai/gpt-oss-120b.{hint}"
        )

    def check_model(self) -> None:
        """Fail fast, before a run starts, if the configured model is not served."""
        models = self.available_models()
        if models and self.model not in models:
            raise FatalLLMError(self._model_help(f"not in the provider's model list"))

    def json(self, system: str, user: str, attempts: int = 3) -> dict:
        prompt = user
        last_error = "unknown"
        for attempt in range(attempts):
            try:
                raw = self.text(
                    system + "\n\nReply with a single valid JSON object and nothing else.",
                    prompt,
                    temperature=0.2,
                    json_mode=True,
                )
            except LLMError as exc:  # transient API / provider error: back off and retry
                last_error = str(exc)
                time.sleep(1.5 * (attempt + 1))
                continue
            try:
                return extract_json(raw)
            except ValueError as exc:
                last_error = str(exc)
                prompt = (
                    user
                    + f"\n\nYour previous reply was not valid JSON ({last_error}). "
                    "Reply again with valid JSON only."
                )
        raise LLMError(f"model failed to return valid JSON: {last_error}")
