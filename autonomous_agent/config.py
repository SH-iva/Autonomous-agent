import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass
class Settings:
    api_key: str = ""
    base_url: str = "https://api.groq.com/openai/v1"
    model: str = "openai/gpt-oss-120b"
    tavily_key: str = ""
    max_steps: int = 15
    code_timeout: int = 30
    workspace: str = "workspace"
    reasoning_effort: str = "low"  # only sent to gpt-oss models


def load_settings() -> Settings:
    load_dotenv()
    env = os.getenv
    return Settings(
        api_key=env("LLM_API_KEY") or env("GROQ_API_KEY") or env("OPENAI_API_KEY") or "",
        base_url=env("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
        model=env("LLM_MODEL", "openai/gpt-oss-120b"),
        tavily_key=env("TAVILY_API_KEY", ""),
        max_steps=int(env("AGENT_MAX_STEPS", "15")),
        code_timeout=int(env("AGENT_CODE_TIMEOUT", "30")),
        reasoning_effort=env("LLM_REASONING_EFFORT", "low"),
    )
