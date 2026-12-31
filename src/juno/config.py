"""Environment configuration for the standalone Juno package."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


@dataclass(frozen=True)
class JunoSettings:
    model: str = "gpt-4o-mini"
    api_base: str | None = None
    trace_path: str | None = None
    log_level: str = "INFO"
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    tavily_api_key: str | None = None
    api_key: str | None = None
    data_dir: str = ".juno"
    session_root: str | None = None
    long_term_db: str | None = None
    rag_path: str | None = None
    skills_path: str | None = None
    sandbox: str = "none"
    max_steps: int = 12
    tool_timeout: float = 30.0
    context_window: int = 32000
    ui_username: str | None = None
    ui_password: str | None = None

    def litellm_model(self) -> str:
        """Normalize common local model names to LiteLLM provider IDs."""
        model = self.model.strip()
        if model.startswith("ollama/"):
            return "ollama_chat/" + model.split("/", 1)[1]
        if model.startswith("ollama:"):
            return "ollama_chat/" + model.split(":", 1)[1]
        return model

    def litellm_api_base(self) -> str | None:
        """Resolve an explicit or provider-default local API endpoint."""
        if self.api_base:
            return self.api_base
        if (
            self.model.strip()
            .lower()
            .startswith(("ollama/", "ollama:", "ollama_chat/"))
        ):
            return "http://127.0.0.1:11434"
        return None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> JunoSettings:
        if environ is None:
            load_dotenv()
            package_env = Path(__file__).resolve().parent / ".env"
            if package_env.is_file():
                load_dotenv(package_env)
        env: Any = os.environ if environ is None else environ
        return cls(
            model=env.get("JUNO_MODEL", env.get("MODEL", "gpt-4o-mini")),
            api_base=env.get("JUNO_API_BASE"),
            trace_path=env.get("JUNO_TRACE_PATH"),
            log_level=env.get("JUNO_LOG_LEVEL", "INFO").upper(),
            openai_api_key=env.get("OPENAI_API_KEY"),
            anthropic_api_key=env.get("ANTHROPIC_API_KEY"),
            tavily_api_key=env.get("TAVILY_API_KEY"),
            api_key=env.get("JUNO_API_KEY"),
            data_dir=env.get("JUNO_DATA_DIR", ".juno"),
            session_root=env.get("JUNO_SESSION_ROOT"),
            long_term_db=env.get("JUNO_LONG_TERM_DB"),
            rag_path=env.get("JUNO_RAG_PATH"),
            skills_path=env.get("JUNO_SKILLS_PATH"),
            sandbox=env.get("JUNO_SANDBOX", "none").lower(),
            max_steps=int(env.get("JUNO_MAX_STEPS", "12")),
            tool_timeout=float(env.get("JUNO_TOOL_TIMEOUT", "30")),
            context_window=int(env.get("JUNO_CONTEXT_WINDOW", "32000")),
            ui_username=env.get("JUNO_USERNAME"),
            ui_password=env.get("JUNO_PASSWORD"),
        )

    def has_model_key(self) -> bool:
        model = self.model.lower()
        if model.startswith(("ollama/", "local/", "hosted_vllm/")):
            return True
        if model.startswith(("anthropic/", "claude")):
            return bool(self.anthropic_api_key)
        if model.startswith("azure/"):
            return bool(self.api_key)
        return bool(self.openai_api_key or self.api_key)


Settings = JunoSettings
