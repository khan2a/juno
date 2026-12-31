"""Command-line entry points for Juno."""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from collections.abc import Sequence

from .config import JunoSettings


def _missing_key_message(settings: JunoSettings) -> str:
    model = settings.model
    if "anthropic/" in model.lower() or model.lower().startswith("claude"):
        return "No Anthropic model key found. Set ANTHROPIC_API_KEY."
    if "azure/" in model.lower():
        return "No Azure/API key found. Set JUNO_API_KEY or the provider-specific key."
    return "No external model key found. Set OPENAI_API_KEY or JUNO_API_KEY."


async def _run_prompt(
    prompt: str,
    settings: JunoSettings,
    *,
    session_id: str | None = None,
) -> str:
    from juno.runtime import create_juno

    juno = create_juno(settings)
    try:
        result = await juno.run(prompt, session_id=session_id)
        return str(result.output) if result.output is not None else ""
    finally:
        await juno.aclose()


def run_prompt(
    prompt: str,
    *,
    settings: JunoSettings | None = None,
    session_id: str | None = None,
) -> str:
    resolved = settings or JunoSettings.from_env()
    if not resolved.has_model_key():
        raise RuntimeError(_missing_key_message(resolved))
    return asyncio.run(_run_prompt(prompt, resolved, session_id=session_id))


async def _chat(settings: JunoSettings) -> int:
    if not settings.has_model_key():
        print(_missing_key_message(settings), file=sys.stderr)
        return 2

    from juno.runtime import create_juno

    juno = create_juno(settings)
    session_id = f"chat-{uuid.uuid4().hex}"
    print("Juno chat. Type /exit or /quit to exit.")
    try:
        while True:
            try:
                prompt = input("juno> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not prompt:
                continue
            if prompt.casefold() in {"/exit", "/quit"}:
                return 0
            try:
                result = await juno.run(prompt, session_id=session_id)
                print(str(result.output) if result.output is not None else "")
            except Exception as exc:  # noqa: BLE001
                print(f"Error: {exc}", file=sys.stderr)
    finally:
        await juno.aclose()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="juno")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="run one prompt")
    run.add_argument("prompt", help="prompt to send to the agent")
    run.add_argument(
        "--session",
        default=None,
        help="persist and resume this named conversation session",
    )

    subparsers.add_parser("chat", help="start an interactive chat")
    ui = subparsers.add_parser("ui", help="start the web UI")
    ui.add_argument("--host", default="127.0.0.1", help="UI bind host")
    ui.add_argument("--port", type=int, default=7860, help="UI bind port")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = JunoSettings.from_env()

    if args.command == "chat":
        return asyncio.run(_chat(settings))
    if args.command == "ui":
        from juno.ui import launch_ui

        try:
            launch_ui(settings, host=args.host, port=args.port)
            return 0
        except Exception as exc:  # noqa: BLE001
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    if not settings.has_model_key():
        print(_missing_key_message(settings), file=sys.stderr)
        return 2
    try:
        print(run_prompt(args.prompt, settings=settings, session_id=args.session))
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
