"""CLI script to download open-source coding models locally via huggingface_hub."""

from __future__ import annotations

import argparse
from pathlib import Path

RECOMMENDED_MODELS: dict[str, str] = {
    "qwen-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "qwen-7b": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "deepseek-1.3b": "deepseek-ai/deepseek-coder-1.3b-instruct",
    "codellama-7b": "codellama/CodeLlama-7b-Instruct-hf",
}


def resolve_target_dir(model_id: str, output_root: Path) -> Path:
    """Map a Hugging Face repo ID to ./models/<model-name>."""
    short_name = model_id.rstrip("/").split("/")[-1]
    return output_root / short_name


def download_model(
    model_id: str,
    output_root: Path = Path("models"),
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """Download an open-weight model snapshot into ./models/<model-name>."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is not installed. Run: pip install huggingface_hub"
        ) from exc

    resolved_id = RECOMMENDED_MODELS.get(model_id, model_id)
    target_dir = resolve_target_dir(resolved_id, output_root)
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading '{resolved_id}' into '{target_dir}'...")
    snapshot_download(
        repo_id=resolved_id,
        local_dir=str(target_dir),
        revision=revision,
        token=token,
        ignore_patterns=["*.msgpack", "*.h5", "original/*"],
    )
    print(f"Download complete: {target_dir.resolve()}")
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Download open-source coding LLMs locally via huggingface_hub "
            "(no OpenAI or Gemini API keys required)."
        )
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        help=(
            "Hugging Face model ID or shorthand "
            f"({', '.join(RECOMMENDED_MODELS.keys())})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
        help="Root directory to store downloaded models (default: ./models).",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional git revision / branch / tag on Hugging Face Hub.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional HF token for gated open-weight repos (not needed for Qwen).",
    )
    args = parser.parse_args()
    download_model(
        model_id=args.model,
        output_root=args.output_dir,
        revision=args.revision,
        token=args.token,
    )


if __name__ == "__main__":
    main()
