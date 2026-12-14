"""Local / Hugging Face open-weight coding model loader & generator."""

from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class LLMBackendUnavailableError(RuntimeError):
    """Raised when transformers/torch/model weights cannot be loaded."""


class MalformedLLMOutputError(ValueError):
    """Raised when the LLM produces unparseable or fault-injected output."""


def list_local_models(models_dir: Path = Path("models")) -> list[str]:
    """Return local model directories under ./models that look like HF snapshots."""
    if not models_dir.exists() or not models_dir.is_dir():
        return []
    found: list[str] = []
    for entry in sorted(models_dir.iterdir()):
        if entry.is_dir() and (entry / "config.json").exists():
            found.append(str(entry.as_posix()))
    return found


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Extract and repair a JSON object from raw LLM output."""
    text = raw_text.strip()
    if not text:
        raise MalformedLLMOutputError("Empty response from LLM.")

    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # Locate outermost JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise MalformedLLMOutputError("No JSON object boundaries found in LLM output.")

    candidate = text[start : end + 1]
    try:
        parsed = json.loads(candidate)
        if not isinstance(parsed, dict):
            raise MalformedLLMOutputError("Top-level JSON must be an object.")
        return parsed
    except json.JSONDecodeError:
        # Attempt lightweight repair: remove trailing commas before } or ]
        repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            parsed = json.loads(repaired)
            if not isinstance(parsed, dict):
                raise MalformedLLMOutputError("Top-level JSON must be an object.")
            return parsed
        except json.JSONDecodeError as exc:
            raise MalformedLLMOutputError(f"Invalid JSON from LLM: {exc}") from exc


@dataclass
class OSSModelConfig:
    """Configuration for loading and running an open-source coding model."""

    model_name_or_path: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    use_4bit_quantization: bool = True
    max_new_tokens: int = 768
    temperature: float = 0.1
    fault_injection_rate: float = 0.0
    seed: int = 42


class LocalOSSLLM:
    """Wrapper around Hugging Face transformers for local open-weight inference."""

    def __init__(self, config: OSSModelConfig | None = None) -> None:
        self.config = config or OSSModelConfig()
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: str = "cpu"
        self._rng = random.Random(self.config.seed)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        """Load tokenizer and model from local path or Hugging Face Hub."""
        if self.is_loaded:
            return

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise LLMBackendUnavailableError(
                "Missing transformers/torch/accelerate. Install requirements.txt or use Fallback mode."
            ) from exc

        model_ref = self.config.model_name_or_path
        local_only = os.path.isdir(model_ref)
        cuda_available = torch.cuda.is_available()
        self._device = "cuda" if cuda_available else "cpu"

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": False,
            "local_files_only": local_only,
        }

        if cuda_available and self.config.use_4bit_quantization:
            try:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16
                    if torch.cuda.is_bf16_supported()
                    else torch.float16,
                )
                model_kwargs["device_map"] = "auto"
            except Exception:
                model_kwargs["torch_dtype"] = torch.float16
                model_kwargs["device_map"] = "auto"
        elif cuda_available:
            model_kwargs["torch_dtype"] = torch.float16
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = torch.float32

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_ref,
                local_files_only=local_only,
                trust_remote_code=False,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                model_ref, **model_kwargs
            )
            if not cuda_available:
                self._model.to("cpu")
            self._model.eval()
        except Exception as exc:
            self._model = None
            self._tokenizer = None
            raise LLMBackendUnavailableError(
                f"Failed to load model '{model_ref}': {exc}"
            ) from exc

    def generate_json(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[dict[str, Any], bool]:
        """
        Generate a JSON response from the local OSS model.

        Returns:
            (parsed_json, was_repaired)
        """
        if self.config.fault_injection_rate > 0.0:
            if self._rng.random() < self.config.fault_injection_rate:
                raise MalformedLLMOutputError(
                    "Simulated fault injection: truncated/malformed JSON payload "
                    '{"findings": [{"category": "Security", "line_number": "NaN"'
                )

        if not self.is_loaded:
            self.load()

        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt_text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_text = f"{system_prompt}\n\n{user_prompt}\n\nJSON:"

        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        model_device = next(self._model.parameters()).device
        inputs = {k: v.to(model_device) for k, v in inputs.items()}

        do_sample = self.config.temperature > 0.0
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=do_sample,
                temperature=self.config.temperature if do_sample else None,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0][prompt_len:]
        raw_output = self._tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Check if repair was needed (e.g. markdown fence or trailing comma)
        needs_repair = "```" in raw_output or re.search(r",\s*[}\]]", raw_output) is not None
        parsed = extract_json_payload(raw_output)
        return parsed, needs_repair
