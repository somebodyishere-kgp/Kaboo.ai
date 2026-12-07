"""Writing Intelligence — Local Transformer Generator with Activation Steering.

Supports:
1. Qwen Series (Qwen/Qwen2.5-0.5B-Instruct), SmolLM2, and GPT-2
2. Native PyTorch forward-hook activation steering on intermediate transformer residual layers
3. Proper chat template formatting for long-form instruction following
4. Extended token generation (up to 500+ tokens)
"""

import glob
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch


class LocalTransformerGenerator:
    """Wraps Hugging Face causal LM for generation with optional activation steering."""

    _instances: Dict[str, "LocalTransformerGenerator"] = {}

    def __init__(self, model_name_or_path: str = "Qwen/Qwen2.5-0.5B-Instruct", device: str = "cpu"):
        self.model_name = model_name_or_path
        self.device = device
        self.model = None
        self.tokenizer = None
        self.is_loaded = False

    @classmethod
    def get_shared_instance(cls, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", device: str = "cpu") -> "LocalTransformerGenerator":
        key = f"{model_name}_{device}"
        if key not in cls._instances:
            inst = cls(model_name_or_path=model_name, device=device)
            inst.load_model()
            cls._instances[key] = inst
        return cls._instances[key]

    @staticmethod
    def _resolve_local_snapshot(model_repo: str) -> Optional[str]:
        """Finds complete local HF snapshot path (preferring refs/main) for offline loading."""
        formatted_name = "models--" + model_repo.replace("/", "--")
        repo_dir = Path(os.path.expanduser("~/.cache/huggingface/hub")) / formatted_name
        hub_dir = repo_dir / "snapshots"
        if not hub_dir.exists():
            return None

        main_ref = repo_dir / "refs" / "main"
        if main_ref.is_file():
            ref_id = main_ref.read_text(encoding="utf-8").strip()
            ref_dir = hub_dir / ref_id
            if ref_dir.is_dir() and (ref_dir / "config.json").exists():
                return str(ref_dir)

        snapshots = [p for p in hub_dir.iterdir() if p.is_dir()]
        complete = [
            p for p in snapshots
            if (p / "config.json").exists()
            and ((p / "tokenizer.json").exists() or (p / "tokenizer_config.json").exists())
        ]
        if complete:
            return str(max(complete, key=lambda p: p.stat().st_mtime))
        with_cfg = [p for p in snapshots if (p / "config.json").exists()]
        if with_cfg:
            return str(with_cfg[0])
        return str(snapshots[0]) if snapshots else None

    def load_model(self) -> bool:
        """Loads model and tokenizer if not already loaded."""
        if self.is_loaded:
            return True

        from transformers import AutoModelForCausalLM, AutoTokenizer

        candidate_repos = [
            self.model_name,
            "Qwen/Qwen2.5-0.5B-Instruct",
            "HuggingFaceTB/SmolLM2-135M-Instruct",
            "gpt2",
        ]

        for repo in candidate_repos:
            # First check if local snapshot directory exists
            snapshot_path = self._resolve_local_snapshot(repo)
            load_targets = [snapshot_path, repo] if snapshot_path else [repo]

            for target in load_targets:
                if not target:
                    continue
                try:
                    print(f"[LocalTransformerGenerator] Loading from {target}...")
                    self.tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
                    self.model = AutoModelForCausalLM.from_pretrained(target, local_files_only=True)
                    
                    if self.tokenizer.pad_token is None:
                        self.tokenizer.pad_token = self.tokenizer.eos_token

                    self.model.to(self.device)
                    self.model.eval()
                    self.model_name = repo
                    self.is_loaded = True
                    print(f"[LocalTransformerGenerator] Successfully loaded {repo}!")
                    return True
                except Exception as e:
                    # Retry without local_files_only if online
                    try:
                        self.tokenizer = AutoTokenizer.from_pretrained(target)
                        self.model = AutoModelForCausalLM.from_pretrained(target)
                        if self.tokenizer.pad_token is None:
                            self.tokenizer.pad_token = self.tokenizer.eos_token
                        self.model.to(self.device)
                        self.model.eval()
                        self.model_name = repo
                        self.is_loaded = True
                        print(f"[LocalTransformerGenerator] Online loaded {repo}!")
                        return True
                    except Exception as e2:
                        last_err = f"local={e}; remote={e2}"
                        continue

        raise RuntimeError(
            f"Could not load local transformer generator from {candidates}: {last_err if 'last_err' in locals() else 'unknown error'}"
        )

    def get_layer_modules(self) -> List[torch.nn.Module]:
        """Returns the list of transformer block layers for hook registration."""
        if not self.is_loaded:
            if not self.load_model():
                return []

        # Qwen / Llama: model.model.layers
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return list(self.model.model.layers)
        # GPT-2: model.transformer.h
        elif hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return list(self.model.transformer.h)
        elif hasattr(self.model, "layers"):
            return list(self.model.layers)
        return []

    def format_chat_prompt(self, system_instruction: Optional[str], user_message: str) -> str:
        """Formats conversational messages using model's chat template if available."""
        if not self.is_loaded:
            self.load_model()

        if self.tokenizer and hasattr(self.tokenizer, "apply_chat_template"):
            messages = []
            if system_instruction:
                messages.append({"role": "system", "content": system_instruction})
            messages.append({"role": "user", "content": user_message})
            try:
                return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception as exc:
                print(f"[LocalTransformerGenerator] Chat template fallback used: {exc}")

        if system_instruction:
            return f"System: {system_instruction}\nUser: {user_message}\nAssistant:"
        return f"User: {user_message}\nAssistant:"

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 250,
        temperature: float = 0.7,
        top_p: float = 0.9,
        steering_conditioner: Optional[Any] = None,
    ) -> str:
        """Generates text from prompt, with optional activation steering hooks attached."""
        if not self.is_loaded:
            if not self.load_model():
                return f"[Generated text for prompt: '{prompt}']"

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids))
        prompt_len = input_ids.shape[1]

        # Attach steering hooks if conditioner provided
        if steering_conditioner is not None:
            layers = self.get_layer_modules()
            if layers:
                steering_conditioner.set_prompt_token_length(prompt_len)
                steering_conditioner.attach_steering_hooks(self.model, layers)

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature if temperature > 0 else 1.0,
                    top_p=top_p,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            generated_ids = outputs[0][prompt_len:]
            generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            return generated_text
        finally:
            if steering_conditioner is not None:
                steering_conditioner.remove_hooks()
