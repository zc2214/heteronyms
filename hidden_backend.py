"""Pinned local checkpoints shared by both representation experiments."""
from pathlib import Path
import hashlib
import json

MODEL_SPECS = {
    "qwen3_8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "qwen3:8b"),
    "qwen3_32b": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137", "qwen3:32b"),
    "gemma3_12b": ("google/gemma-3-12b-it", "96b6f1eccf38110c56df3a15bffe176da04bfd80", "gemma3:12b"),
    "gemma3_27b": ("google/gemma-3-27b-it", "005ad3404e59d6023443cb575daa05336842228a", "gemma3:27b"),
}
ROOT = Path("local file path removed for patient privacy")


def model_dir(key):
    return Path("local file path removed for patient privacy") / MODEL_SPECS[key][0].split("/")[-1]


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint_identity(folder, revision):
    """Require complete, same-revision hub downloads; no silent checkpoint mixing."""
    folder = Path(folder)
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    names = sorted(set(index["weight_map"].values()))
    names += [n for n in ("config.json", "tokenizer.json", "tokenizer_config.json",
                         "generation_config.json", "chat_template.jinja", "chat_template.json",
                         "special_tokens_map.json", "tokenizer.model", "model.safetensors.index.json")
              if (folder / n).exists()]
    files = {}
    for name in names:
        path = folder / name
        if not path.is_file():
            raise ValueError(f"Missing checkpoint shard: {path}")
        metadata = folder / ".cache/huggingface/download" / (name + ".metadata")
        lines = metadata.read_text().splitlines()
        if lines[0] != revision:
            raise ValueError(f"Checkpoint revision mismatch for {name}")
        files[name] = {"size": path.stat().st_size, "hub_etag": lines[1]}
        if not name.endswith(".safetensors"):
            files[name]["sha256"] = file_sha(path)
    return files


def load_local(folder, device, dtype):
    import torch
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    if config.model_type == "gemma3":
        from transformers import Gemma3ForConditionalGeneration
        cls = Gemma3ForConditionalGeneration
    elif config.model_type == "qwen3":
        cls = AutoModelForCausalLM
    else:
        raise ValueError(f"Unsupported architecture: {config.model_type}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = cls.from_pretrained(folder, local_files_only=True, dtype=getattr(torch, dtype),
                                attn_implementation="sdpa").to(device).eval()
    return model, tokenizer


def text_config(model):
    return getattr(model.config, "text_config", model.config)


def batch_seed(base, context_id, start):
    payload = f"{base}:{context_id}:{start}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def sample_batch(model, tokenizer, encoded, count, seed, temperature, max_new_tokens):
    """Same input, independent multinomial draws. Seed is per batch, not per row."""
    import time
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**encoded, do_sample=True, temperature=temperature,
                                top_p=0.8, top_k=20, repetition_penalty=1.0,
                                max_new_tokens=max_new_tokens, num_return_sequences=count,
                                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                                use_cache=True)
    elapsed = time.perf_counter() - started
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    answers = []
    for ids in output[:, encoded["input_ids"].shape[1]:].tolist():
        for i, token in enumerate(ids):
            if token in eos:
                ids = ids[:i + 1]
                break
        answers.append({"raw": tokenizer.decode(ids, skip_special_tokens=True),
                        "generated_token_ids": ids, "batch_seed": seed,
                        "batch_size": count, "batch_latency_s": elapsed,
                        "hit_token_limit": len(ids) == max_new_tokens and ids[-1] not in eos})
    return answers
