"""Turn one scene description into a standalone WebGL2 fragment shader."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "shader.json").read_text(encoding="utf-8"))
FILES = {
    "adapter_config.json": SPEC["config_sha256"],
    "adapter_model.safetensors": SPEC["weights_sha256"],
}


def verified_adapter(folder=None):
    if folder is None and all((HERE / name).is_file() for name in FILES):
        folder = HERE
    if folder is None:
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(
            repo_id=SPEC["adapter_id"], revision=SPEC.get("adapter_revision", "main"),
            allow_patterns=list(FILES),
        ))
    for name, expected in FILES.items():
        with (folder / name).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"SHA-256 mismatch for {name}. Check your V23 download.")
    return folder.resolve()


def encode(tokenizer, prompt):
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": SPEC["system"]}, {"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    batch = tokenizer([text], return_tensors="pt", padding=True, add_special_tokens=False)
    batch.pop("token_type_ids", None)
    return batch


def generate(prompt, folder, seed, max_tokens):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("Generation needs a CUDA GPU with native BF16 support.")
    base = SPEC["base"]
    revision = SPEC["revision"]
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    tokenizer.padding_side = "left"
    inputs = encode(tokenizer, prompt).to("cuda:0")

    # The adapter targets the language_model layers inside the full Qwen wrapper.
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base, revision=revision, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, str(folder), is_trainable=False)
    model = model.merge_and_unload().eval()
    set_seed(seed)
    with torch.inference_mode():
        result = model.generate(
            **inputs, max_new_tokens=max_tokens, use_cache=True,
            do_sample=True, temperature=SPEC["temperature"], top_p=SPEC["top_p"],
            top_k=SPEC["top_k"], num_beams=1, repetition_penalty=1.0,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        )
    tokens = result[0, inputs.input_ids.shape[1]:].tolist()
    if tokenizer.eos_token_id in tokens:
        tokens = tokens[:tokens.index(tokenizer.eos_token_id)]
    else:
        print("Warning: token limit reached. Check for incomplete code.", file=sys.stderr)
    return tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prompt", nargs="?", help="English scene description")
    cli.add_argument("-o", "--output", type=Path, default=Path("scene.glsl"))
    cli.add_argument("--adapter", type=Path, help="Directory containing both V23 adapter files")
    cli.add_argument("--seed", type=int, default=SPEC["seed"])
    cli.add_argument("--max-tokens", type=int, default=SPEC["cap"])
    cli.add_argument("--verify-only", action="store_true", help="Check both files and exit before loading Qwen")
    args = cli.parse_args()
    if not args.verify_only:
        if not args.prompt or not args.prompt.strip():
            cli.error("Pass a scene description or --verify-only.")
        if args.max_tokens < 1:
            cli.error("--max-tokens must be positive.")
        if args.output.exists():
            cli.error(f"{args.output} already exists. Pick a different output path.")
        if not args.output.parent.is_dir():
            cli.error("Output directory does not exist.")
    folder = verified_adapter(args.adapter)
    print("Verified Qwen 9B Shader V23 weights and configuration.", file=sys.stderr)
    if args.verify_only:
        return
    source = generate(args.prompt, folder, args.seed, args.max_tokens)
    if not source.startswith("#version 300 es") or "void main" not in source:
        print("Warning: output may need editing before it compiles.", file=sys.stderr)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        f.write(source)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
