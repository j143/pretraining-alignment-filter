"""Train one experiment arm with a causal language model.

Runs on CUDA, Apple MPS, or CPU. MPS and CPU train in fp32.

    pip install -e ".[training]"

The same configuration must be used for every arm. Without --max-steps, each arm
trains for exactly one pass over its own tokenized data. Use --max-steps for a
short pilot that measures throughput.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from apdf.device import pick_device, use_bf16
from apdf.experiment.training import plan_training
from apdf.modeling import load_causal_lm
from apdf.pipeline import read_documents


MAX_PLAUSIBLE_LOSS = 30.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-dir", required=True, help="directory produced by build_manifests.py")
    parser.add_argument("--model", default="EleutherAI/pythia-160m")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-steps", type=int, default=None, help="override steps for a pilot run")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()

    import torch
    from transformers import (
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    device = pick_device(args.device)
    manifest = json.loads((Path(args.arm_dir) / "manifest.json").read_text())
    plan = plan_training(
        token_budget=manifest["token_budget"],
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    token_ids = []
    for document in read_documents(Path(args.arm_dir) / "documents.jsonl"):
        token_ids.extend(tokenizer(document.text, add_special_tokens=False)["input_ids"])
        token_ids.append(tokenizer.eos_token_id)

    block_size = args.sequence_length
    blocks = [
        token_ids[index : index + block_size]
        for index in range(0, len(token_ids) - block_size + 1, block_size)
    ]
    if not blocks:
        longest = max(1, len(token_ids) - 1)
        raise ValueError(
            f"corpus has {len(token_ids)} tokens, which is less than one "
            f"sequence block of {block_size}. Re-run with "
            f"--sequence-length {min(block_size, longest)} or build a larger manifest."
        )

    data_tokens = len(blocks) * block_size
    steps = args.max_steps or math.ceil(data_tokens / plan.tokens_per_step)

    class BlockDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(blocks)

        def __getitem__(self, index):
            return {"input_ids": torch.tensor(blocks[index]), "labels": torch.tensor(blocks[index])}

    model = load_causal_lm(args.model)
    model_dtype = str(next(model.parameters()).dtype)
    if model_dtype != "torch.float32":
        raise RuntimeError(f"expected float32 weights, got {model_dtype}")
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    class DivergenceGuard(TrainerCallback):
        def on_log(self, train_args, state, control, logs=None, **kwargs):
            logs = logs or {}
            for key in ("loss", "grad_norm"):
                if key in logs and not math.isfinite(float(logs[key])):
                    raise RuntimeError(f"{key} is not finite at step {state.global_step}; training diverged")
            if "loss" in logs and float(logs["loss"]) > MAX_PLAUSIBLE_LOSS:
                raise RuntimeError(f"loss {logs['loss']} at step {state.global_step} is implausibly large; training diverged")

    training_args = TrainingArguments(
        output_dir=args.output,
        max_steps=steps,
        per_device_train_batch_size=plan.batch_size,
        gradient_accumulation_steps=plan.gradient_accumulation_steps,
        learning_rate=plan.learning_rate,
        warmup_steps=max(1, round(0.03 * steps)),
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="steps",
        save_steps=max(1, steps // 4),
        bf16=use_bf16(device),
        use_cpu=(device == "cpu"),
        dataloader_pin_memory=(device == "cuda"),
        report_to="none",
        seed=plan.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=BlockDataset(),
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        callbacks=[DivergenceGuard()],
    )
    start = time.perf_counter()
    train_result = trainer.train()
    elapsed = time.perf_counter() - start
    if not math.isfinite(train_result.training_loss) or train_result.training_loss > MAX_PLAUSIBLE_LOSS:
        raise RuntimeError(f"training loss {train_result.training_loss} is not plausible; refusing to save")
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)

    tokens_seen = steps * plan.tokens_per_step
    out = Path(args.output)
    (out / "training_plan.json").write_text(
        json.dumps(
            {
                "arm": manifest["name"],
                "pilot": args.max_steps is not None,
                **plan.to_dict(),
                "steps_run": steps,
                "data_tokens": data_tokens,
                "epochs": steps * plan.tokens_per_step / data_tokens,
            },
            indent=2,
        )
        + "\n"
    )
    (out / "throughput.json").write_text(
        json.dumps(
            {
                "device": device,
                "dtype": model_dtype,
                "final_train_loss": train_result.training_loss,
                "steps": steps,
                "tokens_seen": tokens_seen,
                "elapsed_s": elapsed,
                "tokens_per_sec": tokens_seen / elapsed if elapsed > 0 else 0.0,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
