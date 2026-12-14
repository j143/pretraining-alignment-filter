"""Train one experiment arm with a causal language model.

Requires the optional training extras:

    pip install -e ".[training]"

This script is intentionally thin. It reads an arm manifest, packs tokenized
documents into fixed-length blocks, and runs a short continued-pretraining job.
The same config must be used for every arm.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apdf.experiment.training import plan_training
from apdf.pipeline import read_documents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-dir", required=True, help="directory produced by build_manifests.py")
    parser.add_argument("--model", default="EleutherAI/pythia-410m")
    parser.add_argument("--output", required=True)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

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

    class BlockDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(blocks)

        def __getitem__(self, index):
            return {"input_ids": torch.tensor(blocks[index]), "labels": torch.tensor(blocks[index])}

    model = AutoModelForCausalLM.from_pretrained(args.model)
    training_args = TrainingArguments(
        output_dir=args.output,
        max_steps=plan.max_steps,
        per_device_train_batch_size=plan.batch_size,
        gradient_accumulation_steps=plan.gradient_accumulation_steps,
        learning_rate=plan.learning_rate,
        warmup_steps=max(1, round(0.03 * plan.max_steps)),
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="steps",
        save_steps=max(1, plan.max_steps // 4),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        report_to="none",
        seed=plan.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=BlockDataset(),
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    (Path(args.output) / "training_plan.json").write_text(
        json.dumps({"arm": manifest["name"], **plan.to_dict()}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
