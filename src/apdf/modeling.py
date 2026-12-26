"""Model loading that does not depend on the installed Transformers default dtype.

Transformers 5 loads checkpoints in their stored dtype by default. Pythia
checkpoints are stored in float16, so training them as loaded runs pure fp16
and diverges. Casting to float32 is exact for fp16 values.
"""

from __future__ import annotations


def load_causal_lm(path: str):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path)
    return model.float()
