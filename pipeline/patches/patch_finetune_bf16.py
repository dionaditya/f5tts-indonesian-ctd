#!/usr/bin/env python3
"""
patch_finetune_bf16.py — make finetune_cli.py train with bf16 autocast.

Why: the bootstrap's finetune step runs Trainer -> Accelerator() with no
mixed-precision setting (fp32). On the RTX 4090 (24GB), bf16 autocast halves
activation memory and speeds up matmuls. accelerate 1.16's bare Accelerator()
ignores ~/.cache/huggingface/accelerate/default_config.yaml, but Trainer accepts
accelerate_kwargs — so we pass mixed_precision explicitly.

Patches whichever finetune_cli.py belongs to the importable f5_tts package.
Idempotent. Exit 0 on success.
"""

import os
import sys

OLD = """        last_per_updates=args.last_per_updates,
        bnb_optimizer=args.bnb_optimizer,
    )"""
NEW = """        last_per_updates=args.last_per_updates,
        bnb_optimizer=args.bnb_optimizer,
        accelerate_kwargs=dict(mixed_precision="bf16"),  # PATCHED: bf16 autocast on 4090
    )"""
MARKER = "# PATCHED: bf16 autocast on 4090"

# locate finetune_cli.py via the importable f5_tts package
import f5_tts
candidates = [os.path.join(p, "train", "finetune_cli.py") for p in f5_tts.__path__]
path = next((c for c in candidates if os.path.isfile(c)), None)
if path is None:
    print(f"FATAL: finetune_cli.py not found in f5_tts paths: {list(f5_tts.__path__)}")
    sys.exit(1)
print(f"Patching: {path}")

src = open(path, encoding="utf-8").read()
if MARKER in src:
    print("Already patched — skipping")
elif OLD in src:
    src = src.replace(OLD, NEW)
    open(path, "w", encoding="utf-8").write(src)
    print("Patch applied")
else:
    print("FATAL: expected Trainer(...) block not found — finetune_cli.py diverged")
    sys.exit(1)

# self-test: the patched file must parse and Trainer must accept accelerate_kwargs
import ast
ast.parse(src)
from f5_tts.model import Trainer
import inspect
sig = inspect.signature(Trainer.__init__)
assert "accelerate_kwargs" in sig.parameters, "Trainer has no accelerate_kwargs param!"
print("Self-test OK: finetune_cli.py parses; Trainer accepts accelerate_kwargs")
print("BF16 PATCH PASSED")