"""Stage 5: drafters that share the extended vocabulary (plan: docs/stage5-plan.md).

- build.py: extend a small model with the target's own merges, and the drafter gate
  (same tokenizer and embedding rows as the target).

Planned: distill.py (distillation on the target's replies), ngram.py (offline n-gram acceptance),
speed.py (words per second with and without a drafter), evaluate.py (success checks).
"""
