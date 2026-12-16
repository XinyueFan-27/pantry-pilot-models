# Intent data, batch 10 (test)

Saved prompt for D-010. Plan: `configs/intent_generation.yaml`. Format: `DECISIONS.md` D-008
and D-013. The app rules, extra labeling rules, record format, mix and quality rules are the
same as `batch_01.md`; read that file first. Only the differences are listed here.

---

You are generating training data for a small model that parses chat messages for
PantryPilot. Write 100 new examples for batch 10.

## How to write them

Write one compact spec per line to `data/intent/specs/batch_10.jsonl` (keys are listed in
`data_gen/expand_batch.py`), then expand and check:

```bash
uv run python -m pantry_pilot_models.data_gen.expand_batch \
    data/intent/specs/batch_10.jsonl data/intent/raw/batch_10.jsonl --split test
uv run python -m pantry_pilot_models.data_gen.validate_intents \
    data/intent/raw/batch_10.jsonl --seen data/intent/clean/*.jsonl
```

Use date expressions (`+1`, `wd:fri`, `nw:mon`, `lw:wed`) for relative dates so the script
does the calendar arithmetic. Fix every error, duplicate and mix warning and rerun.

## Batch-specific

- `split`: `test`. Every example in this batch must be reviewed by hand before it is used (D-011); `meta.reviewed` stays false until then.
- Focus: held-out test set: fresh phrasings, no templates reused from batches 01-09.
- Mix: same as batch_01 (replace 24, clarify 20, log_extra 20, custom_dish 18, summary 18;
  en 60, zh 20, mixed 20; same tag floors).
- Do not reuse a message or a template from earlier batches; the validator rejects exact
  duplicates after normalization, and near-duplicates must be rewritten by hand.

## Labeling rules confirmed by Melody (2026-12-16)

- Fix misspelled food names in labels (`chiken alfredo` -> `chicken alfredo`).
- `replace` without an explicit meal slot: `meal` is null.
- "Can I have ..." is `custom_dish`; only an explicit swap ("swap", "replace", "换成") is
  `replace`. A swap to a dish not in the catalog is `clarify`.
- Questions about long-ago history with no specific date ("last thanksgiving", "去年夏天")
  are `clarify`; a specific recent date ("what was the plan on 12/20") is `summary`.
- `summary` leaves `meal` null even when the user names a meal.
- Bare weekdays mean the next one after today; "下周X" and "next <weekday>" mean that day in
  the following Monday-start week. Avoid an English "next <weekday>" when it is ambiguous.
