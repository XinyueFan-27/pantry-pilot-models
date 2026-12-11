# Intent data, batch 01 (train/val)

Saved prompt for D-010. Paste into Claude Code from the repo root. Plan:
`configs/intent_generation.yaml`. Format: `DECISIONS.md` D-008 and D-013.

> TODO before running: replace the two placeholders below with the exact PantryPilot
> system instruction and catalog (feature/v1 d458ecc, `app/chat.py`).

---

You are generating training data for a small model that parses chat messages for
PantryPilot, a diet-planning app. Write 100 examples to
`data/intent/raw/batch_01.jsonl`, one JSON object per line.

## The app's rules (the label must follow these exactly)

{{PANTRYPILOT_SYSTEM_INSTRUCTION}}

## Catalog

{{PANTRYPILOT_CATALOG_JSON}}

## Record format

```json
{"id": "intent-b01-001", "split": "train",
 "message": "<raw user text>",
 "context": {"today": "YYYY-MM-DD", "context_date": "YYYY-MM-DD",
             "timezone": "America/New_York", "plan_version": 3,
             "current_meals": [{"meal": "lunch", "recipe_id": "<catalog id>", "title": "<title>"}],
             "catalog": "<the catalog above, plus 0-3 user dishes>",
             "history": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]},
 "target": {"action": "...", "date": null, "meal": null, "recipe_id": null,
            "dish_name": null, "details": null, "food_name": null, "amount": null,
            "wants_adjust": null},
 "meta": {"batch": "batch_01", "generator": "<Claude model id> via Claude Code",
          "lang": "en", "tags": [], "reviewed": false}}
```

Write `catalog` in full on every line. `target` always has all 9 keys in this order.

## Mix for this batch

- Actions: replace 24, clarify 20, log_extra 20, custom_dish 18, summary 18.
- Language: en 60, zh 20, mixed 20 (zh/English code-switching in one message).
- Edge cases (floors; tags may overlap): relative_date 20, card_prefix 10, history 15,
  no_date 10, no_meal 8, typo 6, not_in_catalog 6, amount_units 6, wants_adjust 6,
  no_plan 5, past_date 4, multi_intent 4, off_topic 4.
- Vary `today` between 2026-11-01 and 2027-02-28 and vary weekdays.

## Quality rules

- Messages sound like real phone chat: short, casual, sometimes rude or vague.
- No two messages share a template; vary length, tone and wording.
- Relative dates resolve against `context.today`; check the weekday arithmetic.
- `recipe_id` is null or an id from that line's `catalog`.
- Never write messages that shame body size or push extreme dieting.
- When done, print the counts per action, language and tag.
