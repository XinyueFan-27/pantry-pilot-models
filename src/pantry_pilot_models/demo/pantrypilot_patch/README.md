# PantryPilot demo patch (D-023)

Applies to the PantryPilot team repository at `feature/v1` (0b8bac1). Kept here so the demo can be
rebuilt; it is never pushed to the team repository.

    cd ~/pantry-pilot/pantry-pilot
    git checkout -b demo/small-models feature/v1
    git am /path/to/pantry-pilot-models/src/pantry_pilot_models/demo/pantrypilot_patch/000*.patch

What it changes: `app/local_coach.py` (new) and two hooks in `app/chat.py`.
- After an off-plan food draft (`log_extra`) is ready, Avo's text starts with the local coaching
  model's comment and suggestion (`POST /coach` on the gateway).
- A message the intent model cannot route that matches a nutrition card gets the card's
  explanation and tip as a plain reply (`POST /retrieve`), with no "Myth" label or source.
- Patch 0004 (D-025) also sends the goal and a profile slice (diet style, allergens, excluded
  and disliked foods, liked proteins and foods, health flags, life stage, protein target and protein
  eaten today). Raw height, weight, age and sex are not sent.
- Patch 0007 (12/21, Melody's test): the dish check page gets a ✕ per line; a weight typed in a
  line's editor becomes that line's amount; line fixes are saved to the draft so the chat card uses them.
- Patch 0006 (D-023, 12/21) adds `MODEL_PROVIDER=hybrid` (intent local, other model calls on GLM),
  asks for ingredients and portion when a food is not found, and shows the gateway's `/support`
  opener before a follow-up question when the message shows distress.
- Patch 0005 (D-026) also sends `app`: today's next unlogged plan meal, the swaps replace-meal
  allows (with PantryPilot's taste score and whether it is the user's own recipe), pantry items and
  foods logged this week. The gateway picks one dish for the suggestion.
- Off unless `PANTRY_LOCAL_COACH=1`; any gateway error keeps PantryPilot's normal reply.

## Run the demo (Mac)

    # 1. Model gateway (this repo; needs models/mlx/* and data/rag/index/*)
    bash scripts/run_demo.sh
    # 2. PantryPilot (its folder, patch applied)
    DEMO_DB=state/demo.db MODEL_PROVIDER=hybrid PANTRY_SOFT_TARGETS=1 GLM_TEXT_MODEL=glm-4.7-flashx PANTRY_LOCAL_COACH=1 \
    PANTRY_USDA_FALLBACK=/path/to/pantry-pilot-models/data/coaching/usda_cache.json \
    python -m uvicorn app.main:create_app --factory --port 8000

Open http://127.0.0.1:8000/mobile (the green avocado app; `/` is the older desktop page) and
switch to Demo data in Me. `PANTRY_USDA_FALLBACK` is only needed while the USDA API is unreachable.

- **0008** (12/21): a logged food that names a meal ("早上吃了个香蕉") gets two buttons, *Log as breakfast*
  (records the planned meal as replaced, portion 0, undo restores it) or *Log as extra*; "还需要补多少蛋白粉" /
  "how much protein" is answered from targets, logs and remaining planned meals in code (25 g per scoop);
  each Avo reply shows a small line naming the models and data behind it (local intent, local coach,
  knowledge card, GLM estimate, USDA, code).

- **0009** (12/21, Melody): with `PANTRY_SOFT_TARGETS=1`, calorie, protein, meal-energy and portion-range
  checks warn instead of blocking any save (week plan, swap, chat dish, meal log); the warning names the day
  and the gap. Allergens, diet style, coverage, repetition and budget still block. Plan generation and
  auto-adjust still aim for the targets. The "Logged" message now states the balance from what is logged
  ("logged 105 kcal, about 2,495 of your 2,600 kcal left"), and the no-adjust note no longer says the
  opposite of what happened.

- **0010** (12/21): fixes a self-call in `logLabel` from 0008 that made Today show "Something went wrong" once any meal was logged.

- **0011** (12/21, Melody): "中午吃了咖喱猪排饭" with no amount skips the amount question and opens the same
  line-by-line estimate card a chat dish gets (GLM + USDA, one serving, editable via Edit lines); the card logs it as
  the named meal or as an extra, and Avo's local comment and suggestion follow (new `POST /api/chat/coach`).

- **0012** (12/21, Melody): "我晚饭想吃紫菜蛋花面可以吗" shows the estimate and Avo's local comment first, then the card asking whether to put it in the plan.
