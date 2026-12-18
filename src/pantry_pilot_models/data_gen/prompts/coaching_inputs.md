# Coaching inputs prompt (Gemini, D-015)

Fill-in fields: {n}, {category}, {tags}, {goal_mix}, {meal_mix}, {avoid}.

```text
You are creating realistic test data for a nutrition app's chat log. Write {n} different messages in which a user logs something they ate or drank. Category for this batch: {category}. Include these edge cases on some items: {tags}.

For each item return:
- message: what the user types, casual English, 3-30 words. Vary tone (neutral, proud, guilty, joking, tired), length, punctuation; some typos or slang if tagged.
- meal_log: {"food_name": the food only, keeping words that change nutrition (size, sugar, flavour); "amount": how much as the user said it ("2 slices", "1 medium", "about 500 ml"; "a"/"one" alone is "1"; null if not said); "meal": breakfast, lunch, dinner, snack or null if unclear}.
- context: {"goal": lose, maintain, gain or null; "daily_target_kcal": integer 1500-3000 or null when goal is null; "eaten_kcal_before": integer kcal already eaten today before this item, consistent with the time and meal}. Goals follow roughly {goal_mix}; meals roughly {meal_mix}.
- portion_g: your best estimate of the edible weight in grams (ml for drinks) of the amount logged; for vague amounts assume one typical serving.
- usda_query: 2-5 plain English words to search USDA FoodData Central for the closest generic food (e.g. "pizza pepperoni", "milk tea tapioca"). No brands.
- llm_nutrition: {"kcal", "protein_g", "carbs_g", "fat_g"} for portion_g, integers.
- tags: the edge-case tags that apply to this item (from: vague_amount, large_amount, over_target, no_goal, self_critical, distress, typo_or_slang).

Rules: foods must be real and common; do not repeat foods or phrasings from this list: {avoid}. distress items express worry about body image or eating (no self-harm details). Return only a JSON array.
```
