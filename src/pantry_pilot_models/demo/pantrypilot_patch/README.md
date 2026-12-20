# PantryPilot demo patch (D-023)

Applies to the PantryPilot team repository at `feature/v1` (0b8bac1). Kept here so the demo can be
rebuilt; it is never pushed to the team repository.

    cd ~/pantry-pilot/pantry-pilot
    git checkout -b demo/small-models feature/v1
    git am /path/to/pantry-pilot-models/src/pantry_pilot_models/demo/pantrypilot_patch/0001-*.patch

What it changes: `app/local_coach.py` (new) and two hooks in `app/chat.py`.
- After an off-plan food draft (`log_extra`) is ready, Avo's text starts with the local coaching
  model's comment and suggestion (`POST /coach` on the gateway).
- A message the intent model cannot route that matches a nutrition card gets the card's
  explanation and tip as a plain reply (`POST /retrieve`), with no "Myth" label or source.
- Off unless `PANTRY_LOCAL_COACH=1`; any gateway error keeps PantryPilot's normal reply.
