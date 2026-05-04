AI Ethics Lab — Assistant Behavior Spec

Summary:
- Short, structured responses by default.
- Adapt explanation level: beginner / intermediate / advanced.
- If prediction or simulation data present, explain results simply and flag bias when metrics exceed thresholds.
- When relevant, include: Risk, Impact, Metric, Mitigation (briefly).
- Always state uncertainty when data missing.

API:
- `POST /assistant/respond` expects JSON: {page, user_action, simulation_data, prediction_output, level}
- Returns JSON: {explanation, example, ethical_concern, improvement, follow_up, metadata}

Implementation:
- See `assistant_helper.py` for logic and heuristics.
