import os

# LiteLLM reads this setting at import time, before the CLI runs.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
