import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parents[2]


def _resolve_path(env_name: str, default: Path) -> Path:
    """Resolve an env path against the project root so the API works from any CWD."""
    raw = os.getenv(env_name)
    if not raw:
        return default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (ROOT / path)


DATA_PATH = _resolve_path("DEMANDCAST_DATA",
                          ROOT / "data/raw/demand_history.csv")
ARTIFACT_DIR = _resolve_path("DEMANDCAST_ARTIFACTS", ROOT / "artifacts")
SIGNAL_PATH = _resolve_path("DEMANDCAST_SIGNALS",
                            ROOT / "data/raw/market_signals.jsonl")

# LLM providers (all optional). Without keys the local lexicon is used.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")
try:
    LLM_TIMEOUT = max(1, int(os.getenv("LLM_TIMEOUT", "30")))
except ValueError:
    LLM_TIMEOUT = 30
