"""Settings read from environment variables (and a local .env file, if present)."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str = ""            # empty -> in-memory storage (fine for local dev and tests)
    db_name: str = "fraud"
    db_timeout_ms: int = 2000         # how long to wait for MongoDB before giving up
    model_path: str = "ml/models/fraud_model_sparkov.pkl"          # from ml/notebooks/fraud_pipeline.ipynb
    thresholds_path: str = "ml/models/thresholds-sparkov.json"     # lgbm-v2: thresholds.json
    history_days: int = 30            # how far back customer history goes (agree with A)
    api_key: str = ""                 # empty -> no key needed (local dev); set it on the deployed API

    @property
    def use_mongo(self) -> bool:
        # .env.example ships with a "<user>:<password>" placeholder; treat that as "not configured"
        return bool(self.database_url) and "<" not in self.database_url


def get_settings() -> Settings:
    return Settings(
        database_url=os.getenv("DATABASE_URL", "").strip(),
        db_name=os.getenv("DB_NAME", "fraud"),
        db_timeout_ms=int(os.getenv("DB_TIMEOUT_MS", "2000")),
        model_path=os.getenv("MODEL_PATH", Settings.model_path),
        thresholds_path=os.getenv("THRESHOLDS_PATH", Settings.thresholds_path),
        history_days=int(os.getenv("HISTORY_DAYS", "30")),
        api_key=os.getenv("API_KEY", "").strip(),
    )
