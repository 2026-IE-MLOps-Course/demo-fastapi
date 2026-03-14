from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any, Dict

import yaml
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict


logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)


# ==========================================
# 1. Small config helpers
# ==========================================
def load_config(config_path: Path) -> Dict[str, Any]:
    """
    Load YAML config from disk.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file must load as a dictionary")

    return cfg


def require_section(cfg: Dict[str, Any], section_name: str) -> Dict[str, Any]:
    """
    Return a config section or fail fast.
    """
    if section_name not in cfg:
        raise ValueError(f"Missing required config section: {section_name}")

    section = cfg[section_name]
    if not isinstance(section, dict):
        raise ValueError(f"Config section '{section_name}' must be a dictionary")

    return section


def require_str(cfg: Dict[str, Any], key: str) -> str:
    """
    Return a required string value from a config section.
    """
    if key not in cfg:
        raise ValueError(f"Missing required config key: {key}")

    value = cfg[key]
    if not isinstance(value, str):
        raise ValueError(f"Config key '{key}' must be a string")

    return value


# ==========================================
# 2. The Data Contract
# ==========================================
class CustomerRequest(BaseModel):
    """
    Strict API contract.

    extra="forbid" means unexpected fields are rejected.
    Type hints mean wrong data types are rejected before our logic runs.
    """

    model_config = ConfigDict(extra="forbid")

    customer_id: str
    monthly_spend_eur: float
    support_tickets_last_30d: int
    late_payments_last_6m: int


class PredictionResponse(BaseModel):
    customer_id: str
    churn_score: int
    risk_label: str
    recommendation: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    api_version: str


# ==========================================
# 3. Demo scoring logic
# ==========================================
def score_customer(
    monthly_spend_eur: float,
    support_tickets_last_30d: int,
    late_payments_last_6m: int,
    rules_cfg: Dict[str, Any],
) -> tuple[int, str, str]:
    """
    Fake business-rule scorer that behaves like a tiny model.
    """
    score = 0

    if monthly_spend_eur < float(rules_cfg["low_spend_threshold"]):
        score += int(rules_cfg["low_spend_points"])

    if support_tickets_last_30d >= int(rules_cfg["high_tickets_threshold"]):
        score += int(rules_cfg["high_tickets_points"])

    if late_payments_last_6m >= int(rules_cfg["high_late_payments_threshold"]):
        score += int(rules_cfg["high_late_payments_points"])

    if score >= int(rules_cfg["high_risk_min_score"]):
        return (
            score,
            str(rules_cfg["high_risk_label"]),
            str(rules_cfg["high_risk_recommendation"]),
        )

    if score >= int(rules_cfg["medium_risk_min_score"]):
        return (
            score,
            str(rules_cfg["medium_risk_label"]),
            str(rules_cfg["medium_risk_recommendation"]),
        )

    return (
        score,
        str(rules_cfg["low_risk_label"]),
        str(rules_cfg["low_risk_recommendation"]),
    )


# ==========================================
# 4. Lifespan
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load config once at API startup.

    In the real project, this is also where we would load the trained model.
    """
    project_root = Path(__file__).resolve().parent
    config_path = project_root / "config.yaml"

    cfg = load_config(config_path)
    api_cfg = require_section(cfg, "api")

    app.state.config = cfg
    app.state.model_loaded = True
    app.state.api_version = require_str(api_cfg, "version")

    logger.info("Demo API startup complete")
    logger.info("Loaded config from %s", config_path)

    yield

    logger.info("Demo API shutdown complete")


# Load config once before creating app metadata
_PROJECT_ROOT = Path(__file__).resolve().parent
_CONFIG = load_config(_PROJECT_ROOT / "config.yaml")
_API_CFG = require_section(_CONFIG, "api")

app = FastAPI(
    title=require_str(_API_CFG, "title"),
    description=require_str(_API_CFG, "description"),
    version=require_str(_API_CFG, "version"),
    lifespan=lifespan,
)


# ==========================================
# 5. Endpoints
# ==========================================
@app.get("/", summary="Show basic API instructions")
def root() -> dict[str, str]:
    return {"message": "Use /docs, /health, or /predict"}


@app.get("/health", response_model=HealthResponse, summary="Check API health")
def health() -> HealthResponse:
    loaded = getattr(app.state, "model_loaded", False)
    api_version = getattr(app.state, "api_version", "unknown")

    return HealthResponse(
        status="ok" if loaded else "not_ready",
        model_loaded=loaded,
        api_version=api_version,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Generate a churn risk prediction",
)
def predict(payload: CustomerRequest) -> PredictionResponse:
    """
    Toy prediction endpoint.

    In the real project, this is where the API would call
    shared cleaning, validation, and inference modules.
    """
    cfg = getattr(app.state, "config", {})
    demo_logic_cfg = require_section(cfg, "demo_logic")
    problem_cfg = require_section(cfg, "problem")
    identifier_col = require_str(problem_cfg, "identifier_column")

    score, label, recommendation = score_customer(
        monthly_spend_eur=payload.monthly_spend_eur,
        support_tickets_last_30d=payload.support_tickets_last_30d,
        late_payments_last_6m=payload.late_payments_last_6m,
        rules_cfg=demo_logic_cfg,
    )

    customer_id = getattr(payload, identifier_col)

    return PredictionResponse(
        customer_id=customer_id,
        churn_score=score,
        risk_label=label,
        recommendation=recommendation,
    )