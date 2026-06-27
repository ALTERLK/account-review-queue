"""Local scoring demo. Threshold referrals are not the monthly quota policy."""

from typing import Annotated

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, create_model

from core import CATEGORICAL, NUMERIC, ROOT, load_ranker, predict

Number = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-1e10, le=1e10)]
Token = Annotated[str, Field(min_length=1, max_length=64, pattern=r"\S")]
Application = create_model(
    "Application",
    __config__=ConfigDict(extra="forbid"),
    **{key: (Number, ...) for key in NUMERIC},
    **{key: (Token, ...) for key in CATEGORICAL},
)


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[Application] = Field(min_length=1, max_length=512)


def make_app(folder=ROOT / "artifacts"):
    bst, meta = load_ranker(folder)
    app = FastAPI(title="Review queue", version="1.0")
    version = meta["model_sha256"][:12]

    @app.get("/health")
    def health():
        return {"ready": True, "model": version, "trained_months": meta["train_months"]}

    @app.post("/score")
    def score(batch: Batch):
        frame = pd.DataFrame([r.model_dump() for r in batch.rows])
        unknown = {
            col: int((~frame[col].isin(meta["levels"][col])).sum())
            for col in CATEGORICAL
        }
        preds = predict(bst, meta, frame)
        return {
            "model": version,
            "unknown_categories": unknown,
            "policy": "frozen_validation_cut",
            "results": [
                {
                    "risk_score": float(s),
                    "send_to_review": bool(s >= meta["frozen_cut"]),
                }
                for s in preds
            ],
        }

    return app


app = make_app()
