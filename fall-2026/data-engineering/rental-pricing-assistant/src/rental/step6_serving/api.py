"""The web API: the company's software sends requests here and gets answers back.

  uv run uvicorn rental.step6_serving.api:app --port 8000
  POST /v1/estimate   listing, night, snapshot day, price, currency -> booking probability
  POST /v1/suggest    listing, night, snapshot day -> suggested price
  GET  /health        the process is alive
  GET  /ready         the model is loaded and requests can be answered

Pydantic checks the shape of every request (types, a positive price, a 3-letter currency) and
answers 422 on its own; the service then refuses what the model cannot answer (a night outside
1-59 days ahead, an unknown currency: 422; a day with no snapshot: 404; a night the calendar
already shows as taken: 409).
"""
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rental.step0_setup.config import load_config
from rental.step6_serving.serving import RequestError

MAX_PRICE = load_config().serve["max_request_price"]


class EstimateRequest(BaseModel):
    listing_id: str = Field(min_length=1, max_length=64, examples=["L0001"])
    night: date = Field(examples=["2026-11-20"])
    snapshot_date: date = Field(examples=["2026-11-08"])
    price: float = Field(gt=0, le=MAX_PRICE, examples=[120.0])
    currency: str = Field(pattern=r"^[A-Za-z]{3}$", examples=["EUR"])


class SuggestRequest(BaseModel):
    listing_id: str = Field(min_length=1, max_length=64, examples=["L0001"])
    night: date = Field(examples=["2026-11-20"])
    snapshot_date: date = Field(examples=["2026-11-08"])


def create_app(server=None, cfg=None) -> FastAPI:
    """server: an already built Server (tests); otherwise the model is loaded at startup."""

    # Load the model once when the service starts, and let it go when the service stops.
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if server is not None:
            app.state.server = server
        else:
            from rental.step6_serving.predictor import load_server        # loads PyTorch only when serving
            app.state.server = load_server(cfg or load_config())
        yield
        app.state.server = None                             # graceful shutdown: drop the model

    app = FastAPI(title="Rental pricing assistant", lifespan=lifespan)

    # A request the service refuses becomes an HTTP error with its reason (422, 404 or 409).
    @app.exception_handler(RequestError)
    async def refused(request: Request, exc: RequestError):
        return JSONResponse(status_code=exc.status, content={"detail": str(exc)})

    # Is the process running?
    @app.get("/health")
    def health():
        return {"status": "alive"}

    # Is the model loaded and ready to answer?
    @app.get("/ready")
    def ready(request: Request):
        srv = getattr(request.app.state, "server", None)
        if srv is None:
            raise HTTPException(503, "model not loaded")
        return {"status": "ready", "model_version": srv.version}

    # The booking probability for a listing, a night and a price.
    @app.post("/v1/estimate")
    def estimate(body: EstimateRequest, request: Request):
        return request.app.state.server.estimate(body.listing_id, body.night, body.snapshot_date,
                                                 body.price, body.currency)

    # A suggested price for a listing and a night.
    @app.post("/v1/suggest")
    def suggest(body: SuggestRequest, request: Request):
        return request.app.state.server.suggest(body.listing_id, body.night, body.snapshot_date)

    return app


app = create_app()
