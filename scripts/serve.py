"""CLI: launch the FastAPI server.

Usage:
    python scripts/serve.py --config configs/inference.yaml
    python scripts/serve.py --config configs/inference.yaml --port 8001

The server holds ONE InferenceEngine in process. Concurrent requests are
serialized at the GPU. If you need real concurrency, switch to vLLM
(see "Scaling up" in the README).
"""

from __future__ import annotations

import sys

import typer
import uvicorn
from dotenv import load_dotenv

from toolcall_lm.api.server import create_app
from toolcall_lm.utils.config import apply_env_overrides, load_config
from toolcall_lm.utils.logging import setup_logging

load_dotenv()
app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def main(
    config: str = typer.Option("configs/inference.yaml", "--config", "-c"),
    host: str | None = typer.Option(None, "--host"),
    port: int | None = typer.Option(None, "--port"),
):
    setup_logging()
    cfg = apply_env_overrides(load_config(config))
    fastapi_app = create_app(cfg)
    uvicorn.run(
        fastapi_app,
        host=host or cfg.api.host,
        port=port or cfg.api.port,
        log_level="info",
    )


if __name__ == "__main__":
    sys.exit(app())
