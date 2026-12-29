"""Entry point: run the embedder server over a Unix domain socket (or TCP).

    python -m embedder.server --model /path/to/e5 --uds /run/embedder/embed.sock
    python -m embedder.server --model /path/to/e5 --host 127.0.0.1 --port 8021

Config falls back to env vars (EMBEDDER_MODEL_PATH / EMBEDDER_DEVICE / ...), so
the launch script can drive it entirely from the environment.
"""

import argparse
import logging
import os
import sys

import uvicorn

from .app import create_app


def _env(name, default=None):
    v = os.getenv(name)
    return v if v is not None and v != "" else default


def _truthy(v) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "on"}


def main(argv=None):
    p = argparse.ArgumentParser("embedder_server")
    p.add_argument("--model", default=_env("EMBEDDER_MODEL_PATH"))
    p.add_argument("--pooling", default=_env("EMBEDDER_POOLING", "mean"))
    p.add_argument("--max-length", type=int, default=int(_env("EMBEDDER_MAX_LENGTH", "512")))
    p.add_argument("--fp16", default=_env("EMBEDDER_USE_FP16", "1"))
    p.add_argument("--device", default=_env("EMBEDDER_DEVICE", "cuda:0"))
    p.add_argument(
        "--devices",
        default=_env("EMBEDDER_DEVICES"),
        help="comma-separated devices for data-parallel serving replicas",
    )
    p.add_argument("--uds", default=_env("EMBEDDER_UDS"))
    p.add_argument("--host", default=_env("EMBEDDER_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(_env("EMBEDDER_PORT", "8021")))
    p.add_argument("--log-level", default=_env("EMBEDDER_LOG_LEVEL", "info"))
    args = p.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    if not args.model:
        print("embedder_server: --model / EMBEDDER_MODEL_PATH is required", file=sys.stderr)
        return 2

    devices = (
        tuple(value.strip() for value in args.devices.split(",") if value.strip())
        if args.devices
        else None
    )
    app = create_app(
        model_path=args.model, pooling=args.pooling, max_length=args.max_length,
        use_fp16=_truthy(args.fp16), device=args.device, devices=devices,
        eager_load=True,
    )

    if args.uds:
        os.makedirs(os.path.dirname(os.path.abspath(args.uds)), exist_ok=True)
        # Stale socket from a previous crash would make uvicorn's bind fail.
        try:
            if os.path.exists(args.uds):
                os.unlink(args.uds)
        except OSError:
            pass
        logging.getLogger("embedder_server").info("serving on unix:%s", args.uds)
        uvicorn.run(app, uds=args.uds, log_level=args.log_level)
    else:
        logging.getLogger("embedder_server").info("serving on %s:%d", args.host, args.port)
        uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
