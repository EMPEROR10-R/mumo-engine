"""Command-line tools and a small localhost JSON analysis service."""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional, Sequence

from . import __version__, analyze_dataset, benchmark, connect_data, guide, list_formulas


class _AnalysisHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/health":
            self.send_error(404)
            return
        self._json_response(200, {"status": "ok", "version": __version__})

    def do_POST(self) -> None:
        if self.path != "/analyze":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("request body must be between 1 byte and 1 MB")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                raise ValueError("JSON request must contain a numeric data list")
            result = analyze_dataset(
                payload["data"],
                k=payload.get("k"),
                alpha=payload.get("alpha"),
                beta=payload.get("beta"),
                gamma=payload.get("gamma"),
                explain=True,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            self._json_response(400, {"error": str(exc)})
            return
        self._json_response(200, result.to_dict())

    def _json_response(self, status: int, payload: Any) -> None:
        content = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, _format: str, *args: Any) -> None:
        return


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create the local JSON analysis server without starting its event loop."""
    return ThreadingHTTPServer((host, port), _AnalysisHandler)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mumo-engine")
    commands = parser.add_subparsers(dest="command", required=True)
    guide_parser = commands.add_parser("guide", help="print quickstart information")
    guide_parser.add_argument("--topic", choices=("r", "enterprise"))
    commands.add_parser("formulas", help="list active formula notation and imports")
    benchmark_parser = commands.add_parser("benchmark", help="benchmark primary formulas")
    benchmark_parser.add_argument("--rows", type=int, default=100_000)
    analyze_parser = commands.add_parser("analyze", help="analyze a numeric dataset")
    source_group = analyze_parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--data", help="comma- or whitespace-separated numbers")
    source_group.add_argument("--file", help="CSV/TSV/JSONL/TXT file path")
    analyze_parser.add_argument("--column", help="named column in a delimited file")
    analyze_parser.add_argument("--k", type=int)
    analyze_parser.add_argument("--alpha", type=float)
    analyze_parser.add_argument("--beta", type=float)
    analyze_parser.add_argument("--gamma", type=float)
    analyze_parser.add_argument("--json", action="store_true", dest="as_json")
    serve_parser = commands.add_parser("serve", help="start a localhost JSON API")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the mumo-engine command line."""
    args = _parser().parse_args(argv)
    if args.command == "guide":
        guide(args.topic)
        return 0
    if args.command == "formulas":
        list_formulas()
        return 0
    if args.command == "benchmark":
        print(json.dumps(benchmark(args.rows), indent=2, sort_keys=True))
        return 0
    if args.command == "analyze":
        if args.data is not None:
            tokens = args.data.replace(",", " ").split()
            values = [float(token) for token in tokens]
        else:
            if not args.column:
                raise SystemExit("--column is required when analyzing a file")
            values = (float(value) for value in connect_data(args.file, column=args.column))
        result = analyze_dataset(
            values,
            k=args.k,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            explain=True,
        )
        print(result.to_json() if args.as_json else result.executive_summary())
        return 0
    if args.command == "serve":
        server = create_server(args.host, args.port)
        print("Serving mumo-engine at http://{}:{}".format(*server.server_address))
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
