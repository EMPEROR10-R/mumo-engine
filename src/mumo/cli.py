"""Command-line tools and a small localhost JSON analysis service."""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional, Sequence

from mumo_compare import compare as compare_data
from mumo_compare import report as report_data
from mumo_framework import _prompt_alpha

from . import __version__, analyze_dataset, benchmark, guide, list_formulas
from .connectors import connect_data


def _reject_json_constant(value: str) -> None:
    raise ValueError("non-finite JSON constants are not allowed: {}".format(value))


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
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self._json_response(400, {"error": "Content-Length is required"})
            return
        try:
            length = int(raw_length)
        except (TypeError, ValueError):
            self._json_response(400, {"error": "invalid Content-Length"})
            return
        max_body = getattr(self.server, "mumo_max_body", 10 * 1024 * 1024)
        if length <= 0:
            self._json_response(400, {"error": "request body must not be empty"})
            return
        if length > max_body:
            self._json_response(413, {"error": "request body exceeds the configured limit"})
            return
        try:
            timeout = getattr(self.server, "mumo_timeout", None)
            if timeout is not None:
                self.connection.settimeout(timeout)
            body = self.rfile.read(length)
            payload = json.loads(
                body.decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
            if not isinstance(payload, dict):
                raise TypeError("JSON request must be an object")
            data = payload.get("data")
            if not isinstance(data, list):
                raise TypeError("JSON request must contain a numeric data list")
            for boolean_name in ("compare_standard", "strict"):
                if boolean_name in payload and not isinstance(payload[boolean_name], bool):
                    raise TypeError("{} must be a boolean".format(boolean_name))
            result = analyze_dataset(
                data,
                k=payload.get("k"),
                alpha=payload.get("alpha"),
                beta=payload.get("beta"),
                gamma=payload.get("gamma"),
                compare_standard=bool(payload.get("compare_standard", False)),
                strict=bool(payload.get("strict", False)),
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


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    max_body: int = 10 * 1024 * 1024,
    timeout: Optional[float] = None,
) -> ThreadingHTTPServer:
    """Create the local JSON analysis server without starting it."""
    if isinstance(max_body, bool) or not isinstance(max_body, int):
        raise TypeError("max_body must be an integer")
    if max_body <= 0:
        raise ValueError("max_body must be positive")
    server = ThreadingHTTPServer((host, port), _AnalysisHandler)
    server.mumo_max_body = max_body  # type: ignore[attr-defined]
    server.mumo_timeout = timeout  # type: ignore[attr-defined]
    return server


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mumo-engine")
    commands = parser.add_subparsers(dest="command", required=True)
    guide_parser = commands.add_parser("guide", help="print quickstart information")
    guide_parser.add_argument("--topic", choices=("r", "enterprise"))
    commands.add_parser("formulas", help="list active formula notation")
    benchmark_parser = commands.add_parser("benchmark", help="benchmark primary formulas")
    benchmark_parser.add_argument("--rows", type=int, default=100_000)
    analyze_parser = commands.add_parser("analyze", help="analyze a numeric dataset")
    source_group = analyze_parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--data", help="comma- or whitespace-separated numbers")
    source_group.add_argument("--file", help="CSV/TSV/JSONL/TXT file path")
    analyze_parser.add_argument("--column", help="named column")
    analyze_parser.add_argument("--k", type=int)
    analyze_parser.add_argument("--alpha", type=float)
    analyze_parser.add_argument("--beta", type=float)
    analyze_parser.add_argument("--gamma", type=float)
    analyze_parser.add_argument("--compare-standard", action="store_true")
    analyze_parser.add_argument("--strict", action="store_true")
    analyze_parser.add_argument("--json", action="store_true", dest="as_json")
    compare_parser = commands.add_parser("compare", help="compare Mumo and standard statistics")
    compare_source = compare_parser.add_mutually_exclusive_group(required=True)
    compare_source.add_argument("--data", help="comma- or whitespace-separated numbers")
    compare_source.add_argument("--file", help="supported data file path")
    compare_parser.add_argument("--column", help="named column")
    compare_parser.add_argument("--k", type=int)
    compare_parser.add_argument("--alpha", type=float)
    compare_parser.add_argument("--gamma", type=float)
    compare_parser.add_argument("--stability", action="store_true")
    compare_parser.add_argument("--bootstrap-samples", type=int, default=200)
    compare_parser.add_argument("--seed", type=int, default=1729)
    compare_parser.add_argument("--json", action="store_true", dest="as_json")
    report_parser = commands.add_parser("report", help="print a readable comparison report")
    report_source = report_parser.add_mutually_exclusive_group(required=True)
    report_source.add_argument("--data", help="comma- or whitespace-separated numbers")
    report_source.add_argument("--file", help="supported data file path")
    report_parser.add_argument("--column", help="named column")
    report_parser.add_argument("--k", type=int)
    report_parser.add_argument("--alpha", type=float)
    report_parser.add_argument("--gamma", type=float)
    report_parser.add_argument("--technical", action="store_true")
    report_parser.add_argument("--stability", action="store_true")
    report_parser.add_argument("--bootstrap-samples", type=int, default=200)
    report_parser.add_argument("--seed", type=int, default=1729)
    serve_parser = commands.add_parser("serve", help="start a localhost JSON API")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--max-body", type=int, default=10 * 1024 * 1024)
    serve_parser.add_argument("--timeout", type=float)
    return parser


def _parse_inline_data(text: str) -> list:
    tokens = text.replace(",", " ").split()
    return [float(token) for token in tokens]


def main(argv: Optional[Sequence[str]] = None) -> int:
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
        try:
            if args.data is not None:
                values = _parse_inline_data(args.data)
            else:
                if not args.column:
                    raise SystemExit("--column is required when analyzing a file")
                values = list(connect_data(args.file, column=args.column))
            alpha = args.alpha
            if (
                alpha is None
                and not args.as_json
                and sys.stdin.isatty()
            ):
                alpha = _prompt_alpha()
            result = analyze_dataset(
                values,
                k=args.k,
                alpha=alpha,
                beta=args.beta,
                gamma=args.gamma,
                compare_standard=args.compare_standard,
                strict=args.strict,
                explain=True,
            )
        except (SystemExit, TypeError, ValueError) as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
            return 1
        print(result.to_json() if args.as_json else result.executive_summary())
        return 0
    if args.command in ("compare", "report"):
        try:
            source = (
                _parse_inline_data(args.data)
                if args.data is not None
                else args.file
            )
            if args.command == "compare":
                output = compare_data(
                    source,
                    args.column,
                    args.k,
                    args.alpha,
                    args.gamma,
                    args.stability,
                    args.bootstrap_samples,
                    args.seed,
                )
                print(json.dumps(output, indent=2, sort_keys=True) if args.as_json else output)
            else:
                print(report_data(
                    source,
                    args.column,
                    args.k,
                    args.alpha,
                    args.gamma,
                    technical=args.technical,
                    stability=args.stability,
                    bootstrap_samples=args.bootstrap_samples,
                    seed=args.seed,
                ))
        except (OSError, TypeError, ValueError) as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
            return 1
        return 0
    if args.command == "serve":
        loopback = args.host in ("127.0.0.1", "localhost", "::1")
        if not loopback:
            print("WARNING: no authentication is enabled; do not expose this service.", file=sys.stderr)
        server = create_server(
            args.host,
            args.port,
            max_body=args.max_body,
            timeout=args.timeout,
        )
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
