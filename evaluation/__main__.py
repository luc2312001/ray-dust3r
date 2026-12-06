"""Run with python -m evaluation --config PATH."""
import argparse
import logging
import sys

from .config import load_config


def main():
    parser = argparse.ArgumentParser(description="Evaluate DUSt3R or paired predictions using a JSON config.",
                                     epilog="See evaluation/README.md for data keys, protocol and example configs.")
    parser.add_argument("--config", required=True, help="JSON config; paths are relative to that config file")
    parser.add_argument("--validate-only", action="store_true",
                        help="check configured paths and required fields without running a model or exporting")
    parser.add_argument("--verbose", action="store_true", help="include a traceback for fatal errors")
    parser.add_argument("--continue", "--resume", dest="resume", action="store_true",
                        help="resume an interrupted evaluation in the configured output directory")
    args = parser.parse_args()
    if args.resume and args.validate_only:
        parser.error("--continue cannot be combined with --validate-only")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        from .evaluator import evaluate
        config = load_config(args.config)
        return 0 if evaluate(config, validate_only=args.validate_only, resume=args.resume) else 1
    except (ValueError, OSError, ImportError, TypeError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if args.verbose:
            raise
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
