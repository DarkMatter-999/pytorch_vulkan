#!/usr/bin/env python3
"""Connected-model validation against the ACTIVE schema-2 current model envelope.

Default: strict offline validation (integrity + CPU semantic replay, wrapper-first)
of the active current model. --provenance PATH selects an explicit candidate pointer
view of already-present immutable objects. --coverage PATH is an explicitly labeled
HISTORICAL replay of a schema-1 model document; it never satisfies current-release
validation. --live --mode {async,sync} additionally qualifies the loaded runtime
against the current schema-2 envelope (one execution mode per process).
"""
import argparse
from contextlib import contextmanager
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT
SIDECAR = "docs/vulkan_bootstrap_provenance.json"
# Only argparse/json/os/sys/pathlib are imported before arguments are parsed, so
# --help stays independent of Torch, the backend and every semantic helper.


def _parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--provenance", type=Path,
                        help="explicit candidate schema-2 pointer view (default: active current pointer)")
    source.add_argument("--coverage", type=Path,
                        help="explicit HISTORICAL schema-1 model document replay; never current-release evidence")
    parser.add_argument("--live", action="store_true",
                        help="also qualify the loaded runtime for --mode against the current schema-2 envelope")
    parser.add_argument("--mode", choices=("async", "sync"),
                        help="execution mode for --live (launch with matching PYTORCH_VULKAN_ASYNC_EXECUTION)")
    return parser


def _import_path():
    # Direct-script invocation puts tools/, not the repository, first on sys.path.
    for path in (str(REPO_ROOT), str(ROOT / "tests/python")):
        if path not in sys.path:
            sys.path.insert(0, path)


@contextmanager
def _release_environment():
    previous = os.environ.get("VULKAN_EVIDENCE_RELEASE")
    os.environ["VULKAN_EVIDENCE_RELEASE"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("VULKAN_EVIDENCE_RELEASE", None)
        else:
            os.environ["VULKAN_EVIDENCE_RELEASE"] = previous


def _wrapper_first(root):
    """Validate the receipt-owned artifact identity and register the backend.

    Runs before any semantic helper can replay CPU autograd in this process. This
    historical-replay boundary has no current candidate; the epoch's receipt is the
    sole loaded-identity authority.
    """
    import importlib
    from tools import vulkan_build_receipt as receipts, vulkan_epoch as epochs

    epoch = epochs.load_epoch(root)
    if epoch is None:
        raise ValueError("current qualification epoch missing; wrapper identity unavailable")
    receipt = epoch["build_receipt"]
    with _release_environment():
        receipts.validate_receipt(receipt, root, release=True)
        wrapper = importlib.import_module("pytorch_vulkan")
        receipts.verify_loaded(receipt, wrapper._C.__file__, wrapper.__file__)


def _historical(path, root):
    import importlib

    _wrapper_first(root)
    # Imported only after the loaded-identity check: semantic helpers can run CPU
    # autograd, which must follow wrapper registration in a shared process.
    models = importlib.import_module("composed_matmul_evidence")
    try:
        document = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"missing/invalid historical model document: {path}") from error
    models.validate_composed_evidence(document, root)
    print(f"Connected models: {len(document['records'])} records validated "
          "(HISTORICAL schema-1 CPU replay only; NOT current-release evidence: "
          "integrity=not-checked cpu_semantic=ok live=not-run)")


def _current(args, root):
    provenance = args.provenance if args.provenance is not None else root / SIDECAR
    if args.live:
        from tools.vulkan_bootstrap_integrity import load_candidate
        from tools.vulkan_model_qualification import qualify_live
        # load_candidate accepts only schema 2; live never reads schema 1 or history.
        candidate = load_candidate(root, provenance)
        result = qualify_live(root, candidate, args.mode)
        claim = f"integrity=ok cpu_semantic=ok live={args.mode}-ok"
    else:
        from tools.validate_vulkan_bootstrap_provenance import validate_file
        result = validate_file(provenance, root, require_schema=2, level="offline")
        claim = "integrity=ok cpu_semantic=ok live=not-run"
    models = sum(selection["models"] for selection in result["records"].values())
    print(f"Connected models: {models} records validated (current schema 2; {claim}; "
          f"model {result['model_content_id']}; {result['elapsed_seconds']:.1f}s)")


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.live and args.coverage is not None:
        parser.error("--live requires the current schema-2 envelope and rejects --coverage")
    if args.live and args.mode is None:
        parser.error("--live requires --mode {async,sync}")
    if args.mode is not None and not args.live:
        parser.error("--mode is valid only with --live")
    try:
        _import_path()
        if args.coverage is not None:
            _historical(args.coverage, ROOT)
        else:
            _current(args, ROOT)
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f"composed model validation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
