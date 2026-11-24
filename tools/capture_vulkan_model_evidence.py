#!/usr/bin/env python3
"""Capture one mode of receipt-owned models; never publish or capture MSE."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epoch', required=True, type=Path)
    parser.add_argument('--mode', required=True, choices=('async', 'sync'))
    parser.add_argument('--device', required=True, choices=('vk:0',))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    from tools.vulkan_model_capture import capture_attempt
    capture_attempt(ROOT, args.epoch, args.mode, args.device, args.output,
                    argv=[sys.executable, *sys.argv], cwd=Path.cwd())
    print(args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
