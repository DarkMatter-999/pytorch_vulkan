#!/usr/bin/env python3
"""Compile the elementwise math shader and emit its checked-in header and manifest.

With --check, compare the checked-in artifacts instead of writing them.
"""
import argparse
import hashlib
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/vulkan/shaders/glsl/elementwise.comp"
HEADER = ROOT / "src/vulkan/shaders/generated/elementwise_spv.h"
MANIFEST = ROOT / "src/vulkan/shaders/generated/elementwise_spv.sha256"


def build(compiler):
    with tempfile.TemporaryDirectory(prefix="elementwise-spv-") as directory:
        binary = pathlib.Path(directory) / "elementwise.spv"
        subprocess.run([compiler, "-Os", "-o", str(binary), str(SOURCE)], check=True)
        data = binary.read_bytes()
    words = [int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4)]
    lines = ["#pragma once\n#include <cstddef>\n#include <cstdint>\n",
             "namespace vulkan_elementwise_shader { inline constexpr uint32_t kCode[] = {\n"]
    for i in range(0, len(words), 8):
        lines.append("    " + ", ".join(f"0x{x:08x}U" for x in words[i:i + 8]) + ",\n")
    lines.append("}; inline constexpr std::size_t kCodeSize = sizeof(kCode); }\n")
    header = "".join(lines).encode("ascii")
    manifest = (f"source_sha256={hashlib.sha256(SOURCE.read_bytes()).hexdigest()}\n"
                f"header_sha256={hashlib.sha256(header).hexdigest()}\n").encode("ascii")
    return header, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glslc", default="glslc")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    header, manifest = build(args.glslc)
    if not args.check:
        HEADER.write_bytes(header)
        MANIFEST.write_bytes(manifest)
    elif HEADER.read_bytes() != header or MANIFEST.read_bytes() != manifest:
        raise SystemExit("elementwise shader artifacts are stale; regenerate explicitly")
    print("elementwise shader integrity=ok")


if __name__ == "__main__":
    main()
