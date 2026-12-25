#!/usr/bin/env python3
"""Compile the elementwise, select and integer shaders and emit their headers and manifests.

With --check, compare the checked-in artifacts instead of writing them.
"""
import argparse
import hashlib
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
GLSL = ROOT / "src/vulkan/shaders/glsl"
GENERATED = ROOT / "src/vulkan/shaders/generated"
SHADERS = ("elementwise", "select", "integer")


def build(compiler, name):
    source = GLSL / f"{name}.comp"
    with tempfile.TemporaryDirectory(prefix=f"{name}-spv-") as directory:
        binary = pathlib.Path(directory) / f"{name}.spv"
        subprocess.run([compiler, "-Os", "-o", str(binary), str(source)], check=True)
        data = binary.read_bytes()
    words = [int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4)]
    lines = ["#pragma once\n#include <cstddef>\n#include <cstdint>\n",
             f"namespace vulkan_{name}_shader {{ inline constexpr uint32_t kCode[] = {{\n"]
    for i in range(0, len(words), 8):
        lines.append("    " + ", ".join(f"0x{x:08x}U" for x in words[i:i + 8]) + ",\n")
    lines.append("}; inline constexpr std::size_t kCodeSize = sizeof(kCode); }\n")
    header = "".join(lines).encode("ascii")
    manifest = (f"source_sha256={hashlib.sha256(source.read_bytes()).hexdigest()}\n"
                f"header_sha256={hashlib.sha256(header).hexdigest()}\n").encode("ascii")
    return header, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glslc", default="glslc")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name in SHADERS:
        header, manifest = build(args.glslc, name)
        header_path = GENERATED / f"{name}_spv.h"
        manifest_path = GENERATED / f"{name}_spv.sha256"
        if not args.check:
            header_path.write_bytes(header)
            manifest_path.write_bytes(manifest)
        elif header_path.read_bytes() != header or manifest_path.read_bytes() != manifest:
            raise SystemExit(f"{name} shader artifacts are stale; regenerate explicitly")
        print(f"{name} shader integrity=ok")


if __name__ == "__main__":
    main()
