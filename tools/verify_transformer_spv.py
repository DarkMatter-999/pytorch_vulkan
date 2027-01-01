#!/usr/bin/env python3
"""Check that transformer_spv.h matches a fresh compile of transformer.comp.

    python tools/verify_transformer_spv.py            # verify
    python tools/verify_transformer_spv.py --write    # regenerate
"""
import hashlib
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/vulkan/shaders/glsl/transformer.comp"
HEADER = ROOT / "src/vulkan/shaders/generated/transformer_spv.h"
MANIFEST = ROOT / "src/vulkan/shaders/generated/transformer_spv.sha256"


def build():
    with tempfile.TemporaryDirectory() as directory:
        binary = pathlib.Path(directory) / "transformer.spv"
        subprocess.run(["glslc", "-Os", "-o", str(binary), str(SOURCE)], check=True)
        data = binary.read_bytes()
    words = [int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4)]
    rows = "".join("    " + ", ".join(f"0x{w:08x}U" for w in words[i:i + 8]) + ",\n"
                   for i in range(0, len(words), 8))
    header = ("#pragma once\n#include <cstddef>\n#include <cstdint>\n"
              "namespace vulkan_transformer_shader {\ninline constexpr uint32_t kCode[] = {\n"
              f"{rows}}};\ninline constexpr std::size_t kCodeSize = sizeof(kCode);\n}}\n")
    manifest = (f"source_sha256={hashlib.sha256(SOURCE.read_bytes()).hexdigest()}\n"
                f"spirv_sha256={hashlib.sha256(data).hexdigest()}\n"
                f"header_sha256={hashlib.sha256(header.encode()).hexdigest()}\n")
    return header, manifest


def main(argv):
    header, manifest = build()
    if "--write" in argv:
        HEADER.write_text(header, encoding="ascii")
        MANIFEST.write_text(manifest, encoding="ascii")
    elif HEADER.read_text(encoding="ascii") != header or MANIFEST.read_text(encoding="ascii") != manifest:
        raise SystemExit("transformer shader artifacts are stale: rerun with --write")
    print("transformer shader contract=ok")


if __name__ == "__main__":
    main(sys.argv[1:])
