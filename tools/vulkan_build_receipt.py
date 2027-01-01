#!/usr/bin/env python3
"""Fresh, receipt-owned extension build and receipt validation.

A receipt proves, within the stated trust boundary, that the extension at a path
was produced by a build this tool created from an empty directory, configured
from the recorded source root with the recorded options, while the dependency
closure AND the external toolchain/Torch identities were unchanged. It does not
authenticate execution to a third party and cannot stop coordinated rewriting of
evidence, ledger and receipt together; git history and human review are the
backstop.

Never reuses an existing build directory: an unknown or pre-existing directory
cannot earn a receipt merely because ``cmake --build`` exits 0.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.vulkan_evidence_common import build_closure, digest, file_sha, hashes  # noqa: E402

TARGET = "pytorch_vulkan_python"
RECEIPT_KEYS = {
    "schema_version", "source_root", "build_dir", "configure_command", "build_command",
    "cache", "inputs", "toolchain", "torch", "extension", "package_source", "digest",
}
CACHE_KEYS = (
    "CMAKE_HOME_DIRECTORY", "CMAKE_BUILD_TYPE", "CMAKE_CXX_FLAGS", "CMAKE_CXX_COMPILER",
    "BUILD_PYTHON_EXTENSION", "Torch_DIR", "CMAKE_PREFIX_PATH", "Python3_EXECUTABLE",
    "pybind11_DIR", "CMAKE_GENERATOR", "Vulkan_GLSLC_EXECUTABLE",
    "Vulkan_GLSLANG_VALIDATOR_EXECUTABLE",
)
SHADER_PROFILE = Path("tmp/shader-profile-20261030-01/profile/usr")
# Shader tools resolved from the configured cache entries, not from a second PATH.
CACHE_SHADER_TOOLS = {"glslc": "Vulkan_GLSLC_EXECUTABLE",
                      "glslangValidator": "Vulkan_GLSLANG_VALIDATOR_EXECUTABLE"}
PATH_SHADER_TOOLS = ("spirv-val",)


def parse_cache(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in Path(path).read_text().splitlines():
        if not line or line.startswith(("#", "//")) or "=" not in line:
            continue
        key_type, value = line.split("=", 1)
        entries[key_type.split(":", 1)[0]] = value
    return entries


def default_options(root: Path) -> list[str]:
    """Explicit configuration for the project's ordinary Torch/pybind build."""
    import torch

    torch_cmake = Path(torch.__file__).resolve().parent / "share/cmake"
    options = [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_PYTHON_EXTENSION=ON",
        f"-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        f"-DCMAKE_PREFIX_PATH={torch_cmake}",
        f"-DPython3_EXECUTABLE={sys.executable}",
    ]
    try:
        import pybind11

        options.append(f"-Dpybind11_DIR={pybind11.get_cmake_dir()}")
    except ImportError:
        pass
    return options


def build_environment(root: Path) -> dict[str, str]:
    env = dict(os.environ)
    profile = Path(root) / SHADER_PROFILE
    if (profile / "bin").is_dir():
        env["PATH"] = f"{profile / 'bin'}:{env.get('PATH', '')}"
        env["LD_LIBRARY_PATH"] = f"{profile / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def _run(command, *, cwd, env):
    subprocess.run(command, cwd=cwd, env=env, check=True)


def _tool(path: str, search_path: str | None) -> dict:
    resolved = Path(shutil.which(path, path=search_path) or path).resolve()
    return {"path": str(resolved), "sha256": file_sha(resolved)}


def _version(command, env) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True,
                          env=env).stdout.splitlines()[0]


def _torch_package() -> Path:
    import torch

    return Path(torch.__file__).resolve().parent


def external_identity(cache: dict[str, str], env: dict[str, str]) -> dict:
    """Toolchain and Torch identities that feed the build from outside the tree.

    Shader tools come from the configured cache entries (what the build actually
    uses); only tools the cache does not name are resolved on the build PATH.
    """
    import torch

    search = env.get("PATH")
    cxx = _tool(cache["CMAKE_CXX_COMPILER"], search)
    cxx["version"] = _version([cache["CMAKE_CXX_COMPILER"], "--version"], env)
    package = _torch_package()
    libs = {p.name: file_sha(p) for p in sorted((package / "lib").glob("lib*.so*")) if p.is_file()}
    include = {p.relative_to(package / "include").as_posix(): file_sha(p)
               for p in sorted((package / "include").rglob("*")) if p.is_file()}
    shader_tools = {name: _tool(cache[key], search) for name, key in CACHE_SHADER_TOOLS.items()
                    if key in cache}
    for name in PATH_SHADER_TOOLS:
        if shutil.which(name, path=search):
            shader_tools[name] = _tool(name, search)
    return {
        "toolchain": {
            "cxx": cxx,
            "cmake_version": _version(["cmake", "--version"], env),
            "python": {"path": sys.executable, "version": sys.version.split()[0],
                       "sha256": file_sha(Path(sys.executable).resolve())},
            "shader_tools": shader_tools,
        },
        "torch": {"version": torch.__version__, "git_revision": str(torch.version.git_version),
                  "libs": libs, "include_digest": digest(include)},
    }


def extension_dependencies(extension: Path, env: dict[str, str]) -> dict[str, str]:
    ldd = subprocess.run(["ldd", str(extension)], capture_output=True, text=True, check=True,
                         env=env).stdout
    dependencies = {}
    for line in ldd.splitlines():
        if "=>" in line and "not found" not in line:
            target = line.split("=>", 1)[1].split("(")[0].strip()
            if target:
                dependencies[str(Path(target).resolve())] = file_sha(Path(target).resolve())
    return dependencies


def create_receipt(root: Path = ROOT, *, parent: Path | None = None, jobs: int = 2,
                   options: list[str] | None = None, runner=_run, probe=external_identity,
                   deps_probe=extension_dependencies, env: dict[str, str] | None = None) -> dict:
    """Configure and build in a brand-new directory; return the receipt."""
    root = Path(root).resolve()
    if not (root / "CMakeLists.txt").is_file():
        raise ValueError("source root has no CMakeLists.txt")
    parent = Path(parent) if parent is not None else root / "tmp/receipt-builds"
    parent.mkdir(parents=True, exist_ok=True)
    build_dir = parent / f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    if build_dir.exists():
        raise ValueError(f"receipt-owned build directory already exists: {build_dir}")
    env = env if env is not None else build_environment(root)
    options = list(options) if options is not None else default_options(root)
    closure = build_closure(root)
    before = hashes(root, closure)
    configure = ["cmake", "-S", str(root), "-B", str(build_dir), *options]
    build = ["cmake", "--build", str(build_dir), "--target", TARGET, f"-j{jobs}"]
    runner(configure, cwd=root, env=env)
    cache_path = build_dir / "CMakeCache.txt"
    if not cache_path.is_file():
        raise ValueError("configure did not produce a CMake cache in the owned directory")
    cache_all = parse_cache(cache_path)
    if Path(cache_all.get("CMAKE_HOME_DIRECTORY", "")).resolve() != root:
        raise ValueError("configured source root differs from the intended source root")
    # External identities are sampled before AND after compilation: a toolchain, Torch
    # library or header swapped while the build runs must not earn a receipt.
    external_before = probe(cache_all, env)
    runner(build, cwd=root, env=env)
    outputs = sorted((build_dir / "pytorch_vulkan").glob("_C.*.so"))
    if len(outputs) != 1:
        raise ValueError(f"expected exactly one extension output, found {len(outputs)}")
    extension = outputs[0].resolve()
    if hashes(root, closure) != before or hashes(root, build_closure(root)) != before:
        raise ValueError("dependency closure changed during the build")
    external_after = probe(cache_all, env)
    if external_after != external_before:
        raise ValueError("external toolchain or Torch identity changed during the build")
    package = (build_dir / "pytorch_vulkan/__init__.py").resolve()
    tree_package = (root / "python/pytorch_vulkan/__init__.py").resolve()
    # CMake may symlink or copy the package source; either way its content must be the tree's.
    if not package.is_file() or file_sha(package) != file_sha(tree_package):
        raise ValueError("built package source is not the tree's package source")
    receipt = {
        "schema_version": 1,
        "source_root": str(root),
        "build_dir": str(build_dir),
        "configure_command": configure,
        "build_command": build,
        "cache": {key: cache_all[key] for key in CACHE_KEYS if key in cache_all},
        "inputs": before,
        "toolchain": external_after["toolchain"],
        "torch": external_after["torch"],
        "extension": {"path": str(extension), "sha256": file_sha(extension),
                      "size": extension.stat().st_size,
                      "dynamic_dependencies": deps_probe(extension, env)},
        "package_source": {"path": str(package), "sha256": file_sha(package),
                           "tree_sha256": file_sha(tree_package)},
    }
    receipt["digest"] = digest({k: v for k, v in receipt.items() if k != "digest"})
    return receipt


def validate_receipt(receipt: dict, root: Path = ROOT, *, release: bool = False,
                     check_torch: bool = True, probe=external_identity,
                     deps_probe=extension_dependencies, env: dict[str, str] | None = None,
                     check_external: bool = True) -> dict:
    """Offline checks against the live tree, the configuration and the external identities.

    Returns {"artifact": "verified" | "artifact_unverified"}. A missing artifact is
    tolerated offline but reported as unverified, never as checked; release mode
    fails closed.
    """
    if not isinstance(receipt, dict) or set(receipt) != RECEIPT_KEYS:
        raise ValueError("build receipt has missing or unexpected fields")
    if receipt["schema_version"] != 1:
        raise ValueError("unsupported build receipt schema version")
    if receipt["digest"] != digest({k: v for k, v in receipt.items() if k != "digest"}):
        raise ValueError("build receipt digest does not match its content")
    cache = receipt["cache"]
    if (Path(cache.get("CMAKE_HOME_DIRECTORY", "")).resolve() != Path(receipt["source_root"]).resolve()
            or cache.get("CMAKE_BUILD_TYPE") != "Release"
            or cache.get("BUILD_PYTHON_EXTENSION") not in {"ON", "TRUE", "1"}):
        raise ValueError("build receipt configuration does not match the intended build")
    live = hashes(root, build_closure(root))
    if live != receipt["inputs"]:
        changed = sorted(p for p in set(live) | set(receipt["inputs"])
                         if live.get(p) != receipt["inputs"].get(p))
        raise ValueError("build receipt is stale: source closure changed: " + ", ".join(changed[:8]))
    if check_torch:
        import torch

        if (receipt["torch"]["version"] != torch.__version__
                or receipt["torch"]["git_revision"] != str(torch.version.git_version)):
            raise ValueError("build receipt Torch identity differs from the installed Torch")
        abi = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"
        if abi not in cache.get("CMAKE_CXX_FLAGS", "").split():
            raise ValueError("build receipt ABI flag does not match the installed Torch")
        package = _torch_package()
        configured = [Path(p).resolve() for key in ("Torch_DIR", "CMAKE_PREFIX_PATH")
                      for p in cache.get(key, "").split(";") if p]
        if not configured or not all(package in p.parents or p == package for p in configured):
            raise ValueError("build receipt configures a different Torch than the installed one")
    for name, key in CACHE_SHADER_TOOLS.items():
        recorded = receipt["toolchain"].get("shader_tools", {}).get(name)
        if key in cache and (recorded is None or recorded["path"] != str(Path(cache[key]).resolve())):
            raise ValueError(f"receipt shader tool {name} is not the configured {key}")
    tree_package = Path(root) / "python/pytorch_vulkan/__init__.py"
    if (receipt["package_source"]["tree_sha256"] != receipt["package_source"]["sha256"]
            or file_sha(tree_package) != receipt["package_source"]["tree_sha256"]):
        raise ValueError("build receipt package source differs from the tree's package source")
    extension = Path(receipt["extension"]["path"])
    status = {"artifact": "artifact_unverified"}
    if extension.is_file():
        if file_sha(extension) != receipt["extension"]["sha256"]:
            raise ValueError("extension artifact differs from the build receipt")
        status["artifact"] = "verified"
    elif release:
        raise ValueError("extension artifact is missing; release validation fails closed")
    if check_external:
        env = env if env is not None else build_environment(Path(root))
        live_external = probe(cache, env)
        for part in ("toolchain", "torch"):
            if live_external[part] != receipt[part]:
                raise ValueError(f"build receipt external {part} identity differs from the live system")
        if (status["artifact"] == "verified"
                and deps_probe(extension, env) != receipt["extension"]["dynamic_dependencies"]):
            raise ValueError("extension dynamic dependencies differ from the build receipt")
    return status


def verify_loaded(receipt: dict, extension_file, package_file) -> None:
    """Reject any imported extension/package that is not exactly the receipted artifact."""
    loaded = Path(extension_file).resolve()
    if str(loaded) != receipt["extension"]["path"]:
        raise ValueError(f"loaded extension {loaded} is not the receipted output")
    if file_sha(loaded) != receipt["extension"]["sha256"]:
        raise ValueError("loaded extension hash differs from the receipt")
    package = Path(package_file).resolve()
    if (str(package) != receipt["package_source"]["path"]
            or file_sha(package) != receipt["package_source"]["sha256"]):
        raise ValueError("imported package source is not the receipted package source")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    receipt = create_receipt(jobs=args.jobs)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"receipt {receipt['digest']} extension {receipt['extension']['sha256']} "
          f"built in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
