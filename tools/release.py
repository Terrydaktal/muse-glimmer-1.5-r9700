"""Verify the Glimmer release, check installed files and export model pins."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/glimmer.json"
FIELDS = {
    "adapter",
    "model",
    "contextWindow",
    "image",
    "release",
    "source_sha256",
    "weights",
    "repo",
    "revision",
    "files",
    "lora",
    "main",
    "draft",
    "projector",
    "draft_type",
    "draft_tokens",
}


def read(path):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError(f"Duplicate key in {path}")
        return obj

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def validate(profile):
    """Only model data may cross into the manager's trusted configuration."""
    if set(profile) != FIELDS or profile["adapter"] != "llama.cpp":
        raise ValueError("Unexpected Glimmer profile fields or engine")
    lora = profile["lora"]
    if set(lora) != {"repo", "revision", "file", "sha256"}:
        raise ValueError("Expected a pinned LoRA")
    for key in ("contextWindow", "draft_tokens"):
        if type(profile[key]) is not int or profile[key] <= 0:
            raise ValueError(f"Invalid {key}")
    if profile["draft_type"] != "draft-dflash2" or profile["draft_tokens"] > 256:
        raise ValueError("Invalid DFlash-2 configuration")
    for repo in (profile["repo"], lora["repo"]):
        if not re.fullmatch(r"[\w-]+/[\w-][\w.-]*", repo, re.ASCII):
            raise ValueError("Invalid model repository")
    for rev in (profile["revision"], lora["revision"], profile["release"]):
        if not re.fullmatch("[0-9a-f]{40}", rev):
            raise ValueError("Unpinned source revision")
    for key in ("weights", "model"):
        if not re.fullmatch(r"[A-Za-z0-9][\w.-]*", profile[key], re.ASCII):
            raise ValueError(f"Invalid {key}")
    assets = {profile[k] for k in ("main", "projector", "draft")}
    if len(assets) != 3 or assets != set(profile["files"]) or lora["file"] in assets:
        raise ValueError("Expected three distinct GGUF files and a separate LoRA")
    for name in assets | {lora["file"]}:
        if not re.fullmatch(r"[A-Za-z0-9][\w.-]*\.gguf", name, re.ASCII):
            raise ValueError("Invalid GGUF filename")
    for sha in (
        *profile["files"].values(),
        lora["sha256"],
        profile["image"],
        profile["source_sha256"],
    ):
        if not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError("Invalid SHA-256 pin")


def sync(profile, root, *, write=False):
    """Change only fields owned here, preserving host policy and other workers."""
    validate(profile)
    path = root / "configs/llama.json"
    catalog = read(path)
    row = catalog["glimmer"]
    models = row["client"]["preset"]["models"]
    if len(models) != 1:
        raise ValueError("Expected a single built-in Glimmer client preset")
    changed = [k for k, v in profile.items() if row.get(k) != v]
    client = {"id": profile["model"], "contextWindow": profile["contextWindow"]}
    changed += ["client." + k for k, v in client.items() if models[0].get(k) != v]
    if not changed:
        return
    if not write:
        raise ValueError("aimgr differs on " + ", ".join(changed))
    row.update(profile)
    models[0].update(client)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(catalog, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
    os.chmod(tmp.name, path.stat().st_mode & 0o777)
    os.replace(tmp.name, path)


PARSER_BASE = "6e57182938fdf4a0a201d12efadef3534b8bed4d"
PARSER_PATCH = "muse-parser-snapshots.patch"
PARSER_SHA256 = "88a9cad926ecd16706b8f4c13d1ee5c5949a71fbef46732263838814fb4414c3"


def snapshot_patch(*, parser_backport=True):
    name = PARSER_PATCH if parser_backport else "session-snapshots.patch"
    sha = hashlib.sha256((ROOT / "patches" / name).read_bytes()).hexdigest()
    if parser_backport and sha != PARSER_SHA256:
        raise ValueError("Parser backport checksum mismatch")
    return sha


def check_parser_package(profile, root):
    """Validate the exact patch shipped to a staging copy of aimgr."""
    engine_build(profile, parser_backport=True)
    directory = root / "configs/engine-patches"
    pin = read(directory / "llama.json")[PARSER_BASE]
    if (
        pin["source"] != profile["source_sha256"]
        or pin["patch"] != PARSER_PATCH
        or pin["sha256"] != PARSER_SHA256
        or hashlib.sha256((directory / PARSER_PATCH).read_bytes()).hexdigest()
        != PARSER_SHA256
    ):
        raise ValueError("aimgr does not contain the pinned parser backport")


def engine_build(profile, *, parser_backport=None):
    if parser_backport is None:
        parser_backport = profile["release"] == PARSER_BASE
    if parser_backport and profile["release"] != PARSER_BASE:
        raise ValueError("Parser backport requires the original llama.cpp revision")
    inputs = [
        profile["source_sha256"],
        profile["image"],
        snapshot_patch(parser_backport=parser_backport),
    ]
    digest = hashlib.sha256(
        json.dumps(inputs, separators=(",", ":")).encode()
    ).hexdigest()
    return profile["release"] + "-" + digest[:16]


def verify_install(profile, root, *, parser_backport=None):
    if parser_backport is None:
        parser_backport = profile["release"] == PARSER_BASE
    validate(profile)
    models = (
        root
        / "models"
        / (profile["weights"].removesuffix("-abliterated") + "-abliterated")
    )
    lora = profile["lora"]
    sizes = {}
    for name, digest in (profile["files"] | {lora["file"]: lora["sha256"]}).items():
        path = models / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")
            sizes[name] = os.fstat(f.fileno()).st_size
    build = (
        root
        / "engines/llama.cpp/muse-glimmer-1.5-r9700/releases"
        / engine_build(profile, parser_backport=parser_backport)
        / "build"
    )
    pins = read(build.parent / "aimgr-build.json")
    if pins != [
        profile["release"],
        profile["source_sha256"],
        profile["image"],
        snapshot_patch(parser_backport=parser_backport),
    ]:
        raise ValueError("Unexpected engine build inputs")
    cache = (build / "CMakeCache.txt").read_text()
    for key, value in {
        "CMAKE_BUILD_TYPE": "Release",
        "GGML_HIP": "ON",
        "CMAKE_HIP_ARCHITECTURES": "gfx1201",
        "AMDGPU_TARGETS": "gfx1201",
        "LLAMA_BUILD_SERVER": "ON",
    }.items():
        if not re.search(rf"^{key}:\w+={value}$", cache, re.MULTILINE):
            raise ValueError(f"Unexpected build setting for {key}")
    binaries = {}
    for name in ("llama-server", "libggml-hip.so", "libllama.so", "libmtmd.so"):
        with (build / "bin" / name).open("rb") as f:
            binaries[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "model": profile["model"],
        "release": profile["release"],
        "verified_bytes": sizes,
        "engine_build": engine_build(profile, parser_backport=parser_backport),
        "snapshot_patch": snapshot_patch(parser_backport=parser_backport),
        "observed_binary_sha256": binaries,
    }


def candidate(profile):
    """Keep the installed weights, context, drafter and toolchain fixed during an engine trial."""
    update = read(ROOT / "configs/candidate.json")
    if (
        set(update) != {"release", "source_sha256", "image"}
        or update["image"] != profile["image"]
    ):
        raise ValueError("Candidate may only change the pinned engine source")
    result = profile | update
    validate(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--aimgr",
        type=Path,
        help="Check the manager's packaged model pins against this release.",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Update the model pins in the specified aimgr checkout.",
    )
    parser.add_argument(
        "--installed",
        type=Path,
        help="Verify an installed Muse directory and print a JSON receipt.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--parser-backport",
        action="store_true",
        help="Require the production parser patch on its pinned upstream revision.",
    )
    group.add_argument(
        "--previous",
        action="store_true",
        help="Verify the previous snapshot-only build for rollback.",
    )
    group.add_argument(
        "--candidate",
        action="store_true",
        help="Check the staged upstream engine instead of the active release.",
    )
    args = parser.parse_args()
    if args.previous and (args.sync or args.aimgr):
        parser.error("Use --previous with --installed to check the rollback files")
    if args.candidate and args.sync:
        parser.error(
            "Promote the candidate in configs/glimmer.json before syncing the manager"
        )
    if args.sync and not args.aimgr:
        parser.error("--sync requires --aimgr")
    p = read(PROFILE)
    if args.candidate:
        p = candidate(p)
    validate(p)
    parser_backport = args.parser_backport or (
        not args.previous and p["release"] == PARSER_BASE
    )
    if parser_backport:
        build = engine_build(p, parser_backport=True)
        if args.aimgr:
            check_parser_package(p, args.aimgr)
    if args.aimgr:
        sync(p, args.aimgr, write=args.sync)
    if args.installed:
        print(
            json.dumps(
                verify_install(p, args.installed, parser_backport=parser_backport),
                indent=2,
            )
        )
    elif parser_backport:
        print(f"Verified parser package for {p['model']} ({build})")
    else:
        print(f"Verified {p['model']} ({p['contextWindow']:,} context)")


if __name__ == "__main__":
    main()
