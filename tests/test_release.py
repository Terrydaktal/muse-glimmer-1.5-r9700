import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_template
import qualify_upstream
import release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.profile = release.read(release.PROFILE)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "chat"
        self.root.mkdir()

    def test_pins(self):
        release.validate(self.profile)
        for update in (
            {"port": 8000},
            {"draft_tokens": 0},
            {"source_sha256": "bad"},
            {"draft": self.profile["main"]},
            {"weights": "../../models"},
            {"release": "main"},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                release.validate(self.profile | update)

    def test_candidate_isolates_engine_build(self):
        original = self.profile | {
            "release": "6e57182938fdf4a0a201d12efadef3534b8bed4d",
            "source_sha256": "6ab380806abbfd6ccf2f09ea61f554b7a47ea24e2b4073d9e12c8ede867e8184",
        }
        trial = release.candidate(original)
        self.assertEqual(
            {k for k in trial if trial[k] != original[k]}, {"release", "source_sha256"}
        )
        self.assertNotEqual(release.engine_build(trial), release.engine_build(original))
        self.assertEqual(release.candidate(trial), trial)

    def test_parser_backport_is_pinned_and_isolated(self):
        p = self.profile
        build = release.engine_build(p, parser_backport=True)
        self.assertEqual(build, release.PARSER_BASE + "-e4d9f1d1bb468b0f")
        self.assertEqual(build, release.engine_build(p))
        self.assertEqual(
            release.engine_build(p, parser_backport=False),
            release.PARSER_BASE + "-5fa3f00f2d1bcaea",
        )
        with self.assertRaisesRegex(ValueError, "original llama.cpp"):
            release.engine_build(release.candidate(p), parser_backport=True)
        directory = self.root / "configs/engine-patches"
        directory.mkdir(parents=True)
        pin = {
            "source": p["source_sha256"],
            "sha256": release.PARSER_SHA256,
            "patch": release.PARSER_PATCH,
        }
        (directory / "llama.json").write_text(json.dumps({p["release"]: pin}))
        patch = directory / release.PARSER_PATCH
        patch.write_bytes(
            (release.ROOT / "patches" / release.PARSER_PATCH).read_bytes()
        )
        release.check_parser_package(p, self.root)
        patch.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "pinned parser"):
            release.check_parser_package(p, self.root)

    def test_streamed_tool_comparison(self):
        evidence = release.ROOT / "benchmarks/results/upstream-20261223.json"
        data = json.loads(evidence.read_bytes())
        for key in ("old", "parser-mix", "new"):
            qualify_upstream.check(data[key])
            for name, tool in data[key]["tools"].items():
                self.assertEqual(
                    tool["prompt_hash"], data["old"]["tools"][name]["prompt_hash"]
                )
        data["new"]["tools"]["parallel"]["count"] = 1
        with self.assertRaises(ValueError):
            qualify_upstream.check(data["new"])

    def test_sync(self):
        path = self.root / "configs/llama.json"
        path.parent.mkdir()
        other = {"port": 1000}
        data = {
            "other": other,
            "glimmer": {
                "port": 1234,
                "client": {"preset": {"models": [{"id": "old", "reasoning": True}]}},
            },
        }
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            release.sync(self.profile, self.root)
        self.assertEqual(json.loads(path.read_text()), data)
        release.sync(self.profile, self.root, write=True)
        release.sync(self.profile, self.root)
        lock = release.read(path)
        self.assertEqual(lock["other"], other)
        self.assertEqual(lock["glimmer"]["port"], 1234)
        model = lock["glimmer"]["client"]["preset"]["models"][0]
        self.assertTrue(model["reasoning"])
        self.assertEqual(model["contextWindow"], self.profile["contextWindow"])

    def test_installation(self):
        p = self.profile
        model = self.root / "models" / (p["weights"] + "-abliterated")
        model.mkdir(parents=True)
        p["files"] = {k: hashlib.sha256(k.encode()).hexdigest() for k in p["files"]}
        lora = p["lora"]["file"]
        p["lora"]["sha256"] = hashlib.sha256(lora.encode()).hexdigest()
        for name in [*p["files"], lora]:
            (model / name).write_bytes(name.encode())
        build = (
            self.root
            / "engines/llama.cpp/muse-glimmer-1.5-r9700/releases"
            / release.engine_build(p)
            / "build"
        )
        (build / "bin").mkdir(parents=True)
        for name in ("llama-server", "libllama.so", "libmtmd.so", "libggml-hip.so"):
            (build / "bin" / name).write_bytes(b"fixture")
        (build.parent / "aimgr-build.json").write_text(
            json.dumps(
                [p["release"], p["source_sha256"], p["image"], release.snapshot_patch()]
            )
        )
        cache = build / "CMakeCache.txt"
        cache.write_text(
            "CMAKE_BUILD_TYPE:STRING=Release\nGGML_HIP:BOOL=ON\nCMAKE_HIP_ARCHITECTURES:STRING=gfx1201\nAMDGPU_TARGETS:STRING=gfx1201\nLLAMA_BUILD_SERVER:BOOL=ON\n"
        )
        result = release.verify_install(p, self.root)
        self.assertEqual(len(result["verified_bytes"]), 4)
        cache.write_text(cache.read_text().replace("gfx1201", "gfx1100"))
        with self.assertRaisesRegex(ValueError, "build setting"):
            release.verify_install(p, self.root)
        (model / lora).write_bytes(b"incorrect")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            release.verify_install(p, self.root)

    def test_template(self):
        p = self.profile

        def call(route, body=None):
            if route == "/props":
                return {
                    "model_alias": p["model"],
                    "default_generation_settings": {"n_ctx": p["contextWindow"]},
                    "total_slots": 1,
                    "modalities": {"vision": True},
                }
            if route == "/apply-template":
                return {
                    "prompt": body["chat_template_kwargs"]["current_date"]
                    + "".join(x["content"] or "" for x in body["messages"])
                }
            self.assertEqual(route, "/tokenize")
            return {"tokens": list(body["content"].encode())}

        result = check_template.probe(call, p)
        self.assertLess(
            result["changed_header_common_tokens"], result["original_tokens"]
        )
        self.assertEqual(
            result["original_tokens"], result["pinned_header_common_tokens"]
        )
        self.assertEqual(
            result["continuation_tokens"], result["follow_up_common_tokens"]
        )
