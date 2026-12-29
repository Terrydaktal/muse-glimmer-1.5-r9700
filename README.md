# Muse Glimmer 1.5 on the R9700

This repository defines the 30B Muse Glimmer 1.5 deployment on the AMD Radeon AI PRO R9700. It pins the exact files, llama.cpp revision, build image and inference settings. It also provides CPU tests, an installation verifier and a tokenizer check for long conversations that cross midnight.

[aimgr](https://github.com/Terrydaktal/aimgr) builds the HIP server, generates the service unit, schedules GPU access and handles the chat API, telemetry and calendar updates. The server patch adds session persistence using upstream llama.cpp state serialisation. The GPU kernels are unchanged.

## Current release

| Component | Setting |
| --- | --- |
| Model ID | `muse-glimmer-1.5-30b-abliterated` |
| Base weights | [Muse Glimmer 1.5 30B INT4 Q4_K](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) |
| Adapter | [Abliteration LoRA](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated) loaded separately |
| Speculative decoding | DFlash-2 Q4_K draft with up to 7 draft tokens per round |
| Image input | INT4 multimodal projector |
| Engine | [llama.cpp 6e571829](https://github.com/ggml-org/llama.cpp/commit/6e57182938fdf4a0a201d12efadef3534b8bed4d), HIP Release build for `gfx1201` |
| Context | 786,432 tokens in one slot |
| Cache | Active GPU KV and per-chat snapshots on the AI NVMe |

The [release profile](configs/glimmer.json) records immutable source revisions and SHA-256 hashes. Model files, compiled libraries and chat content stay out of Git. The original model, adapter and engine terms apply to their respective artifacts.

## Production parser and snapshots

The [production parser build](benchmarks/results/parser-backport-20261223.json) keeps llama.cpp `6e571829` and the session snapshot changes. It brings in token-aware Muse channel parsing from `5e6424e` and the dialect and reasoning-cap handling from `12e4ac3`. This isolates the parser from the full engine update. The combined patch applies directly to the pristine pinned source and already contains the snapshot patch.

On the R9700, six generated responses and five rendered tool prompts matched the installed release by hash. The worker restored 4,769 prompt tokens after a restart. Recorded streams passed the gateway, desktop, relay and Opsec checks. The configured window remains 786,432 tokens. The restart check passed. The near-limit run was stopped early, so full capacity remains untested. The parser build has a separate disk cache identity. The previous snapshots remain available for rollback.

In a second comparison on fresh workers, median decode measured 148.91 tok/s on the installed build and 148.96 tok/s with the parser changes. Median prefill measured 1,135.19 and 1,148.90 tok/s respectively. Draft acceptance was 64% on both. Each worker ran six cold prompts of 1,024, 4,096 and 8,192 tokens, twice per size, with 256 generated tokens per request. The sample supports keeping the parser changes without a claim of higher throughput.

Use the matching aimgr checkout with the parser patch already pinned in
`configs/engine-patches/llama.json`. Run the first check where both repositories
are available and the second on the AI host.

```sh
python3 tools/release.py --aimgr /path/to/aimgr
python3 tools/release.py --installed /mnt/ai-nvme/chat
```

The first command checks the package and model pins. The second verifies files on the AI host after building. The parser build has its own release directory ending in `-e4d9f1d1bb468b0f`. These checks leave the running worker and its snapshot directory alone. Use `--previous --installed /mnt/ai-nvme/chat` to verify the rollback build ending in `-5fa3f00f2d1bcaea`.

## Earlier full-engine trial before parser promotion

The [candidate](configs/candidate.json) pins llama.cpp `fea8bb72` with the same build image, model, LoRA, projector, draft, context setting and session patch. The manager disables prompt hints for that specific source digest so constrained tools keep their existing prompt tokens. Give this build a separate snapshot namespace. The live release remains pinned above.

On 23 December 2026 the R9700 produced the following [measurements](benchmarks/results/upstream-20261223.json). Each row used the same six cold prompts, 256 generated tokens per prompt and xhigh reasoning. The medians include short and longer prompts. Each change-removal row starts from the full candidate.

| Build | Median prefill tok/s | Median decode tok/s | Draft acceptance |
|---|---:|---:|---:|
| Installed | 1,161 | 146.3 | 64% |
| Installed plus parser commits `5e6424e` and `12e4ac3` | 1,173 | 146.5 | 64% |
| Full candidate | 1,150 | 144.7 | 64% |
| Without DFlash2 graph change `58b4833a` | 1,159 | 146.9 | 64% |
| Without GLU reuse `fea8bb72` | 1,160 | 147.9 | 64% |
| Without HIP upload batching `7106eda` | 1,167 | 147.5 | 64% |

The six response hashes matched on every build. These single passes provide no evidence of a speedup. The installed, parser-only and full builds preserved five tool prompt hashes and streamed valid multiline arguments. Each restored 4,769 of 4,771 input tokens after a restart. The parser-only and full builds also read both colours correctly across a tool and two images. The 786,432-token limit was configured but not stress-tested. The full upstream build was excluded from promotion.

Time to readiness ranged from 3.67 to 3.78 seconds on these warmed file caches. Disabling the GLU change increased sampled peak device use by about 80 MiB on this pair of trials. Sampling covers the whole device and the compared runs also differ in workload duration. The result does not establish a change to context capacity.

Radiance 2.13.0's converter requires a safetensors target to merge a drafter. It rejected this GGUF target with the separate DFlash2 draft both with and without the LoRA. This prevents a like-for-like Radiance comparison with the current assets.

To repeat the comparison, use `python3 tools/release.py --candidate` to check the pins. Add `--installed /mnt/ai-nvme/chat` on the AI host to check the staged engine and weights. On a private single-slot server with an empty store run `python3 tools/qualify_upstream.py --port 18085`. The probe sends synthetic requests, assembles tool argument fragments without executing them, and emits counts and hashes as JSON. Compare the hashes across builds. For promotion, update the engine pins in the main profile and follow the release steps below.

## Session persistence

The manager mounts one private directory per compatible deployment at
`AIMGR_CACHE_DIR`. The [production patch](patches/muse-parser-snapshots.patch) uses the
native prompt cache to save target and draft state, tokens and checkpoints
after a labelled completion. A new process compares the engine compatibility
ID and token prefix before restoring. Each successful replacement retires
older payloads for that chat. Sessions without a valid label remain transient.

The manager packages the patch under `configs/engine-patches/`. When updating
it, update the packaged copy and SHA-256 pin together and verify a cold process
restore. Model pins remain separate from the patch. The worker writes full
snapshots, so the final event can take longer on large contexts.

## Repository layout

```text
patches/session-snapshots.patch       Snapshot-only patch for the previous build and upstream trial
patches/muse-parser-snapshots.patch   Production channel parser and session capture on the same source
configs/glimmer.json           Model, engine and artifact pins
configs/candidate.json         Staged source digest and build image
tools/qualify_upstream.py      Synthetic cold decode and streamed tool checks
tools/release.py               Validate pins, compare or update aimgr, check installed files
tools/check_template.py        Verify the live model and compare token prefixes
tests/test_release.py          Offline profile, export, build and tokenizer tests
benchmarks/results/            Installation and template verification receipts
.github/workflows/verify.yml   CPU checks for changes and pull requests
```

## Verify the source

Use Python 3.12 or newer. The verification tools use only the Python standard library. Run from this repository with the manager checkout in `../aimgr`.

```sh
python3 tools/release.py
python3 -m unittest discover -s tests -v
python3 tools/release.py --aimgr ../aimgr
```

The last command checks the packaged copy in `aimgr/configs/llama.json`, including the model ID and client context size. It exits with an error on a mismatch. The offline tests also work without aimgr or a GPU.

## Change a release

1. Edit `configs/glimmer.json`. Update each changed artifact's revision and checksum. Run the offline checks above.
2. Run `python3 tools/release.py --aimgr ../aimgr --sync` to export the model fields. The export preserves the service, port, host policy, other workers and client preferences. Review the resulting manager configuration.
3. In `../aimgr`, run `python3 registry.py --sync-client` if the public model settings changed. Run `python3 deploy.py --check-chat` to verify both client transports. The release check looks for the sibling `muse-glimmer-1.5-r9700` directory. Set `MUSE_GLIMMER_ROOT` to require another path. Standalone manager builds use the packaged copy.
4. For a fresh installation or changed artifacts, run `python3 deployment/prepare_chat.py glimmer` from aimgr. This uses the `ai` SSH host, checks the pinned Podman image, downloads and verifies the GGUF files and builds the server when needed. See the [manager deployment guide](https://github.com/Terrydaktal/aimgr#readme) for host prerequisites and activation. Verify the installation before switching workloads.

## Verify an installed worker

Pass the chat root `/mnt/ai-nvme/chat/` to the verifier. Model weights live in `models/Muse-Glimmer-1.5-30B-INT4-Q4_K-abliterated/` under that root. The verifier locates the pinned build under `/mnt/ai-nvme/chat/engines/llama.cpp/muse-glimmer-1.5-r9700/releases/<revision>-<build-digest>/`. The installed service mounts the build directly.

On the AI host, run the following from a copy of this repository. The verifier reads about 19.25 GB, checks all four GGUF hashes and inspects the HIP build settings. It prints file sizes and observed binary fingerprints as JSON. Those binary hashes describe the measured build and can vary across toolchains.

```sh
python3 tools/release.py --installed /mnt/ai-nvme/chat
```

With Glimmer already running, `python3 tools/check_template.py` uses the worker's loopback port 8085. Pass `--port` for a different local forwarding port. It reads `/props`, calls `/apply-template` and `/tokenize` on synthetic messages, and prints JSON. It never starts a worker or requests generation.

The [template result](benchmarks/results/2026-12-20-template.json) shows that changing the header date preserved 39 of 3,229 tokens. Keeping that date fixed and adding a system update after the tool result preserved all 3,229. The following request preserved all 3,299 continuation tokens. These are common prefix lengths. Actual GPU reuse also depends on the slot remaining resident. The [installation result](benchmarks/results/2026-12-20-install.json) records the verified assets and the observed runtime hashes.
