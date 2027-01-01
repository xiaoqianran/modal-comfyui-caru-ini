# Media execution boundaries (2027-01-01)

Keep the existing model-specific inference service for latency-sensitive
language, tool/agent token generation, streaming audio and stateful
interactive world sessions. ComfyUI is the preferred compositional graph
for image, video and offline asset transformations when native or well-tested
nodes are available. ComfyUI itself does not accelerate the underlying
GPU operations; direct engine API remains available as before.

| Workload | Recommended engine and boundary |
|---|---|
| MOSS-Image, Qwen-Image-2.1 | Already present as stock Comfy nodes; direct SGLang/vLLM endpoints remain |
| Ming Image 0.2 Design/Layer | Restored author-engine custom node, pinned revisions, native 2K Design and 1024 RGBA layers |
| FLUX.3 Klein, Ideogram 4.6 | Verify exact native nodes and checkpoint/license first; keep existing specialized routes meanwhile |
| H3/Pika, RelayVSR, video Foley | Historical composed graph recovered but H3 persistent Modal route intentionally closed pending territory; user-owned input to a separately reviewed Relay/Foley-only graph is a useful next step |
| SeedVR2 | Existing community node; pin exact revision and compare like-for-like against Tela before promotion |
| FlashVSR Plus, TaoMate RefVSR, Vidu S3, Viggle | Keep existing engine unless exact graph/checkpoint exists and acceptance proves a composition benefit |
| MAGI-2 | Specialized SGLang multi-GPU path; do not replace with unverified graph |
| NeuTTS Mini1 | CPU service; compose its audio artifact without owning a GPU for TTS |
| Qwen-Audio Jev | Existing scoring service, not a general ASR model; private evaluation license |
| ACE-Music / YuE2 | Separate task-specific native execution; YuE2 already has a stock Comfy graph |
| Basalt language models, Lumine2 SASH | Specialized streaming/token/KV/session layer, not Comfy prompt queue |
| WorldCrafter | Native stateful world runtime; offline reconstruction/mesh can be an independent graph task |

For future integrations share immutable asset IDs and SHA-256 receipts,
model repository/revision, precision, seed, dimensions, frame rate, layer
semantics, engine and actual runtime profile. Emit typed output manifests
with per-stage timings, GPU allocation, peak memory, and exact output hashes.
Retain existing direct model APIs and Comfy prompt/history/task integration;
avoid an obligatory CPU gateway for direct requests.

The common model-store Volume V2 is not enough to establish exact weight
identity: Comfy and SGLang use different paths, formats and revisions.
Reuse only verified same immutable blobs and separate kernel-cache namespaces.
Keep workflow-specific ABI/torch/CUDA images isolated even when nodes share
an API. Confirm checkpoint permission/region before retrieval or deployment.

High-value next work: (1) recover and use native Ming Design→Layer;
(2) MOSS/Qwen image or approved FLUX.3 output→Ming Layer→asset preparation,
keeping same-pixel versus native layer resolution explicit; (3) independently
review user-owned video→RelayVSR→environment Foley without H3 dependencies.
Compare identical checkpoints, precision, prompt/seed, dimensions, sampling,
output quality and cold/warm execution before making engine-wide speed claims.
