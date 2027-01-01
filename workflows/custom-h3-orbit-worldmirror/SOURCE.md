# Static orbit → WorldMirror 2.0 (experimental)

Opt-in candidate; no default deployment, no public endpoint. It does not replace HY-World's calibrated trajectory planning and is not a validated navigation/mesh pipeline. Run **one** RTX PRO 6000 after confirming license scope for processing, storage, and display. Do not assume an unspecified Modal region is suitable.

* [Pablo Dawson's 360 Orbit LoRA](https://huggingface.co/pablodawson/MiniMax-H3-360-Orbit-LoRA/tree/5ddbc2dbbe95edbbdaf5017c3e934b1d01791697): trained/tested with ai-toolkit on 28 human-centric orbit clips; ComfyUI is our adaptation. Source and target conditioning use the exact same static, square reference. 768² × 73 frames @24fps, 28 steps, strength 1, no CFG or sound. Do **not** stack Pika/turbo. The sampler/scheduler use the repository's Comfy template (res_multistep/simple), not an independently verified match to the author's sampler. The draft prompt is a paraphrase; to replicate the card recipe, set condition.prompt to the pinned card's instance_prompt. No claimed camera pose from a prompt or learned LoRA.
* [Comfy-Org repack](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e). models.json pins **pruned** FL2VA INT8 (20.97 GB), NVFP4 text encoder, video VAE and a single Orbit LoRA. Exactly 39,623,698,775 bytes. No audio VAE. [H3 community license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE): excludes US, UK, EU, and South Korea; verify own rights before downloading, running, or sharing outputs.
* [Official HY-World code](https://github.com/Tencent-Hunyuan/HY-World-2.0/tree/df9988efb87bfc0f4947eb3889411cf957478b06), [checkpoint folder](https://huggingface.co/tencent/HY-World-2.0/tree/d78a16c91c7a56488894a1c8de4f5c7cc28aa8b0/HY-WorldMirror-2.0). [HY-World license](https://huggingface.co/tencent/HY-World-2.0/blob/main/License.txt) separately excludes EU, UK, and South Korea. No checkpoints distributed here.

## After license and placement checks

1. In an authorized, non-public ComfyUI session with the pinned files installed, load **orbit_api.json** (API format), set source.image to your owned/authorized 768² reference, submit once and collect Comfy's lossless frames in an empty job-specific directory. Native nodes only. Output: 73 PNGs (no video/audio codec round-trip). If static/unstable, stop before further paid tests. For silent playback only, encode a preview from the PNGs separately.
2. `python scripts/world_orbit.py select FRAME_DIR NEW_VIEW_DIR` checks one contiguous sequence, takes 16 distinct phases, skips the duplicated closing viewpoint, and prints SHA-256s. Requires Pillow. It never treats phases as ground-truth poses.
3. In a compatible PRO 6000 runtime with the official pinned HY-World checkout, its dependencies and local verified checkpoint folder: `python scripts/world_orbit.py mirror HY_SOURCE WEIGHTS_ROOT NEW_VIEW_DIR NEW_OUTPUT_DIR`. BF16, target 518, no external priors, no network model fallback. For standalone existing results: `python scripts/world_orbit.py inspect OUTPUT_DIR --count 16` (NumPy/Pillow).
4. Validate movement/parallax, inspect novel viewpoints, floaters and holes. The structural receipt verifies per-view camera matrices, depth and normals plus nonempty GS/points. Forward GS is **initialization**, not trained 3DGS, a navigable mesh, or a physics asset. Do not auto-accept geometry/create collisions. Consider GS training/mesh only after this gate.

No Modal launch, checkout download or account switch occurs merely by running the CPU tests:
`uv run --no-project --with Pillow --with numpy python -m unittest discover -s tests -p test_world_orbit.py`.

## 2026-12-31: preflight and alternatives

- ComfyUI [v0.50.0](https://github.com/Comfy-Org/ComfyUI/tree/908b255d84823bcd8449ce149bdd1ef3706a6490) native first/last-frame node contract inspected; the length 73 is 17k+5. JP-only safetensors header checks compared model tensor names and shapes: the Orbit LoRA matched all 208/208 up/down pairs; [Jojocodex Camera Motion 3000 pruned](https://huggingface.co/Jojocodex/minimax-h3-Camera-Motion-lora/tree/fac88d6196ca84f3cee014ec79c71dc73572ab0a) independently matched 208/208. Not a GPU/quantized-kernel test. Select the second profile only as a separate experiment; use one first-frame anchor and a modest translated dolly, not a closed-loop end anchor. Its 73/768/28 settings are controlled experimental settings, not a demonstrated author benchmark. The H3 base license remains applicable regardless of adapter metadata.
- [BSAI SolarWM-H3](https://github.com/xm6018924/BSAI_ComfyUI_SolarWM_H3/tree/9897bd06b201176109647b54de57b3af56fb07b4) uses a separate turbo 4-step adapter plus camera adapter and PRoPE forward patches. It can fall back to original attention when camera-matrix assembly fails. No install, auto-import, download or production claim. Require exact camera-adapter provenance/key compatibility and verify **actual** PRoPE engagement; no Pika stack or assuming target camera = predicted camera.
- [AHEKOT HYWorld2](https://github.com/AHEKOT/ComfyUI_HYWorld2/tree/a80b011c5a1af0e0f358659c7446822d43cb7d05) genuinely has a WorldMirror→GS data bridge and optional native scene trainer. It can truncate mismatched frame counts and computes translation standard deviation across coordinates, not per-frame center movement. A fixed camera at a nonzero position can therefore appear to move. The local acceptance now uses cross-frame translation diameter / median positive depth, rejects nonrigid rotations and requires candidate ratio ≥ 1% for new mirror runs. This is only a degeneracy gate, not a geometry or camera calibration proof. The native trainer has a same-name gsplat MaskGaussian fork; its installer also builds Recast/PyTorch3D. Keep it separate from the working fVDB runtime. Train 3DGS only for an optional novel-view-quality comparison; direct depth→mesh does not require it.

Modal [data residency](https://modal.com/docs/guide/data-residency) says ordinary persistent Volumes/Images and large Function payloads reside in the US. Therefore this specific candidate has no shared model/output Volume or GPU snapshot. The new runner keeps all actual H3 files in scratch of a Sandbox explicitly pinned to jp, does not expose a public endpoint, and uses its direct data-plane filesystem SDK to return verified outputs only to an authorized local China device. Ordinary code-only Images are allowed. A CPU probe in the selected jp region observed AWS ap-northeast, ~512 GiB free scratch and a 3,145,855-byte random file round-trip with matching SHA-256 in ~4.95s; no model or media transferred in that probe. Actual RTX PRO 6000 regional availability remains unverified. A broad ap request is insufficient because it includes an excluded territory.

Code-only gate: python scripts/world_orbit_sandbox.py preflight. No H3 weights, no GPU. Optional first private GPU acceptance **only after** actual usage/placement/local-storage permissions, CPU gate and explicit approval:
```sh
python scripts/world_orbit_sandbox.py accept --profile orbit --reference OWNED_768.png --output NEW_OUTPUT --confirm-licensed-jp-and-china-local
```
The second candidate uses --profile camera-motion, independently approved. Local Python requires Modal SDK 1.7.1+ and Pillow. The one-card scratch limit is 1500 seconds; GPU alone upper bound ~$2.47 at $3.39/hr x 1.75 narrow-region premium. With 4 CPU cores and RAM up to 64GiB the indicative upper compute charge is ~$2.98, excluding transfer and build time. No retries, no B200 fallback; GPU direct download adds time because no US-backed model volume is used. GPU timeout is not a promised completion time. Every downloaded artifact is pinned and fully hashed before model use; outputs are hash-verified via direct SDK file copy and sandbox terminated in finally. No output to Git or HF.

## Combined CLI (from repository root, Python 3.11+, Pillow, Modal 1.7.1+)

- Offline graph check: `python -m scripts.image_to_world plan`.
- Remote CPU checks (billable): `python -m scripts.image_to_world preflight`.
- After authorization, one paid JP RTX PRO 6000 sandbox (2100s total limit). H3 exits before WM2 starts. Both share the CPU-tested image and GPU. Run: `python -m scripts.image_to_world accept --reference OWNED_768.png --output NEW_RUN --confirm-licensed-jp-and-china-local`. Optional alternative: `--profile camera-motion`.
- Inspect NEW_RUN/h3/orbit.mp4 and NEW_RUN/world/mesh.ply plus report.json. For manual visual review before reconstruction use the separate H3 command above. Retry reconstruction alone with `python -m fvdb_mesh.worldmirror2_sandbox accept --inputs NEW_RUN/h3 --output NEW_RUN/retry --confirm-licensed-jp-and-china-local`. Keep output outside Git.

## 2027-01-01: wider licensed placement and service direction

The preceding JP-only measurements are historical. The combined and standalone
scratch controllers now default to the intersection of the two current
community license territories, using explicit Modal region selectors from
scripts/world_region_policy.py. WORLD_REGIONS can narrow the list, never expand
it into an excluded territory. The host and both workers validate the actual
region before transmitting or loading model data. Broad ap, unrestricted global
placement, US, EU, UK and KR are not enabled with the currently pinned licenses.
Direct Sandbox filesystem transport and private local output remain in place.
No weights in Modal Volumes or snapshots. The previous confirmation flag is
accepted for CLI compatibility; prefer --confirm-licensed-use-and-local-storage.
The user is responsible for authorized local use and storage.

For a persistent production service, prefer Modal Class with request-driven
startup, model lifecycle in enter(), and automatic scaledown. Use an authorized
regional object store for larger payloads/model caches, pass only references
through RPC, and validate compute placement before loading weights. Ordinary US
Volume storage or large RPC payloads require a separate license/residency review.
The current one-GPU Sandbox is an acceptance path, not a persistent endpoint.

Sources: https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE ,
https://huggingface.co/tencent/HY-World-2.0/blob/main/License.txt ,
https://modal.com/docs/guide/region-selection ,
https://modal.com/docs/guide/data-residency .
