"""Small, explicit runtime policy and lifecycle helpers for Modal ComfyUI."""
import json
import os
import signal
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4


@dataclass(frozen=True)
class RuntimePolicy:
    profile: str
    snapshot: str
    scaledown_window: int
    warmup: str

    @property
    def gpu_snapshot(self):
        return self.snapshot == "gpu"


def resolve_policy(workflow, config, env=None):
    """Keep interactive defaults; batch is an explicit cost-sensitive profile."""
    env = os.environ if env is None else env
    settings = config.get("runtime", {})
    if not isinstance(settings, dict):
        raise ValueError("runtime must be an object")
    unknown = set(settings) - {"profile", "snapshot", "scaledown_window", "warmup"}
    if unknown:
        raise ValueError(f"Unknown runtime options: {sorted(unknown)}")
    profile = env.get("COMFYUI_RUNTIME_PROFILE", settings.get("profile", "interactive"))
    if profile not in ("interactive", "batch"):
        raise ValueError("COMFYUI_RUNTIME_PROFILE must be interactive or batch")
    snapshot = env.get("COMFYUI_SNAPSHOT_MODE", settings.get("snapshot", "gpu"))
    if snapshot not in ("gpu", "off"):
        raise ValueError("COMFYUI_SNAPSHOT_MODE must be gpu or off")
    default_window = 60 if profile == "batch" else 300 if workflow == "comfyui-idol" else 1800
    raw = env.get("COMFYUI_SCALEDOWN_SECONDS", settings.get("scaledown_window", default_window))
    if isinstance(raw, bool) or not isinstance(raw, (str, int)):
        raise ValueError("scaledown_window must be an integer")
    try:
        seconds = int(raw)
    except ValueError as exc:
        raise ValueError("scaledown_window must be an integer") from exc
    if not 2 <= seconds <= 1800:
        raise ValueError("scaledown_window must be within 2..1800 seconds")
    default_warmup = "h3-int8" if workflow == "010-minimax-h3-b200plus-suite" else "off"
    if env.get("SNAPSHOT_H3_WARMUP") == "0":
        default_warmup = "off"
    warmup = env.get("COMFYUI_WARMUP_MODE", settings.get("warmup", default_warmup))
    if warmup not in ("off", "h3-int8"):
        raise ValueError("COMFYUI_WARMUP_MODE must be off or h3-int8")
    if warmup == "h3-int8" and workflow != "010-minimax-h3-b200plus-suite":
        raise ValueError("The bundled warmup graph is only valid for the INT8 H3 suite")
    return RuntimePolicy(profile, snapshot, seconds, warmup)


def resolve_compute_regions(env=None, *, local=True):
    """None is Modal global auto-placement; MODAL_REGION is runtime location."""
    env = os.environ if env is None else env
    raw = env.get("MODAL_COMPUTE_REGION")
    if raw is None and local:
        # Legacy explicit override on the deployment machine only.
        raw = env.get("MODAL_REGION")
    if raw is None or raw.strip().lower() in ("", "auto", "global"):
        return None
    regions = [part.strip().lower() for part in raw.split(",")]
    if any(not region or region in ("auto", "global") for region in regions):
        raise ValueError("MODAL_COMPUTE_REGION must be auto/global or comma-separated regions")
    return list(dict.fromkeys(regions))


def resolve_ming_residency(workflow, gpu, env=None):
    """Only opt in for the dedicated Ming workflow and compatible single GPU."""
    if workflow != "custom-ming-design-layer":
        return "single"
    env = os.environ if env is None else env
    mode = env.get("MING_RESIDENCY", "single")
    if mode not in ("single", "dual"):
        raise ValueError("MING_RESIDENCY must be single or dual")
    if mode == "dual" and gpu.strip().upper() not in {"B200", "B200+", "B300"}:
        raise ValueError("MING_RESIDENCY=dual requires one B200/B200+/B300")
    return mode


def require_recovered_media_storage(workflow=None, config_path=None, *,
                                    config=None, graph=None, endpoint=None):
    """Reject restored H3 chain before any persistent or remote execution.

    The name check covers canonical routes; structural checks also catch
    copies under other file names, aliases and renamed graph node IDs.
    No environment bypass. This is not a replacement for separate reviews
    of the existing generic H3 routes or of a future regional implementation.
    Offline JSON reading and schema validation functions remain available.
    """
    chain = "custom-pika-relay-foley"
    alias = "pika-relay-foley"

    def named(value):
        # Also covers an endpoint URL containing the registered Modal app slug.
        return alias in str(value or "").replace("_", "-").lower()

    selected = named(workflow) or named(endpoint)
    if config_path is not None:
        selected = selected or named(config_path)
        if not selected and config is None and Path(config_path).is_file():
            config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    if not selected and isinstance(config, dict):
        repositories = {
            str(item.get("repo_id", "")).lower()
            for group in ("models", "models_ext")
            for item in config.get(group, [])
            if isinstance(item, dict)
        }
        selected = ("pika-labs/pika-h3-flex" in repositories and
                    ("comfy-org/relayvsr" in repositories or
                     "tencent/hunyuanvideo-foley" in repositories))
    if not selected and isinstance(graph, dict):
        classes = {str(node.get("class_type", "")).lower()
                   for node in graph.values() if isinstance(node, dict)}
        model_values = {
            str(value).lower()
            for node in graph.values() if isinstance(node, dict) and isinstance(node.get("inputs"), dict)
            for key, value in node["inputs"].items()
            if key in {"unet_name", "clip_name", "vae_name", "lora_name"}
            and isinstance(value, str)
        }
        h3 = ("minimaxh3imagetovideo" in classes or
              any("minimax_h3_" in value or "pika_h3_flex_" in value
                  for value in model_values))
        selected = h3 and bool(classes & {"relayvsrconditioning", "hunyuanfoleyframes"})
    if selected:
        raise RuntimeError(f"{chain} is offline-only: ordinary Modal persistent storage is not authorized by the H3 community-license territory. Review a compliant regional storage/processing route before downloading, deployment or acceptance.")

def log_event(event, **fields):
    print(json.dumps({"event": event, "container_id": os.getenv("MODAL_TASK_ID"),
                      "time": time.time(), **fields}, ensure_ascii=False), flush=True)


def wait_for_server(port, proc, timeout):
    """Check actual ComfyUI HTTP readiness, not merely an open socket."""
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            raise RuntimeError(f"ComfyUI port {port} exited with code {code}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/system_stats",
                                        timeout=min(2, max(0.1, deadline - time.monotonic()))) as response:
                data = json.load(response)
            if isinstance(data, dict) and "system" in data and "devices" in data:
                return
            last = "unexpected system_stats response"
        except (OSError, ValueError) as exc:
            last = str(exc)
        time.sleep(min(0.5, max(0, deadline - time.monotonic())))
    raise TimeoutError(f"ComfyUI port {port} not HTTP-ready: {last}")


def stop_process(proc, label, timeout=10):
    """The launch CLI can spawn children. Terminate its isolated POSIX group."""
    started = time.monotonic()
    forced = False
    try:
        if os.name == "posix":
            # Popen(start_new_session=True) guarantees a dedicated group.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        elif proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            forced = True
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            proc.wait(timeout=5)
        if os.name == "posix":
            # The leader can exit before its descendants. A remaining group
            # must not continue writing files during the final Volume commit.
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                pass
            else:
                forced = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                # Confirm the group disappeared before permitting a final
                # commit; an unconfirmed exit is logged and deferred.
                deadline = time.monotonic() + 5
                while True:
                    try:
                        os.killpg(proc.pid, 0)
                    except ProcessLookupError:
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Process group {proc.pid} still present after SIGKILL")
                    time.sleep(0.1)
    finally:
        log_event("process_stopped", process=label, pid=proc.pid,
                  returncode=proc.poll(), forced=forced, seconds=time.monotonic()-started)
