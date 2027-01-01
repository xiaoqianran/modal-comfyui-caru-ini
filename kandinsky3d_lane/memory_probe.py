"""CPU-only memory evidence, modeled after Direct3D mesh host snapshots.

This standalone replay helper does not change the accepted GPU worker.
Report actual current/peak controller fields only where exposed; process RSS
is not a substitute for aggregate cgroup memory or a billing receipt.
"""
from pathlib import Path

def _number(path):
    try:
        value=path.read_text(encoding="ascii").strip()
        return int(value) if value.isdecimal() else None
    except OSError:
        return None

def host_snapshot(cgroup_root=Path("/sys/fs/cgroup"),proc_root=Path("/proc/self")):
    cgroup_root,proc_root=Path(cgroup_root),Path(proc_root)
    v2=None;v1=None
    try:
        for line in (proc_root/"cgroup").read_text("ascii").splitlines():
            _idx,controllers,path=line.split(":",2)
            if not controllers:v2=path
            elif "memory" in controllers.split(","):v1=path
    except (OSError,ValueError):
        pass
    candidates=[]
    if v2 is not None:candidates.append(("v2-process",cgroup_root/v2.lstrip("/"),("memory.current","memory.peak","memory.max")))
    candidates.append(("v2-mounted-root",cgroup_root,("memory.current","memory.peak","memory.max")))
    if v1 is not None:candidates.append(("v1-process",cgroup_root/"memory"/v1.lstrip("/"),
                                       ("memory.usage_in_bytes","memory.max_usage_in_bytes","memory.limit_in_bytes")))
    candidates.append(("v1-memory-root",cgroup_root/"memory",
                       ("memory.usage_in_bytes","memory.max_usage_in_bytes","memory.limit_in_bytes")))
    current=peak=limit=source=None
    for label,base,fields in candidates:
        values=tuple(_number(base/name) for name in fields)
        if values[0] is not None or values[1] is not None:
            current,peak,limit=values;source=label;break
    rss=hwm=None
    try:
        for line in (proc_root/"status").read_text("ascii").splitlines():
            if line.startswith("VmRSS:"):rss=int(line.split()[1])*1024
            elif line.startswith("VmHWM:"):hwm=int(line.split()[1])*1024
    except (OSError,ValueError,IndexError):
        pass
    return {"cgroup_source":source,"cgroup_current_bytes":current,"cgroup_kernel_peak_bytes":peak,
            "cgroup_limit_bytes":limit,"process_rss_bytes":rss,"process_kernel_hwm_bytes":hwm}
