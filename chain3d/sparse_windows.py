"""Batch independent Direct3D windows without padding or cross-window attention."""
from contextlib import contextmanager


def partition(spans, tokens):
    ends = [0]
    for start, stop in spans:
        if start != ends[-1] or stop <= start:
            raise ValueError("Invalid attention spans")
        ends.append(stop)
    if ends[-1] != tokens or len(ends) < 2:
        raise ValueError("Incomplete attention partition")
    return ends, max(b-a for a,b in spans)


@contextmanager
def packed_windows(enabled=True):
    import torch
    from models.direct3d_v3 import dit
    from flash_attn import flash_attn_varlen_func
    original = dit.Windows.attend
    stats = dict(calls=0, windows=0, fallback=0, checks=[])
    checked = set()

    def attend(plan, q, k, v):
        if (len(plan.spans)<2 or q.dtype not in (torch.float16,torch.bfloat16)
                or q.shape[-1] > 256 or q.shape[-1] % 8
                or q.shape != k.shape or q.shape != v.shape):
            stats["fallback"] += 1
            return original(plan,q,k,v)
        if not hasattr(plan,"_caru_packed"):
            ends, maximum = partition(plan.spans,len(q))
            plan._caru_packed = torch.tensor(ends,device=q.device,dtype=torch.int32),maximum
        cu, maximum = plan._caru_packed
        qs,ks,vs = (x.index_select(0,plan.order) for x in (q,k,v))
        packed = flash_attn_varlen_func(qs,ks,vs,cu,cu,maximum,maximum,dropout_p=0.,causal=False)
        out = torch.empty_like(packed).index_copy_(0,plan.order,packed)
        key = (len(q),len(plan.spans),q.shape[-1])
        if key not in checked:
            reference = original(plan,q,k,v)
            delta = (out.float()-reference.float()).norm()/reference.float().norm().clamp_min(1e-8)
            if not torch.isfinite(delta) or delta.item()>0.025:
                raise RuntimeError(f"Packed attention relative error {delta.item()}")
            stats["checks"].append([*key,delta.item()])
            checked.add(key)
        stats["calls"] += 1
        stats["windows"] += len(plan.spans)
        return out

    try:
        if enabled:
            dit.Windows.attend = attend
        yield stats
    finally:
        dit.Windows.attend = original
