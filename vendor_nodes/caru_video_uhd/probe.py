"""Model-free on-device check. Invoked in the ComfyUI environment, not by default."""
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]  # ComfyUI/custom_nodes/caru_video_uhd/probe.py
    sys.path[:0] = [str(root), str(root / "custom_nodes")]
    import torch
    from caru_video_uhd import CaruUhdPillowAB

    g = torch.Generator(device="cpu").manual_seed(31001)
    # Include real aspect/crop, saturated/negative values, edge ringing and chunk tails.
    clip = torch.rand((3, 1536, 2688, 3), generator=g, device="cpu").mul_(1.2).sub_(0.1)
    node = CaruUhdPillowAB()
    node.compare(clip, 3840, 2160)
    # Exercise accelerator input/output, values at 8-bit boundaries, and odd crop widths.
    grid = torch.arange(45 * 31 * 3, device="cuda").remainder(256).float().reshape(1, 31, 45, 3)/255
    node.compare(grid, 55, 33)
