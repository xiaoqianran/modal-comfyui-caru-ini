# Fixed-atlas reference appearance anchor (experimental, CPU-only)

This is an opt-in post-process for the already verified fixed-color capture.
It is not intrinsic albedo estimation, neural inference, recovery of unseen
materials, or a production setting. Existing Kandinsky and Modal defaults
are unchanged. Do not store diagnostic captures in Git.

```bash
CUDA_VISIBLE_DEVICES="" python -m kandinsky3d_lane.reference_anchor \
  --capture /path/to/fixed-color/capture --glb /path/to/fixed-color/textured.glb \
  --out /path/to/new/diagnostic --strategy appearance
# Optional softer low-frequency color residual:
CUDA_VISIBLE_DEVICES="" python -m kandinsky3d_lane.reference_anchor \
  --capture /path/to/fixed-color/capture --glb /path/to/fixed-color/textured.glb \
  --out /path/to/new/residual --strategy residual --sigma 4
python tests/probe_kandinsky_anchor_seams.py --capture /path/to/fixed-color/capture \
  --direct /path/to/new/diagnostic --residual /path/to/new/residual \
  --out /path/to/new/seam-ab.json
```

Inputs are the digest-verified actual six-view prediction, aligned RGBA,
fixed UV and surface position/normal, observed mask and original GLB.
The front direction is taken from the pinned upstream camera transform, not
fitted against the predicted color. An anchor requires agreement of source
alpha and rendered depth, valid camera rotation, position visibility,
front-facing normals and interior distance from discontinuities. It never
changes unknown texels or roughness/metallic. The new GLB replaces only the
baseColor PNG; all other bufferView bytes, material attributes and geometry
are preserved. Pixel corrections operate in linear RGB and save sRGB PNG.

The fixed robot, 150k faces, 2048² textures, and one existing L40S capture
were reused entirely on local CPU. No new model, Modal App or GPU allocation.
The image is stylized art, not a calibrated albedo target.

| Fixed-front observed render metric (103,869 interior pixels) | Original | Direct appearance | Residual sigma 4 |
| --- | ---: | ---: | ---: |
| Mean absolute sRGB difference to aligned image | .32627 | .06367 | .08550 |
| Median sRGB luma | .11678 | .42992 | .42909 |
| Reference median luma | .44423 | .44423 | .44423 |
| RGB atlas texels changed | 0 | 414,116 | 439,061 |
| Unobserved texels or MR channels changed | 0 | 0 | 0 |
| Rendered back pixels changed (112,968) | 0 | 0 | 0 |
| CPU anchor compute (seconds, excluding capture read / export) | — | .979 | 1.079 |

The inspection camera masks match the original captured depth, front
IoU .999973, back .999982. Silhouette agreement of aligned RGBA and depth
is .97893. Not a PBR lighting comparison. The prior geometric defect
(stretched feet) remains and the back is still the original generated
material. This cannot be considered a whole-object solution.

Seam QA approximates the same underlying geometry edge with a nearest
interior texel sample 1.25 atlas pixels inside each neighboring UV chart.
4,144 pairs passed geometry/observed correspondence out of 13,011 shared
chart edges. These pairs are nearby, not mathematically identical surface
positions. A reference art color boundary may increase color difference
even without a chart seam. We cannot claim seam-free results.

| Same underlying edge pairs | Original RGB L2 P95 | Direct | Residual |
| --- | ---: | ---: | ---: |
| Both strategies high confidence (233 pairs) | .00555 | .16820 | .05924 |
| Both strategies in transition (77 pairs) | .11041 | .23893 | .25299 |

The residual method reduces the high-confidence P95 but increases
transition P95 relative to direct appearance. Neither meets a production
seam parity criterion. Prefer direct for an explicitly user-reviewed
front appearance experiment; both remain disabled for production. New
tests cover exact MR/unknown preservation, same position across UV charts,
invalid camera/layout, low overlap, zero strength, and GLB readback.
