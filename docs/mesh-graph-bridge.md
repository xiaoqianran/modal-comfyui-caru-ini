# 3D 原生模型 → ComfyUI 迁移试验：统一 Mesh handoff

日期：2027-01-01。目标：将模型组合与 UI 放在 ComfyUI，保留已经单独 GPU 验收的精度、原生推理内核、共享权重和已有 117s 链路。**本次只提交可独立验收的 opt-in Python bridge、Comfy V1 node factory 与源码审计，未构建镜像、未启动 Modal/GPU、未部署也未注册到现有工作流。CPU 测试使用 mock native backend；不能报告为四个模型迁移跑通或实测加速。**

## 模型与 ABI 选择

当前推理代码参考 [modal-vllm-sglang 3aa24f8](https://github.com/xiaoqianran/modal-vllm-sglang/tree/3aa24f87e3e6eb197d479ccac9e4390929510e7a)，不使用 vLLM/SGLang 引擎。ComfyUI 只负责图编排；模型仍由原生栈运行。

| 模型 | 优先使用已有已验收入口 | 不改变的质量参数 | PRO6000 既有单模型实测 | L40S |
|---|---|---|---|---|
| TRELLIS.2 | `models/3d-002-trellis2-sage/sage_runner.py`：Fast-TRELLIS2 原始 Microsoft BF16 flows、FP16 decoder | 1536 cascade、每阶段12步、98304 token cap、2M面、双4K PBR PNG、原始 xatlas/O-Voxel | load55.41s + generation117.39s + export101.68s；278.11s 远程；Torch allocated37.45GiB | SM89 wheels 已静态审计；完整1536/4K峰值风险，未真机 |
| BLIP-3D v1.1 | `models/3d-003-blip3d/blip_worker.py`：官方 Pipeline.generate + decode + export_glb | 1024、官方24步预设、双2K PBR，原始混合BF16/FP32 + FP16 decoder，保留 geometry 模式 | load49.73 + condition/sample81.77 + decode22.13 + export10.68；173.19s远程，NVML峰28.95GiB | SM89候选，未真机 |
| Hi3D v1.0 | `runtime/refiners3d/worker.py:hi3d_refine`，原生 WanGP 同类 Mesh | BF16 DiT/SDPA，3段各25步，请求1536（历史真实自适应1456） | load10.28 + refine243.11 + export2.24 + commit3.15s；Torch alloc13.22/res17.59GiB | 不保证整链常驻；独立sm89候选 |
| UltraShape 1.0 | `runtime/refiners3d/worker.py:ultrashape` | BF16 autocast、32768 latents、50步、1024提取、FlashVDM/cubvh，原输入坐标和尺度恢复 | load14.66 + refine162.83 + export5.21 + commit2.40s；Torch alloc14.78/res23.87GiB | cubvh需SM89专门CPU image层编译；未真机 |

这些是历史独立单模型输入/配置数据，不是迁移后速度，也不是相同任务质量排名。48GiB 与96GiB不能按各自单模型峰值简单相加：同时常驻载入、GPU上下文、临时张量、计算峰、宿主 RAM 和缓存都需实测。

### 为什么不直接安装所有社区节点

- [Comfy-Org 原生 TRELLIS.2/Pixal3D 教程](https://github.com/Comfy-Org/docs/blob/main/tutorials/3d/trellis2.mdx) 已有 shape / texture / MESH / UV bake 流程；[官方 workflow](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/3d_pixal3d_trellis2_image_to_model.json) 使用 INT8 ConvRot diffusion。Hugging Face [官方 Comfy 权重目录](https://huggingface.co/Comfy-Org/TRELLIS.2/tree/main/diffusion_models) 同时有 10.3GB BF16 与5.25GB INT8，不能因官方图默认INT8就换掉原始 BF16。先复用现有分组件缓存，原生 Comfy BF16 merged 线路作为单独精度/速度 A/B 候选，禁止未经授权重复下载。新版 Comfy native MESH API 和旧图 pin 908b255d 未证明兼容。官方公开 issue [#16027](https://github.com/Comfy-Org/ComfyUI/issues/16027) 的 CK attention 形状异常与 [#16100](https://github.com/Comfy-Org/ComfyUI/issues/16100) 的 upsample grid 口径问题是待验证报告，不等于我们的原生 CUDA 路线存在同样问题。
- [visualbruno/ComfyUI-Trellis2](https://github.com/visualbruno/ComfyUI-Trellis2) 已提供 MESHWITHVOXEL / TRIMESH、分阶段 sampler、PBR texturing、多视角实验与 GPU atlas。但作者 fork 改过 remesh/坐标和 sampler，不用直接替换已通过原始轮廓与精度的 Fast-TRELLIS2。之前 Sprint3D 跨UV材质一致性不通过；任何 pack 的 GPU atlas 仍须同一网格、材质 A/B 验收。
- [Salesforce BLIP-3D](https://github.com/SalesforceAIResearch/BLIP-3D/tree/11c74fd38a1370fd15e35e29cda133c8564d1c40) 有独立 shape/texture towers、Qwen+DINO 条件、decode/export，尚未核实官方可直接部署的 Comfy 节点；原生 adapter 最短。BLIP 的 patched O-Voxel Python exporter 保留 alpha 处理，不能覆盖 TRELLIS worker 的同名原始模块。原有私有非商业研究及 DINO 官方授权门禁不可降级。
- [visualbruno/ComfyUI-Hi3D](https://github.com/visualbruno/ComfyUI-Hi3D) 已提供 TRIMESH → refiner → TRIMESH；作者验证的是 cp312 Torch2.9.1/cu128/spconv2.4/5080，不是现有 cp311 Torch2.10/cu130/SM120 的 WanGP 版。另有 [Aero-Ex 纯 Comfy 原生节点](https://github.com/Aero-Ex/ComfyUI-Hi3D) 使用 Comfy sampler/repacked weights，必须另验 BF16、frame/质量。原生 WanGP 与现有 Direct/SUPRA ABI 最接近，优先将可选 Hi3D 路线置入该 native worker；仅在现有 refiner source/weights/cache 完整匹配时接入。Hi3D Open License 和必要 attribution 继续适用。
- [UltraShape 官方](https://github.com/PKU-YuanGroup/UltraShape-1.0) 的粗网格势依赖 CPU sharp-edge 采样/归一化与原生 cubvh；[Hahihula Comfy wrapper](https://github.com/Hahihula/comfyui-ultrashape)、[jtydhr88 wrapper](https://github.com/jtydhr88/ComfyUI-UltraShape1) 提供 mesh/path→refine→mesh，但依赖、旧 CUDA wheel 或 CPU memory/offload 口径不同。保留已验收的完整 checkpoint（含 DINO conditioner）与已编译 cubvh，不换旧 cu12 wheel，不擅自降低步数。现有私有路线明确 US compute 并遵守上游地域许可，不能跟随普通全局调度默认覆盖。

## 已实现：少依赖 handoff，不创建第二个引擎

```text
ComfyUI graph (CPU / graph interpreter)
  CaruBridgeMeshInput / CaruBridgeGenerate
                │ JSON job-scoped handle (~200 bytes or less)
  CaruBridgeGeometryOnly (显式丢弃旧材质)
        → CaruBridgeRefine → CaruBridgeMaterial
                │
  CaruBridgeMeshOutput → 只在最后执行原生 GLB exporter
               ──────────────────────────────────────
native worker  JobScope: actual device tensor / native Mesh / O-Voxel
               原模型权重由既有 recipes 加载并管理，不经过图节点
```

- `mesh_graph_bridge.bridge`：native object handle（不可 pickle 持久化、禁止跨 job 复用）、几何/OVoxel-PBR/baked-PBR 三种状态、坐标 frame 及局部/已验证米单位。几何 refiner 和 SUPRA 必须接收 geometry。纹理模型本体的 voxel 支撑不得在旋转时破坏，若后续精修需明确丢弃其旧材质。
- `mesh_graph_bridge.native`：使用实际存在的原生调用形状，TRELLIS BF16 原生 PBR、显式 shape-only 跳过 texture flow（同 1536 cascade，不能声称跳过权重载入）、BLIP generate/decode；Hi3D scoped SDPA 由既有 `hi3d_refine` 负责；UltraShape 原生 `ultrashape` 接口使用 CPU trimesh（显式转换，不再写入中间 GLB）；SUPRA 只接收 geometry，4K。精度与步数不重写。原始 TRELLIS/BLIP exporter 坐标从 native `(x,y,z)` 变为 glTF `(x,z,-y)`，旋转行列式为+1，面顺序保留。WanGP Mesh 的 vertices=float32 / faces=int64；O-Voxel faces/int32需在原设备转换，不假称零字节分配。生成资产本地归一化尺度不是米。
- `mesh_graph_bridge.nodes`：依赖注入 WorkerPort 与 **opt-in** Comfy V1 class mapping；无自动 NODE_CLASS_MAPPINGS，调用者必须先完成真实 worker source/ABI/许可证 gate。仅允许已启用的模型后端与准备好的32-hex token（不是任意路径），同一 worker 单活动 job，失效句柄拒绝、错误关闭其 job、Comfy graph stateful handle 禁止跨请求缓存；模型权重仍由独立 native worker 管理。
- License 参数缺省拒绝：TRELLIS/BLIP 明确 DINO 授权状态，BLIP 仅 private noncommercial；Hi3D/SUPRA 需完成相应 license review；UltraShape 需现有 US compute profile/许可核验。**布尔参数不是授权本身**，调用者必须从真实 CPU/GPU 许可、账户和实际区域回执设置，不能由公开节点输入伪造。
- **同进程/同一兼容模型 worker** 可以保留 tensor/native object 到下一阶段。不同 ABI 的 BLIP（transformers5.2、patched exporter）、TRELLIS（transformers4.57.3）、UltraShape（transformers4.37.2、diffusers0.30、cubvh）不能直接混装/共享 Python 指针。先验证各自模型 lane，再研究 worker 间明确 binary shared-memory / CUDA IPC handoff（带 dtype/device/mesh ownership/lifetime/ABI 校验），并测真实开销。当前 bridge **没有实现跨 ABI 的零拷贝**；UltraShape 算法 CPU sharp-edge sampler 仍存在。

## 上线前剩余门禁与先后顺序

不以原项目目录名判断 engine，不删除 SGLang 仓中的可用验收入口，直到 Comfy 真机同质通过。建议迁移构建从固定原仓 commit（见上）导出带路径/内容 SHA 的源包，使用原有 Volume V2、weight lock 和各 lane 的预编译 wheels；禁止跨模型缓存别名、重复权重下载和脏工作区源复制。不能靠隐式本地 sibling 路径维持正式服务。复用已验证官方/社区 CUDA wheel，不引入统一依赖大杂烩；镜像 source overlay 应保持字节确定、独立 ABI 缓存。原 Hi3D/UltraShape shared worker `images.py:image_for`、TRELLIS `acceptance.py:build_image`、BLIP `acceptance.py:image` 是待接入的实际 image factory；图 CPU interpreter 与 native Python 分离的现有架构可保留。

1. **最短 P0 Hi3D**：WanGP native worker 加可选 refiner 路由；复用 `paths/hi3d_refine/observe_hi3d_resolutions`，保留 load/SDPA/三 pass 与动态实际分辨率证据。已有 `files_locator` 和 checkpoint path 全局状态必须核验不会覆盖 Direct/SUPRA 的权重路径。显式 adapter 输入 shape/null material。用同一粗网格验证 GLB/PLY coords/index、frame drift、面数、轮廓与真机成本，只有验收才替换默认。不要把 Hi3D/Direct 串在一起当默认（两者都是精修器）。
2. **P1 TRELLIS.2**：原始 native BF16 作为独立生成器，geometry-only arm 同 shape latent/seed/12步比较，与同一次 PBR path 的 decode shape 保真；只在调用 native UV export 时读 PBR。现有 native export 先 `mesh.simplify(16777216)` 再 O-Voxel GLB。geometry-only raw output 可能31M+面，输入 refiner 前必须有显式原生面预算、验证及可选用户批准简化，不能无界吞入或默默减面。现有 CPU material diagnostic 与 UV/xatlas quality gate 不删。
3. **P2 BLIP-3D**：private study lane 独立安装原 pin / patched alpha exporter，绑定单参考路径及同一 job hash；1024 geometry-only 可避免 texture tower，原 decode 可能仍载入 texture decoder（不要虚报显存）。多视图必须明确主参考与 frame/pose，不能把不同视角强行认作同一正面；研究许可不允许生产/公开商业归档。
4. **P3 UltraShape**：单独 cu130/torch2.10/cubvh worker，CPU sampler 输入是 trimesh 数组，不需要 GLB roundtrip；进 WanGP/SUPRA 前显式 dtype/device/单位转换。固定种子之外 upstream surface sampling 有熵，A/B 固定实际 coarse/surface samples 或报不确定性。
5. 每 lane 依次 CPU gate：source&weight SHA、许可、真实 imports、Comfy graph schema、socket 传输、reference/mesh provenance、stage type/coordinates、CPU edge fixtures。再在用户批准的 GPU 数量/时间内单 PRO6000 真机，同输入/采样/分辨率/bake/显存/计费，证明中间 payload 无 GLB；分别记录 warm、load、compute、handoff、export。L40S 另测，不默认变更。失败停止明确 App 并验证释放。未经上述真机验收不迁移生产、不宣称达到原有117秒。

## 已验证（CPU 模拟）

```bash
# optional NumPy tests; base environment can skip those but still checks worker contract
uv run --offline --no-project --with pytest --with numpy python -m pytest -q tests/test_mesh_graph_contract.py tests/test_mesh_graph_bridge.py
```

13 项通过，包括同一对象引用、mock node 入口两次热 session、JSON handle 没有 mesh payload、foreign/stale/失败拒绝、路径不允许、Trellis shape-only 验证调用顺序且不含 texture、原始轴变换、WanGP dtype 保真、坐标单位、许可证缺省拒绝、BLIP geometry/PBR、Hi3D/SUPRA 链与 UltraShape 显式 CPU handoff。无 NumPy 环境4通过/1跳过，包可直接 import，无 Torch/ComfyUI/Modal 依赖。测试不是 CUDA/ComfyUI 真机整图验收。
