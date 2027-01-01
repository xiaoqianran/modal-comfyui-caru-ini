# WorldMirror 2 → fVDB 场景网格
在本仓库维护一个独立的离线 GPU 后处理模块，不依赖 ComfyUI 自定义节点，不经 HTTP，不重新生成 H3 或重跑 WorldMirror。既有工作流和线上服务不变。产出是带顶点色的三角网格 PLY；不是 PBR 材质、闭合碰撞体或已经验证的导航网格。

## 两条路径
- direct：输入 RGB、逐像素线性相机 Z 深度、OpenCV c2w 和 K → 稀疏 TSDF 加权融合 → Marching Cubes。无相机姿态的高斯 PLY 不满足这个接口。
- splat：在完全相同的相机上调用官方 fVDB Reality Capture 的 GaussianSplat3d 及 tsdf_from_splats 光栅化、拒绝低 alpha、融合深度，之后使用与官方 mesh_from_splats 相同的 Marching Cubes 和顶点色采样。
- 两路的图像、输出分辨率与体素尺度一致；深度和背景信息本就不同。现有 Building 没保存天空/前景置信度，A 只能拒绝透明、无效或非正深度。B 的 alpha 阈值为 0.1。这里的坐标是预测模型的**相对单位**，不是米。
- 没做 DLNR 多视图立体估深，不将基础光栅 TSDF 的成绩标作高质量 DLNR；使用单独权重和基准才能比较它。
- 相同进程按 A/B/B/A 跑，所有输入和高斯只加载一次；融合网格每轮重置。计时区间 CUDA 同步，分别记录渲染、融合、表面采样、传回 CPU、持久化、质量检查。GPU 请求完成即释放，不维持付费闲置。留下的缓存是 CPU 构建的镜像层，本设计不保证下一容器仍有 GPU 显存内容。

## 验证步骤
1. PC2 的私有 Building 文件先用 `python -m fvdb_mesh.prepare --result-root <WM2导出目录> --images-root <原始图片目录> --manifest <历史manifest.json> --output <新目录>` 检查 SHA、视图顺序、相机和浮点深度；此适配器显式针对 32×512²原图到32×504²深度的 fixture。仅 CPU，需要 NumPy 与 Pillow。
2. `modal run -m fvdb_mesh.modal_run --mode preflight` 只启动 CPU，确认官方二进制可导入。SM120 的核心算子用固定的 Linux wheel：fVDB core 0.7.0+pt214.cu130、Reality Capture 0.7.0、Torch 2.14.1+cu130。上游的非必用 SAM2 为继承的 Python 包依赖，CPU 打包时关闭其可选 CUDA 扩展，未拉取 SAM 权重。
3. `modal run -m fvdb_mesh.modal_run --mode stage --input-dir <新目录> --key building32` 只上传到专用 V2 卷，遇到已有文件拒绝覆盖。不把模型/图片/生成资产提交 Git。
4. 在明确同意付费且完成 CPU 预检后：`modal run -m fvdb_mesh.modal_run --mode compare --key building32 --output <本地结果目录>`。只分配一张美国区 RTX PRO 6000，无自动重试，单次调用上限 540 秒。报告与两份 PLY、两幅对照图下载至 PC2，并检查 SHA256。无需长驻部署。
5. 质量报告是输入视角的几何一致性检查，不是独立真值。JPEG 每列上方为输入、下方为网格顶点的可见色，空像素不代表三角面渲染必有同样的洞。另做真实渲染留出视角、人工检查几何、网格修补和碰撞/导航验证后，才能用于 AgentScape。

上游依据：[0.7.0 核心](https://github.com/openvdb/fvdb-core/tree/540a8d83b8685bf9827779d72a33a361767b5ed5)、[固定版融合源码](https://github.com/openvdb/fvdb-reality-capture/blob/1a65be6f7477612d6df9f5fed0e6dd6888d9a6b5/fvdb_reality_capture/tools/_tsdf_from_splats.py)、[官方完整教程](https://github.com/openvdb/fvdb-reality-capture/blob/1a65be6f7477612d6df9f5fed0e6dd6888d9a6b5/docs/tutorials/radiance_field_and_mesh_reconstruction.md)。官方教程有其独立的输入和场景，勿用其时间冒充此处实测。

## 2026-12-31 · Building 本机轮次记录
一张 RTX PRO 6000 Blackwell，32 个相机、504²、3,266,297 个输入高斯。相同进程按 A/B/B/A 顺序，体素 0.00164268、截断 0.00492804（均为模型坐标单位）。没有给每条路线单独冷启动，因此首次结果不能比较引擎冷启动。

| 路径 | 首次几何 / 同进程再次几何 | 热传回 CPU / 写 PLY | 顶点 / 三角面 | 峰值 allocated / reserved |
| --- | --- | --- | --- | --- |
| A 原生深度 | 16.245 / 0.321 秒 | 0.096 / 1.561 秒 | 8,441,820 / 15,448,325 | 3.762 / 4.912 GiB |
| B 直接读原始 Gaussian PLY | 0.828 / 0.400 秒 | 0.072 / 0.977 秒 | 5,493,054 / 9,650,110 | 2.646 / 3.422 GiB |

热 A：融合 0.259 秒、提面/颜色 0.063 秒。热 B：上游光栅设备计时 0.108 秒，融合等其余时间 0.250 秒、提面/颜色 0.041 秒。单次热样本，不作为稳定吞吐 SLA。原始输入读取 0.598 秒、高斯加载 0.800 秒；完整 worker 内部四轮、两次导出、质检与摘要计算 31.178 秒，不含启动、下载、账单余量。四个产物下载后独立 SHA-256 校验一致。

A 在四个输入视角的投影覆盖 87.35%–100%，各视角相对深度误差中位值 0.19%–0.45%。金色屋顶、层叠屋檐可辨；远景有空白、轮廓边缘有噪点。该结果只用于视觉预览，不证明水密、物理接触或可导航。

**B 的透明度兼容性：** 历史 WorldMirror 导出器在 `opacity` 写入线性概率（实物全范围 0.000816–1，中位数 0.40625），标准 fVDB PLY 却把这一列解释成 logit。上面实测的 B 是直接读取，结果**不能作正确透明度或材质保真的验收**。使用 `--opacity standard-logit` 可重放这一路径。针对本适配器生成的 WorldMirror 输入，新默认值 `worldmirror-linear` 会显式把概率转换为 logit，再传给 fVDB；标准 3DGS 文件必须明确选择 standard-logit，不能靠概率取值范围猜测。该修正已通过 7 项本地 CPU 测试和独立云端 Torch CPU 断言，没有追加 GPU 重跑。A 不读高斯透明度，不受影响。
## 2026-12-31：Orbit/Camera Motion 接入（CPU接口已验证）

保留同一份 prepare、direct_tsdf 及 Marching Cubes 实现；不安装另一个桥接模型，不需要先训练 Gaussian。新目录输入支持16–32个按字典序严格对应的视角和16–32张深度；可使用 Orbit 的 SHA-256 receipt 显式确认选取帧、顺序和像素内容。不允许按 min(n) 静默丢帧。官方 WM2 resize 为最长边不超过 target、14 像素 patch 向下取整、短边按比例取整和必要的中心裁切。同一视图组必须同分辨率；保留模型输出的 processed-grid K，不再次缩放。512²→504²；768²→518²。若保留 sky mask，官方 PNG 的白色为天空、黑色为保留区，由代码与二值门禁确认；背景不等于自由空间。

在已授权地域、完成实际视频质量验收及完整 WM2 输出之后，使用：

```sh
python -m fvdb_mesh.prepare --result-root WM_OUTPUT --images-root ORBIT_OUTPUT/views --image-receipt ORBIT_OUTPUT/receipt.json --manifest WM_OUTPUT/manifest.json --output NEW_ALIGNED --direct-only --use-sky-mask
python -m fvdb_mesh.direct NEW_ALIGNED/scene.npz NEW_MESH.ply
```

该新镜头流程当前只有源代码与 CPU 接口测试、历史模型输出的结构验收；不宣称 GPU 视频/新场景融合已成功。合成矩形16帧测试涵盖 768×512→518×350、RGB/Z对齐、K不变、sky mask 极性、SHA错误和错序拒绝。使用 H3 时须遵守其额外地区限制，**不能执行前面历史 US Volume 测试方式**。参考新 workflow SOURCE.md 的 JP-only Sandbox。

下一轮几何验收应在同一可复现房间、同一批经过固定相机采样的图上对比：真值深度→fVDB（融合器隔离测试）、预测深度→同fVDB，以及训练后Gaussian→同一提面策略（可选）。利用独立已知门宽或实际标定点仅做一个统一全局尺度，不为每个视角任意调比例。保留至少一个输入以外的验证视角，比较实际网格渲染Z、覆盖、表面距离、门/墙与胶囊扫掠。原生3DGS trainer可优化照片一致性，但不是碰撞正确性的先决条件或保证；从生成视频估出的场景不能自动标为米制。

### JP-only WM2/Fusion Scratch runner

`python -m fvdb_mesh.worldmirror2_sandbox preflight` starts only a CPU Sandbox, clones pinned official WM2 source without checkpoints and imports WM2 Pipeline and the existing fVDB 0.7 prebuilt CUDA interface. CPU import was verified on 2026-12-31 with Torch2.14.1+cu130 SM120 wheel, the upstream SDPA replacement previously exercised in the WM2/B200 experiment, no weight download, no GPU allocation. The missing requests import was resolved using a 4.25s incrementally built dependency layer; existing Torch/fVDB wheel layers reused. Sandbox terminated after each gate.

For explicitly authorized private JP inference and physically China local storage:

```sh
python -m fvdb_mesh.worldmirror2_sandbox accept --inputs ORBIT_OUTPUT --output NEW_WORLD_OUTPUT --confirm-licensed-jp-and-china-local
```

The controller checks 16 selected PNG SHA receipts, actual strict jp placement, one SM120 PRO6000, exact WM2 model SHA-256 + pinned config git-blob hash before load, no camera prior, predicted-camera nondegeneracy, and aligned source sky masks. The worker releases inference weights before existing fVDB direct mesh extraction. This produces predicted points, initial Gaussian splats and a vertex-colored mesh, not a trained Gaussian model, validated collision proxy or metric scene. All result files are independently hash checked on the authorized local recipient; no weights, outputs, snapshots or user media are committed to an ordinary Modal Volume. Maximum Sandbox lifetime 600s; roughly $0.99 GPU-only plus CPU/RAM (~$1.12 indicative compute ceiling at 1.75× narrow-region price), transfer/build separate. No retry or B200 fallback. This wait-for-H3 route has passed CPU import and local tests; new GPU inference remains unverified.

2027-01-01 调度调整：仅检查软件与合成张量的独立 CPU preflight 默认全球计算。历史 Building A/B 使用 HY-World 模型生成的受限数据，仍保留已确认的美国区域；WM3 + Delta3R 独立模型基准同样不能因代码开源而推断权重许可覆盖全球。H3 共享 Sandbox 现支持明确的合法区域候选池；详情及确认参数见 [H3 工作流 SOURCE](../workflows/custom-h3-orbit-worldmirror/SOURCE.md)。此前的 JP 测试记录保持原样。