# ComfyUI 单图 3D 工作流

私有研究评估。图由 ComfyUI 0.50.0 的本地 API 执行，CUDA 计算由三个自定义节点通过同一私有子进程串联。ComfyUI 自身运行在独立 CPU 环境，避免 Transformers 和 CUDA 分配器冲突。无需开放 Web 端口。SUPRA 材质模块涉及 Qwen 研究权重，商用前需另行核实授权。

在项目根目录运行以下 PowerShell 命令。使用已有 model-store 的账号，默认参考图为该卷中历史集市 RGBA PNG。自定义图片应为透明背景 RGBA PNG，最大 10 MiB，像素总数不超过 4096²。

~~~powershell
$env:MODAL_PROFILE='huaianer'
.venv\Scripts\python.exe chain3d/app3d.py --deploy
.venv\Scripts\python.exe chain3d/app3d.py --remote --gpu --image D:\input\object.png
~~~

去掉 --gpu 只执行 CPU 预检。加 --staged 会按 01_shape、02_direct、03_supra 的顺序向同一个 ComfyUI 进程提交逐步扩展的图，随后提交 merged，利用 ComfyUI 缓存复用网格。默认只提交 merged。相机对齐、UV 和贴图沿用 WanGP 原生处理器及 Sprint3D 适配。输出保存到 model-store 的 /inference/model-results/comfy-chain3d/<运行ID>/，包括 result.glb、result.png、shape.json 和 report.json。每次调用单卡 PRO6000，最多一个容器，空闲窗口 2 秒，无自动重试。

构建依赖相邻仓库 modal-vllm-sglang/models/3d-001-wangp-pixal3d 和该仓库的 runtime。模型下载使用相邻仓库现有 model.vecshape.candidate.json 的 CPU 下载流程。GPU 使用离线缓存。云端部署后可单独通过 SDK 调用 check(data) 和 run(proof, data)，data 是 PNG 字节。

## 上游参考

- visualbruno/ComfyUI-VecShape @ c25106be7d94e15d83ae6cc05f7f2d3ee6e1a355，vecshape_image_to_mesh.json
- pixelartistry/PixelArtistry-Direct3D-V3-1.1 @ d53bd347ad3c31133c56c1501567bb80951c5468，01_Full_Quality
- thatname/ComfyUI-SupraTex @ fcbd54aa212a6d7e9632defe99a2c3e2e50ceb61，3d_pixal3d_trellis2_lowres_hi3d_refine_image_to_model.json

上述工作流用于核对输入输出。这里的 API 图使用 Caru 自定义节点，需要本项目运行环境。

merged.workflow.json 是可视化排版，merged.json 是实际提交给 ComfyUI 的 API 图。节点中的 reference.png 由任务指定的 RGBA 输入提供，依赖私有容器挂载和环境变量。普通桌面版未安装适配器时只能查看拓扑。

将远程返回的 /data/ 前缀替换为 /inference/ 后即可下载。请使用尚不存在的本地目录。

~~~powershell
.venv\Scripts\modal.exe volume get model-store /inference/model-results/comfy-chain3d/<运行ID> outputs/chain3d-<运行ID>
uv run --no-project --with numpy python chain3d/audit_glb.py outputs/chain3d-<运行ID>
~~~

核查脚本验证 SHA-256、索引范围、有限坐标、法线与 UV，并在合并相同位置后统计边界和非流形边。该统计不代表资产已满足打印或游戏性能要求。

## 连续任务与编译缓存

同一容器内的多个请求复用 ComfyUI、Direct3D 和 SUPRA。VecShape 使用独立常驻子进程，首次与其他模型并行加载。后续请求复用 DiT、DINOv2 与解码器，按任务独立采样并写出浮点无损二进制 PLY。只在一次网格采样期间复用同一份形状特征的键值投影。每次请求都有独立的临时目录和图输入 ID，避免误用上一份网格。工作流的 image 字段由 SDK 注入，使用 CLI 的 --image 传递 PNG。异常或模型指纹变化时销毁原进程组。空闲窗口仍为 2 秒，容器释放后需要重新加载模型。

Triton 编译文件先写入本地，首轮完成后打包到专用 Volume comfy-chain3d-triton。按显卡、驱动、Python、Torch 和 Triton 版本隔离。该卷包含可能被加载执行的二进制文件，只应允许受信任的构建服务写入。编译命中与自动调优耗时需分别观测。

~~~powershell
.venv\Scripts\python.exe chain3d/app3d.py --remote --gpu --repeat 2
~~~

这条命令会实际计费两次推理。比较日志中的 Prompt executed、STAGE_RESULT、reused，不能以 SDK 返回时间直接替代 ComfyUI 请求耗时。重复输入仍重新推理。CPU 预检、容器初始化和 Volume 提交时间另计。

## 集市地板

market_floor.py 是集市校验样例专用的离线修复工具，按参考图哈希、原始 GLB 哈希和地板采样范围检查。它保留原 GLB，另存 market-floor.glb。嵌板颜色取自相邻木板的基础色中位数，嵌板独立闭合，不会合并原网格上的非流形边。

~~~powershell
uv run --no-project --with numpy --with pillow python chain3d/market_floor.py outputs/chain3d-merged
~~~

## 稀疏窗口实验

默认 CHAIN_PACKED=0，保留 WanGP 原生注意力。仅在需要对照时为本地构建或部署进程设置 CHAIN_PACKED=1。已部署的 --remote 调用沿用部署时配置。实验实现用 FlashAttention varlen 分别处理普通与偏移分区，保留窗口内排序。检查每类张量形状首次调用时相对原版的 L2 误差，超过 0.025 停止。该检查不保证几何等价。

连续请求请查看 shape.json 的 worker_pid、sequence、job、load_seconds 以及 grid_cache。只有在同一个 GPU 容器内，进程序号递增且新任务 ID 对应的文件校验通过，才能认定常驻复用。不同请求的输出均独立保存。空闲后再次触发可能重新冷启动。
