# ComfyUI 单图 3D 工作流：VecShape → Direct3D-V3 1.1 → SUPRA-Tex

**私有研究评估**。从历史隔离基线 0ea51cc 恢复最后实测的常驻三段工作流，
移入独立的 pinned native compatibility subset，不再依赖相邻的
modal-vllm-sglang 工作树或环境。模型权重仍使用同一个 model-store Volume V2
的 /inference 子目录和 /data/shared-hf，不重复下载现有已验收缓存。

CUDA 计算由三个自定义节点通过同一 GPU 子进程串联，ComfyUI 图执行在独立
CPU 环境（避免模型依赖冲突）。不是公开 Web UI。SUPRA 的 Qwen 材质适配器
及其他模型组件有独立许可证，当前明确只支持获授权的非商业研究；不是已完成
商业授权验证的资产服务。

历史同一集市样本真机结果见 [VALIDATION-20261230.md](VALIDATION-20261230.md)：
单张 PRO6000 连续第二次 ComfyUI Prompt 117.01 秒（实际 graph 查询/收集
117.37 秒）。迁移版仅本地 CPU 逻辑验收，**尚未重新构建云镜像或运行 GPU**。

## 快速使用

默认均为本地 dry plan，不访问 Modal 或 HF。支持 RGBA PNG 显式参考图，
最大 10 MiB、4096² 像素。无需历史账号中的集市样本。
运行例子中 profile/workspace 必须替换为经过确认的本人 Modal 账号。

~~~powershell
# 本地无费用的下载/缓存计划
uv run python chain3d/prepare_cache.py
# 本地计划：可见输入、GPU、版本、缓存和 2 个请求
uv run --with pillow python chain3d/app3d.py --gpu --repeat 2 --image D:/input/object.png
~~~

以下命令只有确实获得预算授权后才可用；--execute 才允许云端操作。
默认使用已有 model-store V2；CPU 缓存检查不下载，不静默迁移/覆盖其他缓存。
仅当确认需要缺失权重时，显式追加 --download（原始权重锁 55 文件，80.270GB）。
--audit 对现有缓存逐文件 SHA/Git blob 校验，可能产生额外 CPU、I/O 成本。
第一次下载的发布步骤也进行完整内容校验。

~~~powershell
# 仅 CPU 检查现有缓存
uv run python chain3d/prepare_cache.py --profile PROFILE --workspace WORKSPACE --academic-research --execute
# 如确认缺失，显式允许下载：
uv run python chain3d/prepare_cache.py --profile PROFILE --workspace WORKSPACE --academic-research --execute --download
# 短任务 CPU 预检 + 单卡PRO6000 两次推理；默认不开持久化部署
uv run --with pillow python chain3d/app3d.py --profile PROFILE --workspace WORKSPACE --academic-research --execute --gpu --repeat 2 --image D:/input/object.png
~~~

不加 --gpu 只进行云端 CPU 预检（仍需 --execute 和参考图），未授权时只输出
dry plan。可另行批准 --deploy 发布 min_containers=0 的私有 SDK 服务，
部署本身不带输入；--remote --gpu 带显式输入调用此服务。迁移版 SDK 调用
会拒绝旧版本服务的 CPU 证明，不会静默调用旧图。

--staged 按 01_shape、02_direct、03_supra、merged 顺序提交逐步扩展图，
供检查同一图中的网格复用；默认只提交 merged。历史 117 秒记录为 merged。
GPU 单卡 RTX-PRO-6000 SM120，最多 1 个容器、最小 0，2 秒空闲缩容，
没有自动重试。CPU 预检和 GPU 执行外设显式 timeout/startup_timeout；
异常取消当前 call，短任务 App 由上下文退出。运行结束还需独立核实拥有的
App/容器释放。没有将该行为描述为跨容器常驻。

产物输出到 Volume V2 /inference/model-results/comfy-chain3d/<运行ID>，
包含 result.glb、result.png、shape.json、report.json。返回 /data 前缀
需映射回 /inference 原始 Volume namespace。下载到尚不存在的本地目录：

~~~powershell
uv run modal volume get model-store /inference/model-results/comfy-chain3d/<运行ID> outputs/chain3d-<运行ID>
uv run --no-project --with numpy python chain3d/audit_glb.py outputs/chain3d-<运行ID>
~~~

后者验证 SHA-256、索引、有限坐标、法线、UV，并统计焊接几何边；这不是
完整打印、游戏碰撞或材质真实度门禁。

## 复用与依赖

- 迁移只采用 0ea51cc 隔离基线，不合入后续 CFG、稀疏体素、PNG 试验分支。
  保留历史可回顾的 sparse_windows 代码，但执行环境强制 CHAIN_PACKED=0；
  不能从 CLI 默认启用未经验证的注意力或材质优化。
- native/SOURCES.json 声明源 SGLang 4c8193f（与同期 fe5f47c 指定文件相同）。
  五个原生运行脚本和权重清单使用原始 Git blob 内容；本地缓存/构建公共模块
  仅裁剪所需功能。源码 SHA 不符或文件集改变时本地计划和执行均失败。
- 固定 WanGP、VecShape、ComfyUI、Sprint3D 代码版本与源文件哈希；
  继续使用 Python3.11、Torch2.10 cu130、Triton3.6、固定哈希的 FlashAttention、
  WGPKernels、SageGP wheel。普通 Comfy 与 WanGP 依赖仍按原有上游
  requirements 解析，并非所有 Python 包都形成了完整哈希锁。
- 同一容器多次调用重用 ComfyUI 进程、Direct3D 与 SUPRA 模型，
  VecShape 单独常驻子进程与其他加载并行。一次网格采样期间只复用与点无关的
  特征投影；不同图/任务仍独立推理，浮点无损二进制 PLY 交接。
- Triton 缓存存专用 comfy-chain3d-triton V2 Volume。迁移后只读写 v2 命名空间
  （GPU、驱动、Python、Torch、Triton 与本地执行源+上游图 SHA），不能直接信任
  旧版仅按 GPU 类型/ABI 命名的 zip。校验提取路径和类型，限制展开规模，
  应当限制 Volume 写入者。首次迁移冷启动可能重新 JIT；不要承诺立即复用原
  1306 个编译文件。常驻推理和后续同身份跨容器缓存仍适用。
- 未接入之前的 SUPRA CPU depth-admission 原型、Kandinsky 光照/颜色锚定或
  新模型材料节点，未声称解决全表面材质保真。

## 上游工作流参考

- visualbruno/ComfyUI-VecShape @ c25106be7d94e15d83ae6cc05f7f2d3ee6e1a355
- pixelartistry/PixelArtistry-Direct3D-V3-1.1 @ d53bd347ad3c31133c56c1501567bb80951c5468
- thatname/ComfyUI-SupraTex @ fcbd54aa212a6d7e9632defe99a2c3e2e50ceb61

merged.workflow.json 是可视化拓扑，merged.json 是实际 API 图；
原生桌面 ComfyUI 未安装私有适配器时仅能查看拓扑。market_floor.py 保留为
历史集市样例专用离线修复工具，不属于默认生成链。

## 本地验收

~~~powershell
uv run python -m unittest discover -s tests -p 'test_chain3d*.py' -v
~~~

图节点序列、跨任务隔离、缓存回读/损坏及危险路径拒绝、实际 dry plan、
源码/权重清单守卫、旧部署证明拒绝及本地 Modal SDK App 定义均测试；
未生成新云端 App、未下载权重、未申请 GPU。
