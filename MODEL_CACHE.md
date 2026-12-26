# 公共模型缓存下载

保持一个公共模型 Volume、HF 原生缓存及 ComfyUI 软链接。HF 文件通过
`modal-benchmark` 下载、校验后发布到现有缓存；外部 URL 继续使用原下载器。
使用约束：同一时间只运行一个完整 Workflow 下载任务；内部仍然并行启动多个容器。
没有增加服务、分布式锁、额外 Volume 或部署步骤。

```powershell
$env:WORKFLOW = "010-minimax-h3-bf16-b200plus-suite"
uv run modal run download-models.py
```

`MODEL_DOWNLOAD_SHARDS`、`MODEL_DOWNLOAD_SHARD_TARGET_GB` 和
`MODEL_DOWNLOAD_WORKERS` 仅控制外部 URL 下载；HF 下载容器数由独立的 `MODEL_HF_DOWNLOAD_WORKERS` 控制，默认 auto（自动规划 1–8），也支持显式整数 1–8。
两个下载入口都使用同一套逻辑，依赖官方 PyPI 的 `modal-benchmark>=1.5.2,<2`。
Volume V2 默认使用 persistent 调度，Writer 每轮仅 Reload 一次并动态领取任务包；默认混合分组，≥64 MiB 文件独立领取，小文件批量领取，单个超限文件不切分。默认 4 个小文件线程（小于 64 MiB）、跨包合并提交（16 文件 / 16 GiB / 45 秒任务边界），Xet 固定并发 8，安全补位默认关闭。Coordinator 为不可抢占 CPU 容器（该函数 CPU/内存目录价 3 倍），Writer 保持可抢占。升级前先停止旧下载作业。
同一 Worker 配置同时传递给 `max_workers` 和 `download(workers=...)`；只在存在缺失 HF 模型时创建下载器，使用 `xet` 验证模式，由 Modal 选择地区。Coordinator 在 Writer 提交后刷新 Volume、验证凭证，并通过 Volume SDK 回读完成标记；ComfyUI 再核对同一份清单和凭证，随后同卷移动发布到 HF 原生缓存，不重复计算整个权重的 SHA-256。项目不提交 `uv.lock`。
刷新本地依赖可运行以下命令，更新到当前可用的兼容稳定版本；普通推理不会自动联网升级依赖。1.5.2 含匿名下载修复，本项目保留既有 Secret 选择与精确缓存发布规则。

```powershell
uv sync --upgrade-package modal-benchmark
```

默认使用已固定的 commit：优先读取 `.workflow-pins/<workflow>.json`，没有时兼容
`.workflow-revisions/<workflow>.json`；首次解析 main 后，下载开始前持久化 pins。
中断后的普通重试仍用这些 commit。`models.json` 的每个 HF 条目可指定 `revision`。
主动更新未显式设置 revision 的条目：

```powershell
uv run modal run download-models.py --update
```

读缓存使用成功发布的 `.workflow-revisions`，pending pins 不影响 ComfyUI。
更新失败后普通重试继续新 pins；要撤回到旧版本，可在 models.json 显式指定旧 commit。

清单解析与缓存检查在同一个 CPU 容器完成。全部文件命中且成功版本记录一致时直接结束。
普通缓存命中仅检查是否为非空普通文件及大小，不重新计算全文件哈希。
权限及 IO 异常会报错，不再当作普通缺失。
HF 文件使用 modal-benchmark 的 Xet 生产验证：可信 Xet 下载记录传输结果与版本，非 Xet 文件通过官方 HF HTTP 下载并记录 ETag；Coordinator 验证已经提交的文件凭证，再通过 Volume SDK 回读完成标记。合并阶段核对精确清单、凭证和大小：对可信 Xet/HTTP 凭证容忍跨容器修改时间漂移，普通摘要凭证仍核对修改时间。此模式不保证提交后逐字节 SHA-256 审计，不能与 strict 校验等同。
benchmark 使用独立任务目录和自身的恢复机制，不再使用 HF 原生缓存的 .incomplete。任务目录根据本次缺失的 HF 文件清单确定，避免不同缺失集合错误复用同一个完成标记。
合并阶段先验证 benchmark 完成标记与文件凭证，再以同 Volume 重命名发布；发布完成检查使用文件大小。缺少或不匹配的凭证会拒绝发布，而不是退化为盲目大小信任。
不要将 benchmark 的任务目录直接作为长期模型库：多个 Workflow 可能使用不同的文件子集。本项目仍统一发布到 `/data/hf/models--<repo>/blobs` 和 `snapshots`，相同摘要文件只保存一份。
只有权重先成功提交后，才清理该次 benchmark 任务目录；即使公共 blob 已存在，也不会留下同一权重的第二份下载临时文件。清理失败不会影响已发布的模型。

HF 任务目录按清单确定；外部文件使用稳定的独立暂存目录。旧版暂存目录不会被自动导入或删除。
外部 URL 也只写暂存，支持可选 `size` 和 `sha256` 配置；未提供 sha256 时会警告，
其内容正确性只能依赖传输和大小检查，不能证明与上游原文件一致。
外部 HTTP 文件在服务端支持强 ETag 和 Range 时可断点续传。显式放入 `models_ext` 的 HF resolve URL 保留原兼容下载和自定义文件名；需要多 Worker 调度的 HF 权重应声明在 `models`。

所有下载成功且已提交后，单个合并容器才发布模型。合并以同卷重命名发布文件，
顺序为：提交模型数据 → 原子写入并提交成功版本记录 → 清理暂存并提交。
提交失败时文件可能已经移至目标位置；重新运行会检查并复用已发布的文件。
清理失败不破坏已发布的模型数据。
Volume 有后台提交，因此这不是跨文件事务；失败可能留下已发布的可复用 blob。
大小相同的既有缓存损坏不会在普通命中检查中发现，这是避免每次扫描大权重的取舍。

当前默认生产 Volume 为 `model-store`，精确挂载 `/comfyui` 子树。仅在试点或明确迁移时，给下载入口和
`comfyui.py` **同时**设置 `MODEL_VOLUME_NAME`，才能挂载同一个自定义 V2 Volume。
切换 Volume 不会自动迁移旧文件；未校验模型完整前不要在新卷上部署正式 GPU 服务。

历史共享 Volume 试点（非当前默认配置）：当时使用 `modal-model-store-v2`，与
`modal-vllm-sglang/shared/config/storage.py` 中的默认模型卷名一致。
在 ComfyUI 下载入口设置 `MODEL_VOLUME_NAME=modal-model-store-v2`，
就可以把已经验证的 HF 模型发布到该共享卷；另一仓库的
`scripts/attach_shared_model.py` 可只读引用其中的原生 `blobs/snapshots`，
不需要再次下载或复制权重。当前已经使用 Tiny-GPT2 在此卷完成真实 CPU 验证。
该段仅保留历史试点记录；当前生产配置见下方 Modal Volume V2 sub_path。

## V2 共享模型小规模试点

本项目保留了 `testing/pilot_shared_tiny_gpt2.models.json`（两个普通文件和一个小权重），
不把它注册成可启动的正式 ComfyUI Workflow。在本仓库根目录使用独立 V2 Volume：

```powershell
$env:WORKFLOW = "pilot-shared-tiny-gpt2"
$env:MODEL_CONFIG_PATH = "testing/pilot_shared_tiny_gpt2.models.json"
$env:MODEL_VOLUME_NAME = "modal-models-pilot-v2-20261122"
uv run modal run download-models.py
```

`MODEL_CONFIG_PATH` 只覆盖本地下载入口读取的配置文件，不影响正式 Workflow。
先前实测 `sshleifer/tiny-gpt2` 使用两个 CPU Worker 下载成功，重跑直接 `CACHE READY`；
增加一个文件后仅补下载该文件，成功清理临时任务目录。另一仓库的只读消费测试
见 `../modal-vllm-sglang/docs/shared-model-pilot.md`。试点会产生少量 Modal CPU 和存储费用。

本地故障测试：

```powershell
uv run python -m unittest discover -s testing -p test_model_cache.py -v
```

测试不访问云端、不下载权重；尚未实测云端强制终止、Volume 故障或完整大模型下载。


## Modal Volume V2 sub_path

生产模型 Volume 为 `model-store`。ComfyUI GPU 及自有 CPU 容器将卷内
`/comfyui` 通过 `with_mount_options(sub_path="/comfyui")` 挂载在 `/data`，
HF 缓存位于 `/data/hf`。ComfyUI 的标准 models 目录由软链接指向该缓存，
不复制权重。

使用官方 PyPI 发布的 `modal-benchmark>=1.5.2,<2`，下载 Coordinator、Writer
统一调用 `with_mount_options(sub_path="/comfyui")`，容器挂载点同为 `/data`；
下载暂存目录直接使用 `/data/hf/.benchmark-downloads/`，不再做路径替换。
该 Volume 的原始 SDK 回读由上层库自行补齐 `/comfyui` 前缀。
输出依旧保留独立的 `/outputs` Volume 与 R2 预览。

## HF 精确版本与大小凭证

成功发布时除 .workflow-revisions 外，同时提交 .workflow-hf-sizes/<workflow>.json，记录固定 revision、HF 元数据大小及摘要。quick_check 检查实际文件大小，GPU 链接时也核对版本与大小。旧缓存首次 ensure 补充凭证，正确大小的已缓存文件不需要重新下载。该快速检查不等于全文件二次哈希，仍保留原有 Xet 传输及发布凭证。

直接部署 ComfyUI 只启动一次 CPU 预检（`--ensure`）。权重与凭证已命中时只读一次 Volume；若需修复，发布后再独立 reload 校验，仍有缺失则停止部署。`--check-only` 只检查、不下载。此优化减少部署准备，不改变 GPU 启动时的权重核对、预热或生成速度。


### 实测：部署前缓存热命中开销（2026-12-24）

PC2，Modal SDK 1.7.1；真实 Modal CPU CLI/RPC。当前账号无 ComfyUI 权重缓存，因此使用独立 Volume V2 中 3,800 字节的合成文件（不是模型），固定两版下载器源码：原版 `c10e25e`，新版 `ddb12c4`。先做一次不计入结果的热身/构建，再按 ABBA 顺序执行，全部热命中。

| 组 | --ensure 秒 | --check-only 秒 | 合计秒 |
|---|---:|---:|---:|
| A1 原版 | 15.078 | 18.610 | 33.688 |
| B1 新版 | 11.172 | — | 11.172 |
| B2 新版 | 13.765 | — | 13.765 |
| A2 原版 | 9.407 | 14.250 | 23.657 |

中位数 28.6725 → 12.4685 秒，下降 56.5%。每版仅两组，测量包含 CLI、CPU 启动、RPC、Volume 校验与 App 退出，不是完整生产部署或 GPU 推理速度，不能外推到所有环境。缺失 fixture 的 `--check-only` 实测 14.421 秒、退出码 3，无下载；`--ensure` 修复后复核/失败阻断在离线回归中验证，未实际下载和修复云端模型。

本轮共 8 个临时 CPU App；全部确认 stopped，各自及账号容器列表均为空。独立 fixture 读回 SHA-256 一致，确认仅有预期文件后删除 Volume，再次列表确认不存在。未修改公共 model-store、未部署生产、未分配 GPU。原始 CLI 日志、逐 App 状态、时间记录和 closeout 保留在 PC2 独立实验目录。
