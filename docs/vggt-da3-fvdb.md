# VGGT 与 DA3：同一组图的独立重建对照

它们是与 WorldMirror/Delta3R 并列的重建后端，不是串联滤镜。每种模型只看相同、按序的 PNG，独立估计相机与深度，不共享估计、不喂轨迹先验。本路线不训练 3DGS，不经过 COLMAP；fVDB 直接将多视角彩色深度融合并提取带顶点色的三角网格。GLB 能旋转查看，不等于已验证可导航、可碰撞、绝对尺寸准确或未见面已重建。

| 固定权重 | 字节（单个 safetensors） | 使用边界 |
|---|---:|---|
| [VGGT-1B](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9) | 5,026,367,224 | 原始非商用权重；[商用版](https://huggingface.co/facebook/VGGT-1B-Commercial) 是另一个 gated 仓库，不能互换授权 |
| [DA3-GIANT-1.1](https://huggingface.co/depth-anything/DA3-GIANT-1.1/tree/72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19) | 5,422,814,644 | CC BY-NC 4.0；本验收不调用 Gaussian head |
| [DA3-BASE](https://huggingface.co/depth-anything/DA3-BASE/tree/f4a6c9b3c95e41c82048423d3493a81ec3fa810e) | 541,518,028 | Apache-2.0；可另选的多视图深度/位姿模型，没有原生 3DGS 头，不会自动替换 Giant |

本次仅私有、非商业研究，未授权公开上传权重、素材或结果。地理位置不是商用许可。用户如改为商用，须另行核对整个工作流，不能仅换一个标识。官方 [VGGT 代码及权重区别](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce) / [DA3 各档能力与许可](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4)。

## 数据约定

- 使用 [VGGT 官方反投影](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/utils/geometry.py) 与 [DA3 作者的导出实现](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src/depth_anything_3/utils/export/glb.py)：输出是相机 Z 深度，两者 w2c 都只取逆一次，写 OpenCV c2w；保持模型内参、深度、处理后 RGB 在同一像素网格。不将欧氏射线距离当 Z，不将相对尺度宣传成米制。
- 排除非正/非有限深度、非有限置信度、模型明确标注的天空。可选的数值置信阈值不是模型间通用概率。缺置信度、无有效视图、非刚性姿态或错位数组直接拒绝。
- 沿用 [WM3/Delta3R](wm3-delta-fvdb.md) 的 16 张 512×512 解析房间 PNG。VGGT 的官方 crop 对方图为整幅 518²，DA3 显式选择 518² 整图 resize。深度在原生 518² 网格融合。质量比较只对这张无 crop 的方图取最近像素中心映回 512²，按首帧校正整体尺度，记录其余 15 帧误差；不是未见视角，也不是网络预测的公制精度。真实宽图须保留模型自己的内参和图，不能套这个真值映射。
- 保留每张输入文件 SHA、每种模型 load/predict/fuse/总秒数、GPU/峰值、点面数和 GLB SHA，并重新读回 GLB 验证实际三角面。

## 执行边界

```shell
# 仅 CPU：私有 Volume V2 验证 config、固定位数的权重、上游 SHA-256
modal run -m fvdb_mesh.native_stage
# 仅 CPU：固定自建 CUDA 13.0 / SM120 torch、torchvision、fVDB wheel，导入作者源码
modal run -m fvdb_mesh.native_probe --mode imports
# 仅在获批后：1 个 RTX PRO 6000 单卡容器，串行逐个模型、不同子进程释放显存
modal run -m fvdb_mesh.native_probe --mode accept
```

不部署公网端点，不常开卡，无自动付费重试。Volume 中每轮单独的 results/<run-id>/{vggt,da3-giant}/mesh.glb 是三角面网格；mesh.ply 是原始彩色网格，scene.npz 可追溯预测。权重和产物不入 Git。CPU 单测不代表真实模型跑通；以包含两份 report.json 和相同输入 SHA 的运行回执为准。

如已有 H3 视频，从中提取同一组帧放在一个目录（不重复生成视频）。在已准备好的独立单卡环境，`python -m fvdb_mesh.native_baselines vggt <已校验的VGGT目录> <PNG目录> <新输出目录>`，对另一模型改为 `da3-giant`；没有真值时不传 `--truth`。

## 2026-12-31 已核实的验收状态

- PC2：6 项 NumPy 合约测试通过；关心的是相机取逆、真实像素栅格、天空/置信掩码和坏输入拒绝，不代表网络推理成功。
- 私有工作区 CPU：两份固定权重逐字节 SHA-256 对照通过，合计 10,449,181,868 B；容器已退出。两份文件只在私有 V2 缓存，不随源码发布。
- 云端 CPU：两套作者 API、CUDA 13.0 的 torch 2.14.1 / torchvision 0.29.1、fVDB 和 SM120 构建能力均通过导入。官方 DA3 会提示没有可选 gsplat；走多视图预测深度直融 fVDB 不调用该渲染器。此项是导入验收，不是 GPU/模型质量证明。

## 单卡真机验收：已完成

同一张 RTX PRO 6000 Blackwell Server Edition，一次 GPU 调用、先 VGGT 后 DA3；两者逐张输入文件 SHA-256 相同。16 张 512² 合成房间图，经两种作者 API 处理成 518²。torch 2.14.1+cu130 使用作者原生模型实现，不使用 vLLM/SGLang，也不调用 GS 渲染。原始模型不需要外部预测位姿。

| 指标 | VGGT-1B | DA3-GIANT-1.1 |
|---|---:|---:|
| 加载（秒） | 11.641 | 12.288 |
| 模型推理与结果转换（秒） | 19.463 | 17.849 |
| fVDB 融合和 PLY 写出（秒） | 1.670 | 1.235 |
| 含适配、校验、导出 GLB 并重新读取在内的总计（秒） | 36.802 | 35.026 |
| 预测峰值 allocated（GiB） | 8.316 | 10.770 |
| 彩色网格顶点 | 1,115,340 | 848,731 |
| 网格三角面 | 1,799,172 | 1,594,807 |
| 首帧尺度校准后其余 15 帧绝对相对深度误差中位数 | 1.830% | 0.198% |
| 参与真值比较的有效像素占比 | 83.594% | 83.594% |

DA3 的原生 forward 17.635 秒。两份 GLB 均在 GPU 验收进程内重新读取，三角面数与原始 PLY 一致。GLB SHA-256：VGGT 356f73a69089b3baeb2f964086fb75e272181dc006245072362da30a776edd3a；DA3 98bcf1a15d7caf57f0f292b5f85c1ce396c40d673f2f76afeda475c0fab87548。

这次解析房间是既有 WM3/Delta3R 测试的相同生成函数、相同 16×512² 参数，而非真实世界大规模评测；旧两模型原生 512²，新的两模型 518² 整图缩放并采样回 512² 真值，不能把微小排名差距当成严格完全同分辨率或通用的优势。此前 WM3/depth error 0.236%，Delta3R 0.422%；DA3 相比 VGGT 在此场景有更明显的深度估计优势。所有误差均在输入视角按未知尺度校准后计算，不能证明未见区域、碰撞可靠性或真实米制尺寸。作者原版权重均仍限制在非商用研究口径。
