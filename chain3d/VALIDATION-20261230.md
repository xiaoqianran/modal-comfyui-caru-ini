# 2026-12-30 历史同一集市链路真机回执与 2027-01-01 迁移边界

原始独立工作树基线：0ea51cc98c2a75fcaae3b90f5d943beecee42524，
提交时间 2026-12-30 09:15:53 UTC+8；17 个 chain3d 源/测试 Git blob
与 PC2 原主工作区未追踪文件逐一匹配。本次基于远端 d10922d 恢复，
不改动原工作区。历史运行日志未记录本地脚本 SHA，所以不声称归档
源码与实际执行字节级一致，但归档与仍保留的原工作流一致，且流程、
版本、参数、产物与回执对应。迁移版新增本地 runtime source SHA 门禁。

历史记录 outputs/chain3d-v3-warm/，报告原有 GLB SHA 与本地重新计算一致：
- 输入原图：077daa7abf63b9fff1255e814d86893cb93b2e94430eed825c905a5269813648，1254×1254。
- report.json SHA256 10a47f69fd96f0356abee605bc1d8d5c2fb4b14a02d32ff58ed6a8970ddb5f74
- runtime.log SHA256 22f52fac545a04f0fc3570f3b0c55f6a4eddaa34a61b4b0dbc3afb0d213996b7
- shape.json SHA256 98f8163c45de43d49c29affe2bbd74f96239423e385fd9bad1f82f279074298b
- result.glb 162,552,116 B，SHA256 744b4326587a5165f66bb34be4e492acaf9353252895d67c743cc45e062e569c
- result.png SHA256 4827691310e402abc01859b77d0650b2291742e66eacb83089af272ff1aff0ea

同容器两请求记录：

| 阶段 | 第一次 | 第二次 |
|---|---:|---:|
| VecShape 节点 | 75.58s | 21.07s |
| VecShape 原生推理 | 36.21s | 20.56s |
| Direct3D 节点 | 59.52s | 57.15s |
| SUPRA-Tex 节点 | 42.02s | 38.78s |
| ComfyUI Prompt executed | 181.50s | 117.01s |
| graph 下载查询/collect | 182.40s | 117.37s |

此计时仅指图执行和相应查询，不含外部 App 启动、独立 CPU 预检、Volume
提交/读回、下载和计费结算。未另取硬件性能/计费记录。历史路径配置
单张 RTX PRO6000，VecShape worker 强制 SM120，首次恢复原 Triton cache 1306
文件。两次 shape worker PID39，sequence0→1，第二次 0 秒加载，405 次
范围内缓存命中、1 次 miss。Direct 和 SUPRA 第二次 loads={}，
sparse calls=0。不是同图缓存跳过推理。

使用 seed42、VecShape 4096 latents/50步/CFG5/512 grid，
Direct3D-V3 1.1 checkpoint 的 BF16 两级 512+1024 细化（不宣称 1536），
SUPRA 25步和双4096 PBR，Sprint3D UV。原生代码版本：
WanGP 2f8de1aa48df28b53c6e7b0a775895307c83e584，
VecShape d92b1cb522ff1b5979ffd671cdbc343807f21bc4，
Sprint3D 9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7，
ComfyUI 908b255d84823bcd8449ce149bdd1ef3706a6490。
拟合缓存 fingerprint af299eb85979bb8dcbdc5c9e31319b62114b0783ce5e42edb25fc1b79fa54958。

三角面 3,358,260 → 4,000,000 → 3,999,998，
输出 2,583,364 顶点、双4096贴图，UV 0.00025117–0.99958587，
0 重叠纹素、51 flipped UV faces、0 边界边、2,002 非流形边。
不是完美拓扑、物理材质真值或游戏可交互验收。不同输入/其他模型之间
不能据此宣称画质优劣。

本次迁移只做 PC2 本地 CPU 确认：
- 归档源完整恢复；本地 native/ 源兼容层与实际源文件 SHA 守卫。
- offline dry-plan 输出唯一共享 Volume V2 namespace、55 files/80.270 GB，
  GPU 未创建，实际 Modal SDK 1.7.1 懒构建 App（app_id None），两函数仅注册。
- 使用本地 1024² RGBA 机器人样本进行 dry-plan，输入 SHA 1e284ff... 与历史记录一致。
- 原 9 项与新增 7 项本地 workflow/缓存/来源/CLI 回归均通过（共16）。
- 没有把历史热时延宣称为迁移版复测。新 source-bound Triton cache 无法直接
  复用旧版编译 zip，首次可能重新 JIT；未做 GPU 测量。
