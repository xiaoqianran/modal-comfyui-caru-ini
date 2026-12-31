# 场景网格简化与碰撞候选
从已验收的 fVDB direct A PLY 出发，不重新推理 WorldMirror，不改原始视觉网格，也不重跑未验收的 3DGS 透明度路线。

## 最小架构
- 原始高细节的带顶点颜色 PLY 永远作为参考。
- CuMesh 原生 GPU 近似 QEM 折叠边，分别从原件生成 visual-lod.ply (150万面目标，保留源网格颜色近似重采样) 与 collision-candidate.ply (20万面目标，无材质)。两路独立，未叠加误差，没有填洞、凸包或重建未知空间。并行折叠不是精确面数约束，记录实际数值。
- 源网格、两种候选各自检查有限坐标和有效面索引、边界/非流形/退化三角面/连通分量；双向面积加权50,000点到三角面 BVH 距离及两体素内覆盖率。两张网格边缘的误差是**相对原网格**，不是相对真实世界。
- 单进程、先合成 fixture 暖机验证，再上传源网格到 GPU，一张卡处理两个分辨率。记录 CPU 读取、H2D、QEM、BVH、质量核查、D2H、写出；显存分开记录 Torch allocator 和定时 nvidia-smi 采样（非精确峰值）。
- 原版采用已知验证过的 CuMesh Linux wheel SHA 0c02bce80aae8681abaa5d50ab3816c7bf226a7c93db1626353967eefc3a9d02 与 PyTorch2.10.0+cu130，独立预编译 CPU image；不因 fVDB0.7 wheel 依赖 torch2.14.1 强行混合 ABI。[CuMesh upstream](https://github.com/JeffreyXiang/CuMesh/tree/12289e1062f0603f2f0d0771b02e1395d247f26f) 提供近似 QEM，边界顶点优先但不是碰撞正确性的证明；社区打包的 wheel 由旧 TRELLIS.2 验收与 SHA 确认，不能称官方 wheel 或宣称与 main 源码字节对应。
- 不使用全场景独立凸包（会封住门洞和走廊）或强行闭合开放表面。粗尺度 fVDB 重新提面也是合理候选，将来可直接从深度减少三角面生成量，需单独的 fVDB ABI 与误差/未知空间门禁；本轮不追加未经授权的 GPU。

## 运行
1. `modal run -m fvdb_mesh.decimate_modal --mode preflight`：CPU 验证依赖，支持既有镜像层增量重用。
2. `modal run -m fvdb_mesh.decimate_modal --mode stage --source <已校验direct.ply>`：仅将固定实测 Building PLY 添加到独立 V2，拒绝替换输入或 SHA 不同。
3. 单次已获批准后运行 `modal run -m fvdb_mesh.decimate_modal --mode compare --output <新目录>`：US RTX PRO 6000，至多一个容器，540s上限，不重试。下载全部产物并校验 SHA，停止服务后删除仅任务专属 Volume。
4. 质检用米制合成 fixture 包含地面、薄墙、0.9m开门和0.5m封堵门。近似 capsule 路径检查不能代替物理引擎 sweep；必须在真实 physics backend 中另做校验。
5. 真实 Building 的 WM2 世界轴、地面和米制尺度未标定。使用 PLY 保存原世界坐标；只把合成验证输出标为标准 GLB。AgentScape 原生 `loadGeneratedWorld({mesh, visual, collision, navigation, coordinateSystem, metersPerUnit})` 已支持独立碰撞代理，但不能将未知尺度默认设为1，也不能根据该模型自动断言 Y-up/Z-up。标定后才允许真实场景 capsule sweep、边界、地面坡度/台阶、门洞与导航测试，必要时另建受控碰撞层。Rapier 静态三角网格可以接入，Jolt 需要自己的支持路径。
## 2026-12-31 Building 真机验收结果
实际单卡 RTX PRO 6000 Blackwell SM120，合成暖机后，两个候选均从同一 15,448,325 面、335,897,650 字节原件独立生成；原件 SHA 再次核对未变。

| 项目 | 原件 | Visual LOD | Collision candidate |
| --- | ---: | ---: | ---: |
| 三角面 | 15,448,325 | 1,393,328 | 176,424 |
| 顶点 | 8,441,820 | 837,958 | 139,165 |
| 文件字节 | 335,897,650 | 31,520,895 | 3,963,713 |
| QEM（含初始化与清理，秒） | — | 1.28014 | 2.029074 |
| 源→候选 P95（相对单位） | — | 0.0027681 | 0.0641126 |
| 候选→源 P95（相对单位） | — | 0.0006533 | 0.0065328 |
| 2体素源样本覆盖 | — | 95.736% | 64.268% |
| 退化/极小面（双面积≤1e-12源单位²） | 1,164,877 | 59,497 | 22,383 |
| 非流形边（超过两个面共享） | 0 | 24,735 | 11,448 |
| 开放边界 | 1,400,825 | 550,552 | 190,580 |

**结论：** visual LOD 可用于候选预览，面数压缩90.98%，但细节覆盖不是百分之百；collision candidate 虽压缩98.86%，严重失面，**拒绝作为真实碰撞体**。原件的大量极小面、开放边界和碎片也揭示上一步仅做近似重建而非稳定物理几何。验收后为候选显式加入拒绝门禁；即使相对几何门槛通过，也不会直接标为 production_collision_ready。

合成米制场景从21,504面压缩到500面，含首次GPU初始化的QEM为0.598秒。0.9m门采样路径可通过、实墙与0.5m窄门阻拦正确，地板采样最大误差3.20mm；这是合成几何证明，不能替真实Building做导航证明。

整轮 worker 29.45秒，主要成本并非QEM，而是原始网格拓扑核查10.009秒、建立BVH 8.202秒；两次候选D2H与编码写出合计约0.168秒。源读取0.335秒、H2D 0.028秒。单卡nvidia-smi时间采样峰5370MiB（28次，非绝对峰值），Torch 两路 QEM peak allocated 0.566GiB（不代表C++原生设备分配）。

实际产物三个文件全部按报告SHA256验证，专属测试应用缩容至0，临时Volume已删除。实测 receipt 保存在本地，不提交源模型/输入/生成资产。未追加GPU。
### AgentScape Rapier 独立实测
用实际 AgentScape 仓库现有 GLB loader、trimesh collider 和 RapierPhysicsSystem，读取上述 500 面、262 顶点米制测试 GLB。真实胶囊行走检查：0.9m门从 z=-1.5 移动到 0.70447，通过；实墙停在 -0.40010；0.5m窄门从 0.75 停在 1.21715，低于按半径0.32m及门洞角点算出的接触阈值。三次地板落稳约 y=0.02m。复现：

`node tests/verify-fvdb-rapier-fixture.mjs <AgentScape项目目录> <fixture.glb>`

独立验证脚本不改 AgentScape 项目，不表示 Building 已通过真实物理测试。