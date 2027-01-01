# B200+ MiniMax H3 INT8 ConvRot / Pika H3 Flex

独立套件 `010-minimax-h3-b200plus-suite`，与 `010-minimax-h3-bf16-b200plus-suite` 分开部署，不修改原 BF16 工作流。

- GPU 默认 `RTX-PRO-6000`（工作流目录名保留 b200plus 以兼容既有引用），单 GPU 容器、单 ComfyUI 进程；`highvram=true`。
- 基础视频 DiT：`minimax_h3_fl2va_int8_convrot.safetensors` 与 `minimax_h3_ref2va_int8_convrot.safetensors`（INT8 ConvRot）。
- 视频 VAE：`minimax_h3_video_vae_int8_convrot.safetensors`；音频 VAE：FP32。
- Qwen3VL 文本编码器：NVFP4 AWQ。**Pika H3 Flex LoRA 仍为 BF16**，并非 INT8；使用官方对应的 FL2VA、Ref2VA 适配器。
- 三套 UI 工作流：T2V、FL2VA、Ref2VA；三者使用 INT8 基础权重。
## 地域及存储约束

这套目录保留历史工作流，不再把旧的亚太宽区域 + 共享 Volume 命令作为默认部署建议。[MiniMax H3 许可](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) 对模型及输出的使用、存放与展示有地域约束；Modal 的 [默认持久存储](https://modal.com/docs/guide/data-residency) 位于美国，宽泛的 `ap` 也可能涵盖韩国。必须先确认所需使用权限、实际计算地点和输出目的地。独立许可覆盖之外，不要运行旧共享 Volume 部署。参考 [受限区域的 H3 + WorldMirror 实验](../custom-h3-orbit-worldmirror/SOURCE.md)，这不是原 Pika H3 套件的同功能、已生产验收替代。

三个 UI 工作流位于 `001-minimax-h3-fl2va-int8/` 与 `002-minimax-h3-ref2va-int8/` 下。

**限制**：权重文件和工作流的静态引用已核对，但未经实际 GPU 推理验证；Pika BF16 LoRA 在 INT8 ConvRot 底座上的效果、显存占用和生成质量需要实测，不保证与 BF16 套件完全相同。