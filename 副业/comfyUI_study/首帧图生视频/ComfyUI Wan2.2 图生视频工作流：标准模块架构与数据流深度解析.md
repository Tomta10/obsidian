
## —— 基于 Wan2.2 官方 I2V（Image-to-Video）工作流的系统级学习总结

这份总结不再按“节点百科”方式展开。

而是从：

## AI 视频扩散系统架构

的角度重新分析整个工作流。

因此文档重点会放在：

- 数据流如何在工作流中传播
    
- 各模块如何协同
    
- 模型之间为什么必须严格对应
    
- 为什么 high_noise / low_noise 要拆分
    
- 为什么 fp16 与 fp8 要分阶段使用
    
- 为什么 4step LoRA 必须匹配少步采样
    
- latent / text / image / model 四种流如何共同完成视频生成
    
- 参数组如何共同构成稳定的视频扩散系统
    

整个工作流真正重要的并不是：

```text
节点名称
```

而是：

```text
数据如何在节点之间传播
模型如何共同作用
```

因此，你现在应该逐渐把 ComfyUI 理解为：

**AI 视频扩散系统的可视化编排器**

---

# 一、工作流总体架构

这个 Wan2.2 工作流本质上是：

## 双阶段视频扩散系统

其核心结构：

```text
┌────────────────────────────┐
│        TEXT FLOW           │
│ Prompt → Text Encoder      │
└─────────────┬──────────────┘
              │ CONDITIONING
              ▼

┌────────────────────────────┐
│        IMAGE FLOW          │
│ Image → Resize             │
└─────────────┬──────────────┘
              │ IMAGE
              ▼

┌────────────────────────────┐
│      LATENT INIT FLOW      │
│ WanImageToVideo            │
│ IMAGE + TEXT → VIDEO LATENT│
└─────────────┬──────────────┘
              │ LATENT
              ▼

┌────────────────────────────┐
│   HIGH NOISE DIFFUSION     │
│ UNET(fp16) + HighNoise     │
└─────────────┬──────────────┘
              │ LATENT
              ▼

┌────────────────────────────┐
│    LOW NOISE DIFFUSION     │
│ UNET(fp8) + Detail Recover │
└─────────────┬──────────────┘
              │ LATENT
              ▼

┌────────────────────────────┐
│        DECODE FLOW         │
│ VAE Decode                 │
└─────────────┬──────────────┘
              │ IMAGE SEQUENCE
              ▼

┌────────────────────────────┐
│       VIDEO OUTPUT         │
│ VHS Video Combine          │
└────────────────────────────┘
```

整个系统真正的核心是：

**TEXT / IMAGE / LATENT / MODEL 四种数据流的协同传播**。

---

# 二、TEXT FLOW：文本条件模块

## 组成

```text
CLIPLoader
↓
CLIPTextEncode (positive)
CLIPTextEncode (negative)
```

![[Pasted image 20260510163632.png]]

这个模块负责：

```text
自然语言
↓
Embedding
↓
Conditioning
```

其输出不是图像。

而是：

**语义控制信号**。

在 Wan2.2 中，文本编码器实际上已经从传统 CLIP 转向：

```text
umt5_xxl
```

即大型 T5 Transformer 文本编码器。

它相比传统 CLIP：

- 更擅长动作语义
    
- 更擅长长文本理解
    
- 更适合时序描述
    
- 更适合视频 Prompt
    

例如：

```text
角色转头后微笑看向镜头
```

传统 CLIP 很难稳定表达时序动作。

而 T5 更适合：

**动作语义与时间逻辑**。

## TEXT FLOW 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|clip_name|umt5_xxl_fp8_e4m3fn_scaled|大型 T5 文本编码器|更适合视频时序语义|
|type|wan|使用 Wan 视频模型对应编码器|embedding 维度严格对应|
|device|default|自动设备调度|避免显存冲突|
|positive prompt|动作描述文本|强化生成方向|控制角色动作与镜头行为|
|negative prompt|畸形/错误词|抑制错误概率方向|稳定 temporal consistency|

---

# 三、IMAGE FLOW：输入图像模块

## 组成

```text
LoadImage
↓
ImageScaleByAspectRatio V2
```

![[Pasted image 20260510163706.png]]

这个模块负责：

```text
输入静态图像
↓
尺寸规范化
↓
提供视频起始帧
```

WanImageToVideo 会进一步将其扩展成：

**时序 latent 视频**。
![[Pasted image 20260510163804.png]]

其中：

```text
832 × 480
```

并不是随便选的。

而是：

**Wan2.2 视频模型训练分辨率的一部分**。

视频模型相比图片模型：

对分辨率更敏感。

因为视频 attention 学习的是：

```text
时间 × 空间
```

联合结构。

因此如果分辨率偏离太大：

会导致：

- motion 崩坏
    
- temporal attention 不稳定
    
- attention 显存爆炸
    

## IMAGE FLOW 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|width|832|视频训练分辨率|保持时序 attention 稳定|
|height|480|视频训练分辨率|降低显存压力|
|fit|letterbox|保持原图比例|避免人体与 motion 变形|
|method|lanczos|高质量缩放|减少 resize artifact|
|scale_to_length|832|长边统一缩放|保持 latent 尺寸规范|
|round_to_multiple|16|latent 对齐|对应 VAE 下采样倍数|

---

# 四、MODEL FLOW：模型系统模块

## 组成

```text
UNETLoader (high_noise)
↓
LoRA
↓
ModelSamplingSD3

UNETLoader (low_noise)
↓
LoRA
↓
ModelSamplingSD3
```

这里实际上存在：

**两套不同职责的扩散模型**。

high_noise 模型负责：

- 视频大结构
    
- motion direction
    
- temporal structure
    
- 镜头运动
    

low_noise 模型负责：

- 面部
    
- 手部
    
- 光照
    
- 纹理
    
- temporal smoothness
    

这是现代视频扩散系统中的：

**双阶段去噪结构**。

## MODEL FLOW 参数说明（High Noise）

| 参数             | 当前值                             | 原理         | 为什么这样设置                 |
| -------------- | ------------------------------- | ---------- | ----------------------- |
| unet_name      | wan2.2_i2v_high_noise_14B_fp16  | 高噪结构模型     | 负责运动与全局结构               |
| weight_dtype   | fp16                            | 高精度推理      | 避免高噪 latent 发散          |
| lora_name      | wan2.2_i2v_lightx2v_4steps_lora | 少步 LoRA    | 适配 4~8 steps 采样         |
| strength_model | 1                               | 完整 LoRA 强度 | 强化少步 motion consistency |
| shift          | 5                               | sigma 分布调节 | 提升动态感                   |
|                |                                 |            |                         |
|                |                                 |            |                         |
![[Pasted image 20260510163833.png]]
## MODEL FLOW 参数说明（Low Noise）

| 参数             | 当前值                                 | 原理         | 为什么这样设置                    |
| -------------- | ----------------------------------- | ---------- | -------------------------- |
| unet_name      | wan2.2_i2v_low_noise_14B_fp8_scaled | 低噪细节模型     | 负责细节恢复                     |
| weight_dtype   | fp8                                 | 低精度加速      | 降低显存与推理压力                  |
| lora_name      | wan2.2_i2v_lightx2v_4steps_lora     | 少步 LoRA    | 保持 diffusion trajectory 连续 |
| strength_model | 1                                   | 完整 LoRA 强度 | 保证少步细节稳定                   |
| shift          | 5                                   | sigma 分布调节 | 与高噪阶段保持一致                  |
|                |                                     |            |                            |

![[Pasted image 20260510163845.png]]

---

# 五、LoRA 模块：为什么 4step LoRA 极其关键

工作流中的：

```text
steps = 6
```

属于：

**极少步视频采样**。

正常扩散模型：

```text
20~50 steps
```

而少步数意味着：

```text
去噪不足
```

因此：

4step LoRA 的真正作用是：

**重新适配少步扩散分布**。

让模型在：

```text
4~8 steps
```

内仍然保持：

- temporal consistency
    
- motion stability
    
- latent continuity
    

## LoRA 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|4steps|enabled|少步扩散优化|适配 6 steps workflow|
|strength_model|1|LoRA 完整注入|保证 motion consistency|
|model compatibility|Wan2.2|对应 attention 结构|避免权重失配|
|temporal adaptation|enabled|时序适配|降低 flickering|

---

# 六、LATENT FLOW：视频潜空间模块

## 核心节点

```text
WanImageToVideo
```

![[Pasted image 20260510163804.png]]
这是整个工作流真正的核心。

它负责：

```text
IMAGE
+ TEXT CONDITIONING
↓
Video Latent Initialization
↓
时序 latent
```

即：

它不是：

```text
生成视频
```

而是：

**初始化视频 latent**。

整个扩散过程：

实际上都发生在：

```text
latent space
```

而不是像素空间。

因此：

VAE / UNET / latent：

必须严格对应。

## LATENT FLOW 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|width|832|latent 尺寸控制|保持 video latent 稳定|
|height|480|latent 尺寸控制|降低 temporal attention 压力|
|length|81|视频帧数|对应约 5 秒视频|
|batch_size|1|单视频生成|降低显存占用|
|start_image|enabled|图像条件输入|提供视频起始结构|
|positive conditioning|enabled|文本语义控制|控制 motion 与内容|
|negative conditioning|enabled|抑制错误方向|提高视频稳定性|

---

# 七、SAMPLING FLOW：双阶段扩散模块

## 第一阶段 KSampler
![[Pasted image 20260510164541.png]]

参数：

```text
steps = 6
start_at_step = 0
end_at_step = 3
add_noise = enable
```

作用：

```text
随机 latent
↓
生成视频大结构
```

即：

**高噪阶段扩散**。

## 第二阶段 KSampler
![[Pasted image 20260510164555.png]]

参数：

```text
start_at_step = 3
end_at_step = 10000
add_noise = disable
```

作用：

```text
接力第一阶段 latent
↓
恢复视频细节
```

即：

**低噪阶段扩散**。

两个 sampler 实际上属于：

**同一次 diffusion trajectory**。

因此：

采样器参数必须高度一致。

## KSampler 参数说明（第一阶段）

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|steps|6|少步扩散|提高视频生成速度|
|cfg|1|弱 Prompt 约束|提高 temporal consistency|
|sampler|euler|motion 更强|提升动态感|
|scheduler|simple|少步调度优化|更适合 4~8 steps|
|start_at_step|0|从初始噪声开始|建立 diffusion trajectory|
|end_at_step|3|高噪阶段结束|交给 low_noise 模型|
|add_noise|enable|注入随机噪声|启动扩散过程|
|return_with_leftover_noise|enable|保留残余 sigma noise|供第二阶段继续扩散|

## KSampler 参数说明（第二阶段）

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|steps|6|保持 trajectory 一致|避免时序断裂|
|cfg|1|保持弱约束|避免 frame instability|
|sampler|euler|与第一阶段一致|保持 latent continuity|
|scheduler|simple|与第一阶段一致|保持 sigma trajectory|
|start_at_step|3|接力高噪 latent|进入细节恢复阶段|
|end_at_step|10000|扩散到结束|输出最终 latent|
|add_noise|disable|不重新加噪|保持 latent trajectory 连续|
|return_with_leftover_noise|disable|不返回残余噪声|第二阶段直接输出最终 latent|

---

# 八、DECODE FLOW：VAE 解码模块

## 使用 VAE

```text
wan_2.1_vae
```

![[Pasted image 20260510164655.png]]

作用：

```text
latent
↓
RGB image sequence
```

即：

**视频 latent → 视频帧**。

Wan2.2 使用 Wan2.1 VAE 的核心原因是：

```text
Wan2.1 latent format
≈ Wan2.2 latent format
```

即：

它们属于同一 latent 生态。

## VAE 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|vae_name|wan_2.1_vae|对应 Wan latent 空间|保持 latent decode 正确|
|latent compatibility|enabled|latent 对齐|避免 decode artifact|
|temporal latent support|enabled|视频 latent 解码|保持 frame consistency|

---

# 九、OUTPUT FLOW：视频输出模块

## 节点

```text
VHS_VideoCombine
```

![[Pasted image 20260510164830.png]]

作用：

```text
IMAGE SEQUENCE
↓
VIDEO FILE
```

即：

**图像序列 → MP4 视频**。

其中：

```text
frame_rate = 16
```

是视频扩散中的经典平衡点。

因为高 FPS 会导致：

- temporal attention 压力暴增
    
- flickering 增加
    
- motion artifact 增加
    

因此：

16fps 更适合 diffusion video generation。

## OUTPUT FLOW 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|frame_rate|16|视频输出帧率|平衡 motion 与稳定性|
|format|h264-mp4|H264 编码|通用性最好|
|pix_fmt|yuv420p|视频色彩格式|保持播放器兼容|
|crf|4 / 19|视频压缩质量|平衡画质与体积|
|save_output|true|保存输出文件|保留最终视频|
|pingpong|false|不循环反向播放|避免 motion discontinuity|

---

# 十、整个工作流真正的“参数组”

这个 Wan2.2 工作流真正的本质是：

```text
多模块协同的视频扩散系统
```

它不是：

```text
节点乱连
```

而是：

**一整套协同参数系统**。

## 模型参数组

```text
Wan2.2 UNET
+ Wan2.1 VAE
+ umt5_xxl
+ Wan 4step LoRA
```

属于：

**同一模型生态系统**。

## 采样参数组

```text
Euler
Simple
6 steps
CFG=1
```

属于：

**少步视频扩散参数组**。

## 时序参数组

```text
81 frames
16 fps
```

属于：

**约 5 秒视频生成参数组**。

## 精度参数组

```text
high_noise → fp16
low_noise → fp8
```

属于：

**分阶段精度优化策略**。

---

# 十一、最终总结

这个 Wan2.2 工作流真正重要的并不是：

```text
节点数量
```

而是：

```text
整个参数系统是否协同一致
```

包括：

- latent 空间一致
    
- text embedding 一致
    
- LoRA 与模型结构一致
    
- high_noise / low_noise 分工一致
    
- sampler trajectory 一致
    
- temporal attention 稳定
    

真正的视频扩散系统，本质上已经不再是：

```text
节点拼图
```

而是：

**AI 视频扩散系统工程**。