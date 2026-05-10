

## —— Wan2.2 官方图生视频（Image-to-Video）工作流详解

本报告将对你提供的 ComfyUI 工作流进行系统级解析。  
内容包括：

1. 工作流整体结构
    
2. 各节点功能与参数详解
    
3. 数据流 / 信息流分析
    
4. 拓扑结构解析
    
5. 两阶段采样（高噪/低噪）机制
    
6. Latent（潜空间）传播机制
    
7. 条件控制（Prompt Conditioning）原理
    
8. 视频生成流程解析
    
9. 各模型（UNET / VAE / CLIP / LoRA）之间的协作关系
    
10. ComfyUI 中节点式 AI 工作流的本质
    
11. 该工作流的优化方向
    
12. 学习路线建议
    

---

# 一、工作流总体功能

该工作流属于：

# Wan2.2 Image-to-Video（图生视频）工作流

核心作用：

输入一张图片 → 结合文本提示词 → 生成连续动态视频。

其本质属于：

# Diffusion Video Generation（扩散式视频生成）

该工作流使用了：

- Wan2.2 视频模型
    
- 双阶段采样
    
- LoRA 加速采样
    
- VAE 编解码
    
- CLIP 文本编码
    
- Latent Video Diffusion
    

其生成流程类似于：

输入图像 → 编码到潜空间 → 扩散生成视频latent → 去噪 → 解码 → 合成为视频

---

# 二、整体拓扑结构（Workflow Topology）

该工作流可以拆分成六大模块：

```text
┌─────────────────────┐
│ 1. 文本条件模块      │
│ CLIP + Prompt       │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ 2. 输入图像模块      │
│ LoadImage + Resize  │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ 3. 视频初始化模块    │
│ WanImageToVideo     │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ 4. 双阶段扩散采样    │
│ 高噪 → 低噪          │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ 5. VAE解码模块       │
│ latent → image      │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ 6. 视频合成模块      │
│ VHS_VideoCombine    │
└─────────────────────┘
```

这是一个非常标准的：

# 条件扩散视频生成架构

---

# 三、ComfyUI 节点系统本质

在理解节点前，必须先理解：

# ComfyUI 本质上是“有向无环图（DAG）”

即：

Directed Acyclic Graph

每个节点：

- 输入数据
    
- 处理数据
    
- 输出数据
    

节点之间通过 Link（连接线）传递：

- IMAGE
    
- LATENT
    
- MODEL
    
- CONDITIONING
    
- VAE
    
- CLIP
    

等对象。

因此：

# ComfyUI 不是“执行代码”

而是：

# 数据流驱动执行

即：

谁依赖谁 → 自动形成执行顺序。

---

# 四、工作流核心信息流

该工作流的真正信息流如下：

```text
文本Prompt
   │
   ▼
CLIP编码
   │
   ▼
Conditioning

输入图片
   │
   ▼
图像缩放
   │
   ▼
WanImageToVideo
   │
   ├── 生成初始latent
   ├── 注入图像条件
   └── 注入文本条件

          │
          ▼
第一阶段采样（高噪）
          │
          ▼
中间latent
          │
          ▼
第二阶段采样（低噪）
          │
          ▼
最终视频latent
          │
          ▼
VAE Decode
          │
          ▼
视频帧
          │
          ▼
Video Combine
          │
          ▼
MP4视频
```

---

# 五、节点详解（按执行顺序）

---

# 1. LoadImage 节点

节点：

```text
LoadImage
```

作用：

# 加载输入图像

输出：

- IMAGE
    
- MASK
    

这里：

```text
IMAGE → 真正图像数据
MASK → 蒙版（当前未使用）
```

在你的工作流中：

```text
1c2c5b3e....jpg
```

被作为：

# 视频生成的起始帧

---

# 六、ImageScaleByAspectRatio V2

节点：

```text
LayerUtility: ImageScaleByAspectRatio V2
```

这是一个：

# 图像预处理节点

功能：

- 调整输入图像尺寸
    
- 保持宽高比
    
- 补边（letterbox）
    
- 输出规范化尺寸
    

当前参数：

```text
fit = letterbox
method = lanczos
scale_to_length = 832
```

说明：

# 该节点负责把输入图片变成模型要求的尺寸

输出：

- image
    
- width
    
- height
    

其中：

```text
832 × 480
```

是视频模型的目标分辨率。

---

# 七、CLIPLoader

节点：

```text
CLIPLoader
```

加载：

```text
umt5_xxl_fp8_e4m3fn_scaled.safetensors
```

这里非常关键。

很多初学者误以为：

# CLIP 是“生成图像”的模型

其实不是。

CLIP 的真正作用：

# 把自然语言转换成语义向量

即：

```text
Prompt
↓
高维语义Embedding
```

例如：

```text
“角色面向镜头微笑”
```

会被编码成：

```text
768维 / 1024维 / 更高维向量
```

这个向量会告诉扩散模型：

# “你应该生成什么内容”

---

# 八、CLIPTextEncode（正向提示词）

节点：

```text
CLIPTextEncode
```

Prompt：

```text
角色面向镜头微笑，展示自己...
```

功能：

# 将文本转换为 Conditioning

输出：

```text
CONDITIONING
```

这是：

# 扩散模型的条件控制信号

本质：

```text
文本 → embedding → cross attention conditioning
```

这会影响：

- 动作
    
- 表情
    
- 风格
    
- 服装
    
- 摄影语言
    
- 镜头行为
    

---

# 九、CLIPTextEncode（负向提示词）

负面 Prompt：

```text
NSFW、错误手指、畸形、模糊...
```

作用：

# 告诉模型“不要生成什么”

这在扩散模型中极其重要。

因为：

# 扩散模型本质上是概率采样

负面 Prompt 会：

# 压制某些方向的概率

例如：

```text
extra fingers
```

会降低生成六根手指的概率。

---

# 十、UNETLoader

这里有两个：

```text
高噪模型
低噪模型
```

这是整个工作流最核心部分。

---

# 十一、UNET 的本质

UNET 是：

# Diffusion Model 的核心去噪网络

它负责：

```text
输入 noisy latent
↓
预测 noise
↓
逐步去噪
↓
恢复图像/video latent
```

因此：

# 真正“生成内容”的是 UNET

而不是 CLIP。

---

# 十二、为什么有两个 UNET？

这里使用：

```text
wan2.2_i2v_high_noise_14B
wan2.2_i2v_low_noise_14B
```

这是：

# 双阶段去噪架构

原理：

---

## 第一阶段：High Noise

负责：

# 大结构生成

包括：

- 动作
    
- 镜头运动
    
- 主体姿态
    
- 动态趋势
    
- 视频时序结构
    

因为高噪阶段：

```text
latent 非常混乱
```

因此模型更关注：

# 全局结构

---

## 第二阶段：Low Noise

负责：

# 细节修复

包括：

- 面部
    
- 手部
    
- 纹理
    
- 服装
    
- 边缘
    
- 光影
    

因为低噪阶段：

latent 已接近成品。

因此更关注：

# 局部细节

---

# 十三、LoRA Loader

节点：

```text
LoraLoaderModelOnly
```

LoRA：

# Low Rank Adaptation

作用：

# 微调模型行为

而无需重新训练整个模型。

这里加载：

```text
lightx2v_4steps_lora
```

含义：

# 加速四步采样的视频LoRA

其本质：

# 改变 UNET 权重

从而：

- 更适合少步数采样
    
- 提高速度
    
- 减少闪烁
    
- 强化运动一致性
    

---

# 十四、ModelSamplingSD3

这个节点很多人不理解。

它的作用：

# 修改采样调度参数

参数：

```text
shift = 5
```

其本质：

# 调整噪声时间步分布

影响：

- 去噪曲线
    
- 视频稳定性
    
- 动态一致性
    
- 细节保留
    

这是：

# Sampling Schedule 调整器

---

# 十五、WanImageToVideo

这是整个工作流：

# 真正的视频初始化节点

输入：

- positive conditioning
    
- negative conditioning
    
- VAE
    
- start image
    
- width
    
- height
    

输出：

- positive
    
- negative
    
- latent
    

---

# 十六、WanImageToVideo 的核心作用

它会：

# 把输入图片编码到视频latent空间

本质：

```text
image
↓
VAE Encode
↓
latent frame
↓
扩展成 temporal latent
↓
形成视频latent
```

然后：

# 注入时间维度

即：

```text
T × H × W × C
```

而不再是单张图片：

```text
H × W × C
```

这一步：

# 正是 Image → Video 的核心。

---

# 十七、Latent 的本质

这是理解扩散模型最关键的概念。

---

## 什么是 latent？

latent：

# 潜空间表示

并不是图像本身。

例如：

```text
512×512 RGB 图像
```

可能会被压缩成：

```text
64×64×4 latent
```

这样：

# 扩散计算量大幅下降

因此：

扩散模型并不是直接生成图像。

而是：

# 在 latent 空间生成。

最后再：

```text
latent → VAE decode → image
```

---

# 十八、KSamplerAdvanced（第一阶段）

这是：

# 高噪采样器

参数：

```text
steps = 6
start_at_step = 0
end_at_step = 3
```

说明：

# 只运行前3步

即：

```text
高噪阶段
```

作用：

# 完成粗结构生成

包括：

- 大动作
    
- 时序运动
    
- 镜头趋势
    

---

# 十九、KSamplerAdvanced（第二阶段）

参数：

```text
start_at_step = 3
end_at_step = 10000
```

说明：

# 接管后续低噪阶段

作用：

# 完成细节恢复

包括：

- 面部
    
- 纹理
    
- 光影
    
- 动作平滑
    

---

# 二十、为什么这样拆分？

这是现代视频扩散的重要技巧：

# Multi-stage Denoising

原因：

不同噪声阶段：

模型关注重点不同。

因此：

# 使用专门训练的高噪/低噪模型

能显著提高：

- 视频稳定性
    
- 时序一致性
    
- 动作自然度
    
- 清晰度
    

这是目前：

# 高级视频模型的常见结构

包括：

- Wan
    
- HunyuanVideo
    
- Kling
    
- Sora 类模型
    

都会采用类似思想。

---

# 二十一、VAE Decode

节点：

```text
VAEDecode
```

作用：

# latent → image

即：

```text
潜空间 → 像素空间
```

输出：

```text
IMAGE sequence
```

即视频帧。

---

# 二十二、VAE 的本质

VAE：

# Variational AutoEncoder

它由：

- Encoder
    
- Decoder
    

组成。

在扩散模型中：

---

## Encoder

负责：

```text
image → latent
```

---

## Decoder

负责：

```text
latent → image
```

---

# 二十三、为什么必须使用 VAE？

因为：

# 直接在像素空间扩散太昂贵

latent diffusion 的核心：

# 在压缩空间做扩散

因此：

VAE 是扩散模型的重要组成部分。

---

# 二十四、VHS_VideoCombine

作用：

# 将帧序列编码为 MP4

参数：

```text
frame_rate = 16
format = h264-mp4
```

其本质：

```text
image sequence
↓
ffmpeg encoding
↓
video file
```

输出：

```text
.mp4
```

---

# 二十五、为什么有两个 VideoCombine？

因为：

工作流同时输出：

- 中间结果
    
- 最终结果
    

一个对应：

高噪阶段输出。

另一个对应：

最终低噪结果。

这有助于：

# 调试视频生成过程

---

# 二十六、整个工作流的数据类型系统

ComfyUI 的节点连接：

# 必须类型匹配

例如：

---

## IMAGE

表示：

```text
RGB像素图像
```

---

## LATENT

表示：

```text
潜空间张量
```

---

## MODEL

表示：

```text
UNET模型对象
```

---

## CONDITIONING

表示：

```text
文本条件向量
```

---

## VAE

表示：

```text
VAE模型对象
```

---

# 二十七、真正的执行顺序

虽然节点摆放位置看似随意。

但真正执行顺序由：

# 依赖关系决定

例如：

```text
KSampler
依赖：

MODEL
CONDITIONING
LATENT
```

因此：

ComfyUI 会自动先执行：

- UNETLoader
    
- CLIPTextEncode
    
- WanImageToVideo
    

最后才执行 KSampler。

---

# 二十八、这个工作流为什么质量高？

原因包括：

---

## 1. 双阶段采样

高低噪分离。

---

## 2. 专门的视频模型

Wan2.2 是视频扩散模型。

---

## 3. LoRA 加速

提高少步数质量。

---

## 4. 时序 latent

不是逐帧生成。

而是：

# 直接生成时间连续的视频latent。

因此时序一致性更好。

---

# 二十九、该工作流的潜在问题

---

## 1. 步数偏少

```text
steps = 6
```

速度快。

但：

- 动作可能僵硬
    
- 细节不足
    

---

## 2. CFG 太低

```text
cfg = 1
```

意味着：

Prompt 约束较弱。

视频更自由。

但可能偏离 Prompt。

---

## 3. 没有 motion control

没有：

- optical flow
    
- trajectory
    
- pose control
    

因此动作不可控。

---

# 三十、如何优化该工作流

---

## 提高清晰度

增加：

```text
steps = 12~20
```

---

## 提高 Prompt 控制力

提高：

```text
cfg = 3~6
```

---

## 提高稳定性

增加：

- temporal LoRA
    
- consistency model
    
- motion module
    

---

## 增强运动控制

加入：

- AnimateDiff
    
- MotionDirector
    
- ControlNet Pose
    

---

# 三十一、你必须真正理解的核心

学习 ComfyUI 时。

真正重要的不是：

# “节点名字”

而是：

# 数据流

你必须逐渐建立：

```text
文本 → conditioning
图像 → latent
latent → diffusion
diffusion → denoise
latent → VAE decode
image sequence → video
```

这种：

# AI生成系统的数据流思维。

---

# 三十二、整个工作流的本质总结

这个工作流本质上是：

# 条件视频扩散系统

它完成：

```text
图片条件
+ 文本条件
+ 视频扩散模型
+ 双阶段去噪
+ latent diffusion
```

最终生成：

# 时序连续的视频。

---

# 三十三、该工作流对应的 AI 理论

它背后涉及：

---

## 1. Diffusion Model

扩散模型。

---

## 2. Latent Diffusion

潜空间扩散。

---

## 3. CLIP Conditioning

文本条件控制。

---

## 4. Cross Attention

跨模态注意力。

---

## 5. Temporal Modeling

时间建模。

---

## 6. Denoising Schedule

去噪调度。

---

## 7. Video Latent Space

视频潜空间。

---

# 三十四、建议你的学习路线

如果你想真正精通 ComfyUI。

建议按以下顺序：

---

## 第一阶段：节点理解

重点：

- Loader
    
- Sampler
    
- VAE
    
- CLIP
    
- Conditioning
    

---

## 第二阶段：扩散模型原理

学习：

- DDPM
    
- DDIM
    
- Euler
    
- DPM++
    
- CFG
    
- Scheduler
    

---

## 第三阶段：latent 理解

学习：

- VAE
    
- latent diffusion
    
- embedding
    

---

## 第四阶段：视频模型

学习：

- temporal attention
    
- motion module
    
- video latent
    
- consistency
    

---

## 第五阶段：ComfyUI 架构

学习：

- custom nodes
    
- execution engine
    
- graph scheduling
    
- tensor routing
    

---

# 三十五、最终总结

这个工作流属于：

# 现代高阶视频扩散工作流

其核心思想是：

```text
图像条件化
+ 文本条件化
+ latent video diffusion
+ 双阶段去噪
+ temporal consistency
```

你真正需要建立的认知是：

# ComfyUI 不是“节点拼图”

而是：

# AI生成模型的数据流可视化编排系统。

当你真正理解：

```text
latent 如何流动
conditioning 如何注入
UNET 如何去噪
VAE 如何编解码
```

你就真正进入了：

# AI视频生成系统工程

的核心领域。