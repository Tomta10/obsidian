

# —— 基于“首帧 + 中间帧 + 尾帧”的 LTX2.3 I2V 工作流学习总结

这份工作流比前面的 Wan2.2 单图 I2V 明显复杂。

它不再只是：

```text
一张图 → 视频
```

而是：

```text
首帧图像 + 中间帧图像 + 尾帧图像
↓
多关键帧 latent 注入
↓
第一阶段视频生成
↓
音视频 latent 分离
↓
latent 空间上采样
↓
首帧再约束
↓
第二阶段 refine
↓
VAE 解码 + 音频解码
↓
视频合成
```

因此，这个工作流的核心不再只是“图生视频”，而是：

**基于多关键帧约束的视频扩散生成系统**。

它的目标是让视频不仅从首帧出发，还要在时间轴中间接近中间帧，并最终自然收束到尾帧。

---

# 一、工作流总体架构

这个 LTX2.3 工作流可以拆成八个核心模块：

```text
┌────────────────────────────┐
│  1. 全局控制参数模块        │
│  Width / Height / Length / FPS
└─────────────┬──────────────┘
              │
              ▼
┌────────────────────────────┐
│  2. 三图输入与预处理模块    │
│  Start / Middle / End Frame
└─────────────┬──────────────┘
              │ IMAGE
              ▼
┌────────────────────────────┐
│  3. 文本提示词生成模块      │
│  LLM Prompt → Text Encode  │
└─────────────┬──────────────┘
              │ CONDITIONING
              ▼
┌────────────────────────────┐
│  4. 模型加载与加速模块      │
│  LTX2.3 Model + LoRA + Patch
└─────────────┬──────────────┘
              │ MODEL / VAE / CLIP
              ▼
┌────────────────────────────┐
│  5. 三关键帧 latent 注入模块│
│  Empty Video Latent + 3 Images
└─────────────┬──────────────┘
              │ AV LATENT
              ▼
┌────────────────────────────┐
│  6. 第一阶段采样模块        │
│  Structure / Motion Sampling
└─────────────┬──────────────┘
              │ VIDEO LATENT
              ▼
┌────────────────────────────┐
│  7. Latent Upscale + Refine │
│  Spatial Upscale + Re-sample
└─────────────┬──────────────┘
              │ REFINED LATENT
              ▼
┌────────────────────────────┐
│  8. 解码与视频输出模块      │
│  VAE Decode + Audio Decode + MP4
└────────────────────────────┘
```

整个系统中最重要的不是单个节点，而是这些数据流之间的协同：

|数据流|来源|作用|
|---|---|---|
|IMAGE FLOW|三张关键帧图像|提供首/中/尾视觉约束|
|TEXT FLOW|LLM 生成提示词 + Text Encoder|提供动作、镜头、氛围语义|
|MODEL FLOW|LTX2.3 checkpoint + LoRA + patch|提供扩散生成能力|
|VIDEO LATENT FLOW|Empty latent + keyframe injection + sampler|真正的视频生成空间|
|AUDIO LATENT FLOW|Empty audio latent / audio VAE|与 LTX AV latent 结构对齐|
|OUTPUT FLOW|VAE decode + VideoCombine|输出视频文件|

这个工作流真正高级的地方在于：

**它不是只用图像作为起点，而是在 latent 时间轴上插入多个关键视觉锚点。**

---

# 二、全局控制参数模块

## 组成

```text
PrimitiveInt: Width
PrimitiveInt: Height
PrimitiveInt: Length
PrimitiveInt: Frame Rate
SimpleMath+
ComfyMathExpression
```

这个模块负责定义整个视频的基础时空结构。

在该工作流中：

```text
Width = 720
Height = 1024
Length = 5 秒
Frame Rate = 24 fps
```

但注意：

ComfyUI 中如果某个参数输入端被连线，**连线输入会覆盖节点面板上的 widget 值**。

因此，部分节点面板里虽然显示旧值，但实际运行值应以连接线传入的 Primitive / Math 节点为准。

例如：

```text
Length = 5
Frame Rate = 24
frames = Length × Frame Rate + 1
       = 5 × 24 + 1
       = 121 frames
```

中间帧索引由：

```text
round(0.5 × frames)
```

得到，约为：

```text
60
```

因此三关键帧大致对应：

```text
首帧：index = 0
中间帧：index ≈ 60
尾帧：index = -1
```

这里的 `-1` 通常表示最后一帧。

## 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|Width|720|输出视频宽度|适合竖屏人物视频，显存压力适中|
|Height|1024|输出视频高度|适合人物/古装/竖构图场景|
|Length|5|视频时长，单位秒|适合首中尾三关键帧过渡|
|Frame Rate|24|视频帧率|更接近电影感，也利于动作连续|
|frames|5×24+1=121|总帧数计算|+1 保证首尾帧都能落在时间轴端点|
|middle index|round(0.5×frames)≈60|中间帧位置|让第二张图约束视频中点|
|latent width|720/2=360|低分辨 latent 宽度|先低分辨率生成，再 latent upscale|
|latent height|1024/2=512|低分辨 latent 高度|降低第一阶段采样成本|

---

# 三、三图输入与图像预处理模块

## 组成

```text
LoadImage × 3
ResizeImageMaskNode / ImageResizeKJv2
ResizeImagesByLongerEdge
LTXVPreprocess × 3
```

这个模块处理三张输入图像：

```text
image_1：首帧
image_2：中间帧
image_3：尾帧
```

它们分别经过 resize 与 LTXVPreprocess 后，进入后面的关键帧 latent 注入节点。

这个工作流不是简单把图片拼接成视频，而是把三张图作为：

**时间轴上的视觉锚点**。

也就是说：

```text
首帧图像 → 约束第 0 帧
中间帧图像 → 约束中间帧
尾帧图像 → 约束最后一帧
```

这样模型生成视频时，不仅知道“从哪里开始”，还知道“中途要经过什么状态”，以及“最终要停在哪里”。

## 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|LoadImage ×3|三张输入图|提供首/中/尾视觉锚点|提高视频转场可控性|
|ImageResizeKJv2|720×1024|标准化输入尺寸|保持三图比例与视频尺寸一致|
|ResizeImageMaskNode|scale dimensions|对首帧做尺寸规范|确保首帧进入 latent 前尺寸匹配|
|ResizeImagesByLongerEdge|1536|长边放大处理|为 LTXVPreprocess 提供更高质量输入|
|LTXVPreprocess|img_compression = 18|LTX 图像预处理/压缩|匹配 LTXV 图像条件编码方式|
|三图尺寸统一|enabled|保持关键帧空间一致|避免首中尾帧构图跳变|

这里有一个非常重要的设计：

**三张图必须尽量保持主体、构图、画幅比例一致。**

如果三图差异过大，模型会被迫在短时间内完成剧烈视觉变换，容易出现：

- 人脸漂移
    
- 衣服突变
    
- 镜头跳变
    
- 身体结构变形
    
- 中间帧无法自然过渡
    

---

# 四、文本提示词生成与 TEXT FLOW 模块

## 组成

```text
PrimitiveStringMultiline: 用户动作/台词
RH_LLMAPI_Pro_Node
TextCombinerTwo
LTXAVTextEncoderLoader
CLIPTextEncode positive
CLIPTextEncode negative
LTXVConditioning
```

这个模块比普通工作流复杂，因为它加入了一个 LLM 提示词生成节点。

其逻辑是：

```text
用户输入动作/台词
+ 首帧/中帧/尾帧图像信息
↓
LLM 生成英文视频提示词
↓
TextCombinerTwo 追加触发词/风格词
↓
CLIPTextEncode 编码为 conditioning
↓
LTXVConditioning 注入帧率信息
```

其中 `RH_LLMAPI_Pro_Node` 的作用是把中文动作要求转化为更适合视频模型理解的英文长提示词。

例如工作流中的用户输入类似：

```text
动作：镜头推进
台词：古装戏，男人对话后互相拥抱
```

LLM 节点会将其扩展为包含：

- camera push-in
    
- character action chain
    
- facial expression
    
- clothing movement
    
- smooth transition
    
- start/middle/end keyframe guidance
    

的完整英文视频 prompt。

## 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|LLM model|gemini-3.1-pro-preview|自动生成视频 prompt|将中文动作需求转成英文长提示词|
|user prompt|动作/台词文本|控制剧情与动作|作为视频语义核心输入|
|TextCombinerTwo suffix|`, zhuanchang`|追加触发词/风格词|可能用于强化转场/transition LoRA 语义|
|positive encode|LLM 输出文本|生成正向 conditioning|控制动作、镜头、氛围和首中尾过渡|
|negative prompt|text/logo/cartoon 等|抑制错误方向|防止字幕、水印、游戏感、卡通化|
|frame_rate in conditioning|24|把帧率信息注入 conditioning|让模型感知视频节奏|
|text encoder|gemma_3_12B_it + LTX2.3|LTX 对应文本编码器|与 LTX2.3 模型生态匹配|

这里要注意：

**LLM 节点不是视频生成模型，它只是 prompt 架构师。**

真正生成视频的是后面的 LTX2.3 扩散模型。

LLM 的价值在于，它让 prompt 更符合“首中尾帧视频生成”的语言结构。

---

# 五、模型加载、LoRA 与推理加速模块

## 组成

```text
CheckpointLoaderSimple
LTXAVTextEncoderLoader
LTXVAudioVAELoader
LoraLoaderModelOnly × 2
PathchSageAttentionKJ
ModelPatchTorchSettings
LTXVChunkFeedForward
LatentUpscaleModelLoader
```

这个模块是整个工作流的模型基础。

它加载了：

```text
LTX2.3 主模型
LTX2.3 文本编码器
LTX2.3 音频 VAE
Transition LoRA
Distilled LoRA
Latent x2 Upscaler
```

其中最关键的是：

```text
ltx-2.3-22b-dev
```

这是主视频扩散模型。

另外两个 LoRA 分别承担不同作用：

```text
ltx-2.3-22b-distilled-lora-384
LTX-2.3-Transition-LORA
```

可以理解为：

- distilled LoRA：提高少步采样效率
    
- transition LoRA：强化首中尾关键帧之间的过渡能力
    

## 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|checkpoint|ltx-2.3-22b-dev|LTX2.3 主模型|提供视频扩散生成能力|
|audio VAE|ltx-2.3-22b-dev|LTX 音频 latent 对应 VAE|保持 AV latent 结构兼容|
|text encoder|gemma_3_12B_it + LTX2.3|LTX 对应文本编码系统|与模型 attention 维度匹配|
|distilled LoRA|ltx-2.3-22b-distilled-lora-384|少步蒸馏加速|适配较短 sigma 序列采样|
|distilled strength|0.5|中等 LoRA 注入|平衡速度与画面稳定|
|transition LoRA|LTX-2.3-Transition-LORA|转场增强|强化首中尾帧之间的连续过渡|
|transition strength|0.5|中等转场强度|避免过强导致画面漂移|
|SageAttention patch|auto|attention 加速|降低显存与提升推理速度|
|fp16 accumulation|true|半精度累积优化|加快推理并控制显存|
|chunk feedforward|chunks=4, size=4096|前馈层分块|降低大模型显存峰值|
|latent upscaler|ltx-2.3-spatial-upscaler-x2|latent 空间超分|第一阶段低分辨生成后再提升清晰度|

这个模块有严格生态对应关系：

```text
LTX2.3 checkpoint
↔ LTX2.3 text encoder
↔ LTX2.3 audio VAE
↔ LTX2.3 LoRA
↔ LTX2.3 latent upscaler
```

这些组件不能随意换成 Wan、SDXL、Flux 或其他模型生态中的组件。

否则很容易出现：

- 维度不匹配
    
- latent 解码失败
    
- LoRA 权重无法加载
    
- 采样结果异常
    
- 视频结构崩坏
    

---

# 六、三关键帧 latent 注入模块

## 组成

```text
EmptyLTXVLatentVideo
LTXVEmptyLatentAudio
LTXVImgToVideoInplaceKJ
LTXVConcatAVLatent
```

这是该工作流最核心、最值得学习的模块。

普通图生视频通常只做：

```text
首帧图像 → video latent
```

而这个工作流做的是：

```text
空视频 latent
+ 首帧 image_1 at index 0
+ 中间帧 image_2 at index 约60
+ 尾帧 image_3 at index -1
↓
多关键帧条件 video latent
```

也就是说，它在视频 latent 时间轴中插入了三个视觉锚点。

这就是为什么它可以更好地控制：

- 视频起点
    
- 中途变化
    
- 最终落点
    

## 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|EmptyLTXVLatentVideo width|360|低分辨 latent 宽度|先低成本生成整体运动|
|EmptyLTXVLatentVideo height|512|低分辨 latent 高度|对应 720×1024 的半分辨结构|
|length|121 frames|视频 latent 时间长度|5 秒 × 24 fps + 1|
|batch_size|1|单视频生成|降低显存占用|
|image_1 index|0|首帧约束|保证视频从第一张图开始|
|image_1 strength|0.7|首帧注入强度|锚定起点但保留运动自由度|
|image_2 index|round(0.5×frames)≈60|中间帧约束|强制视频中途接近第二张图|
|image_2 strength|0.65|中间帧注入强度|提供方向但避免过硬跳变|
|image_3 index|-1|尾帧约束|让视频最终收束到第三张图|
|image_3 strength|1|尾帧强约束|保证最终画面尽量贴合尾帧|
|audio latent|empty audio latent|构造 AV latent|满足 LTX AV latent 结构|
|AV concat|video + audio|拼接音视频 latent|供 LTX 采样器统一处理|

这里最关键的是三组 index 与 strength。

可以理解为：

```text
index 控制图像插入时间点
strength 控制图像约束强度
```

如果 strength 太低，关键帧约束不明显。

如果 strength 太高，视频容易变成硬切或局部扭曲。

当前设置：

```text
首帧 0.7
中间帧 0.65
尾帧 1
```

说明作者更希望：

- 开头不要太死，允许动作起势
    
- 中间帧作为柔性引导
    
- 尾帧强制收束，保证最终落点
    

---

# 七、第一阶段采样模块：低分辨率结构生成

## 组成

```text
RandomNoise
CFGGuider
KSamplerSelect
ManualSigmas
SamplerCustomAdvanced
LTXVSeparateAVLatent
LTXVCropGuides
```

第一阶段的任务是：

**在低分辨率 video latent 中生成主要运动结构。**

它的输入是：

```text
三关键帧注入后的 AV latent
+ positive / negative conditioning
+ random noise
+ LTX2.3 model
+ sigma schedule
```

输出后再通过：

```text
LTXVSeparateAVLatent
```

把 AV latent 分离为：

```text
video_latent
+ audio_latent
```

其中 video_latent 会进入后面的 latent upscaler。

## 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|noise_seed|randomize|随机噪声源|控制视频随机性与变化|
|cfg|1|弱文本引导|保持视频时间连续性|
|sampler|euler_ancestral_cfg_pp|带随机性的 Euler 采样|增强运动生成与动态变化|
|sigmas|1.0 → 0.0 多段序列|手动噪声调度|控制低分辨率阶段去噪轨迹|
|ManualSigmas|13 个 sigma 点|自定义采样路径|精细控制 LTX2.3 少步生成|
|LTXVConditioning|frame_rate=24|条件中注入帧率|让模型按 24fps 节奏理解运动|
|LTXVCropGuides|裁剪 guide 信息|对齐 conditioning 与 latent|避免 guide 与 latent 尺寸不一致|
|SeparateAVLatent|enabled|分离音视频 latent|后续只对 video latent 做空间上采样|

第一阶段使用 `euler_ancestral_cfg_pp`，说明它更强调：

**运动生成与随机动态展开**。

这适合作为第一阶段，因为此时主要任务不是锐化细节，而是让首帧、中间帧、尾帧之间形成合理运动路径。

---

# 八、Latent Upscale 与首帧再注入模块

## 组成

```text
LTXVLatentUpsampler
LTXVImgToVideoInplace
LTXVConcatAVLatent
```

第一阶段得到的是低分辨率 video latent。

随后工作流使用：

```text
ltx-2.3-spatial-upscaler-x2
```

进行 latent 空间上采样。

这一步不是像素超分，而是：

**在 latent 空间提升视频空间分辨率**。

上采样后，工作流又通过：

```text
LTXVImgToVideoInplace
```

把首帧图像再次注入到上采样后的 latent 中。

这一步很重要。

因为 latent upscaling 可能会带来：

- 首帧细节漂移
    
- 人脸结构变化
    
- 构图轻微偏移
    

所以再次注入首帧可以重新锚定视频起点。

## 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|latent upscaler|ltx-2.3-spatial-upscaler-x2|latent 空间 x2 上采样|提升最终视频分辨率与细节|
|upsample input|第一阶段 video_latent|低分辨率视频结构|保留已生成 motion path|
|VAE input|LTX2.3 VAE|latent 空间解释器|确保 upscaler 正确理解 latent|
|ImgToVideoInplace image|首帧预处理图|再次注入起点图像|防止 upscaling 后首帧漂移|
|strength|1|强图像约束|使上采样后首帧重新贴合原图|
|bypass|false|不跳过该节点|启用首帧再约束|
|AV concat|video + audio|重组 AV latent|供第二阶段采样 refine|

这个模块体现了非常典型的两段式视频生成思想：

```text
先低分辨率生成运动
再高分辨率修复细节
```

这比直接高分辨率生成更稳定，也更省显存。

---

# 九、第二阶段采样模块：高分辨率 refine

## 组成

```text
RandomNoise
CFGGuider
KSamplerSelect
ManualSigmas
SamplerCustomAdvanced
LTXVSeparateAVLatent
```

第二阶段的任务不是重新生成视频，而是：

**在上采样后的 latent 上进行高分辨率细节 refine。**

它使用新的 sigma 序列：

```text
0.85, 0.7250, 0.4219, 0.0
```

这个 sigma 序列明显比第一阶段短，而且从 0.85 开始，不再从 1.0 开始。

说明第二阶段不是完全重噪声生成，而是：

**中低噪声范围内的修复采样。**

## 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|noise_seed|randomize|第二阶段随机扰动|给 refine 留出细节变化空间|
|cfg|1|弱文本引导|避免高分辨阶段破坏时序连续性|
|sampler|euler_cfg_pp|更确定性的 Euler 采样|比第一阶段更适合细节收敛|
|sigmas|0.85 → 0.0|中低噪声 refine|避免重建整个视频结构|
|ManualSigmas|4 个 sigma 点|少步修复路径|提高速度并减少过度改变|
|latent input|upscaled AV latent|高分辨 latent|在已有 motion 上细化|
|SeparateAVLatent|enabled|分离最终 video/audio latent|供 VAE 与 audio VAE 解码|

第一阶段和第二阶段采样器不同：

```text
第一阶段：euler_ancestral_cfg_pp
第二阶段：euler_cfg_pp
```

这说明设计者希望：

- 第一阶段更有随机探索性，帮助生成运动
    
- 第二阶段更稳定收敛，帮助细节修复
    

这是这个工作流很值得学习的地方。

---

# 十、解码与视频输出模块

## 组成

```text
VAEDecodeTiled
LTXVAudioVAEDecode
VHS_VideoCombine
```

最终的 AV latent 被分离为：

```text
video_latent
+ audio_latent
```

其中：

```text
video_latent → VAEDecodeTiled → IMAGE sequence
audio_latent → LTXVAudioVAEDecode → AUDIO
```

然后通过：

```text
VHS_VideoCombine
```

合成为 MP4。

## 参数说明

|参数|当前值|原理|为什么这样设置|
|---|---|---|---|
|VAEDecodeTiled|enabled|分块 VAE 解码|降低高分辨视频解码显存|
|tile_size|768|单块解码尺寸|平衡质量与显存|
|overlap|64|tile 重叠|减少块边界 artifact|
|temporal_size|4096|时间/批处理分块参数|降低长视频解码压力|
|audio decode|enabled|解码 audio latent|满足 LTX AV 输出结构|
|frame_rate|24|输出帧率|与 conditioning 和 frames 计算一致|
|format|h264-mp4|视频编码格式|通用性好|
|crf|19|压缩质量|平衡画质与文件体积|
|save_output|true|保存视频|输出最终 MP4|

这里要注意：

虽然 VHS_VideoCombine 节点面板中可能显示 frame_rate 的旧 widget 值，但该工作流实际通过连线将 Frame Rate 参数传入输出节点。

因此真正有效的输出帧率应以全局 Frame Rate 节点为准。

---

# 十一、这个工作流的核心信息流总结

可以把整个工作流理解成三条主线。

## 第一条：图像关键帧控制线

```text
首帧 / 中间帧 / 尾帧
↓
Resize + Preprocess
↓
LTXVImgToVideoInplaceKJ
↓
三关键帧 latent 注入
```

这条线负责：

**视频视觉轨迹控制**。

## 第二条：文本语义控制线

```text
用户动作/台词
↓
LLM 生成英文视频 prompt
↓
CLIPTextEncode
↓
LTXVConditioning
↓
CFGGuider
```

这条线负责：

**动作、镜头、台词、氛围控制**。

## 第三条：latent 扩散生成线

```text
Empty video latent + Empty audio latent
↓
三关键帧注入
↓
第一阶段采样
↓
video/audio latent 分离
↓
video latent 上采样
↓
首帧再注入
↓
第二阶段 refine
↓
VAE decode
↓
VideoCombine
```

这条线负责：

**真正的视频生成与细节恢复**。

---

# 十二、与前一个 Wan2.2 工作流的关键区别

|对比项|Wan2.2 单图 I2V|当前 LTX2.3 三图工作流|
|---|---|---|
|图像输入|一张起始图|首帧 + 中间帧 + 尾帧|
|关键帧控制|主要控制开头|控制起点、中点、终点|
|latent 初始化|图像转视频 latent|空 latent 中多点注入图像|
|采样结构|高噪/低噪双模型|低分辨生成 + latent upscale + refine|
|文本模块|手写 prompt|LLM 自动扩展视频 prompt|
|模型生态|Wan2.2|LTX2.3|
|音频 latent|通常没有|有 AV latent 结构|
|上采样|通常像素后处理|latent 空间 x2 upscaler|
|适用场景|单图动起来|首中尾转场、剧情连续、关键姿态控制|

这个 LTX2.3 工作流更像是：

**关键帧动画 + 视频扩散模型**

的结合。

---

# 十三、最终总结

这个工作流真正的高级之处在于：

**它把视频生成问题转化成了时间轴关键帧约束问题。**

也就是说，它不是让模型自由地从一张图发散，而是给模型明确了：

```text
第 0 帧应该像首帧
第 60 帧应该靠近中间帧
最后一帧应该靠近尾帧
```

然后再用文本提示词控制：

```text
中间过程如何运动
镜头如何推进
人物如何说话
动作如何衔接
情绪如何变化
```

最后通过两阶段采样完成：

```text
低分辨率生成运动结构
高分辨率 refine 细节
```

因此，这个工作流的本质是：

**LTX2.3 多关键帧约束视频扩散系统**。

它比普通图生视频更复杂，但也更可控，尤其适合：

- 首尾帧转场
    
- 中间姿态控制
    
- 剧情动作连续
    
- 人物靠近/拥抱/转身
    
- 镜头推进
    
- 三图叙事视频
    
- 需要明确终点的视频生成
    

真正需要掌握的不是某个单独节点，而是：

```text
关键帧如何注入 latent 时间轴
文本 conditioning 如何控制运动过程
sigma schedule 如何分阶段采样
latent upscaler 如何保留运动并提升细节
```

理解这些之后，你就不只是会运行工作流，而是开始理解：

**首中尾帧视频生成系统的工程逻辑**。