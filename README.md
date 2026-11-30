# LowLight-Transformer-Lab

**低光照图像增强的复现、性能对比与 LLFormer 分块融合研究**

我们从两个问题出发。官方预训练模型在相同测试条件下能否复现论文结果？当低光图像需要分块处理时，如何缓解块间接缝，同时说明质量、时间和内存的代价？

本项目完成两模型在 LOL-v1 的预训练模型定量复现，并完成 Retinexformer 在 LOL-v2 Real / Synthetic 的评估。随后固定 LLFormer 网络和权重，研究图块大小、Hann 加权融合和流式重建。主要结论是，**较大图块提高本实验的平均恢复质量，Hann 平滑拼接提高结构相似度和边界连续性，同时带来少量 PSNR 损失**。

## 研究背景与目标

低照度图像中，暗部细节弱，提亮后噪声与色偏更明显。增强方法需要兼顾亮度恢复、细节和颜色。图像分辨率增大后，注意力计算和中间特征还会占用更多资源，分块处理随之产生上下文缩短和块间预测不一致的问题。

我们选取 2023 年的两项代表性工作。Retinexformer 将光照先验与 Transformer 结合，便于研究恢复质量。LLFormer 面向高分辨率，通过轴向注意力与跨层融合建模，便于进一步研究分块推理。两篇论文提供官方代码与预训练权重，共享 LOL-v1 测试基准，使质量比较具有一致的数据基础。论文原始方法与本组工作归属见下表。

| 内容 | 原论文提供 | 本组完成 |
| --- | --- | --- |
| 网络与学习参数 | Retinexformer 光照引导网络，LLFormer 轴向注意力与跨层融合，官方预训练权重 | 固定源码提交，核对 checkpoint 哈希，严格加载并完成本地推理 |
| 数据与参考图 | LOL-v1、LOL-v2 的作者测试划分和配对参考图 | 核验输入来源、划分和文件哈希，使用完整测试划分复算指标 |
| 论文定量结果 | 作者原文表格和评估实现 | 原文与实测逐项对照，统一口径比较两模型，保存逐图指标和同机计时 |
| 分块推理 | LLFormer 官方均值拼接思路和 UHD 测试入口 | 检查覆盖缺口，补齐末端锚点与输出尺寸，建立可运行基线 |
| 融合与实现 | Hann 是已有平滑窗函数 | 实现归一化 Hann 拼接、正权重边界处理和逐块流式累加，并做受控消融 |
| 补充模块消融 | Retinexformer 的光照引导设计 | 归档已有短程训练，发现 A1/A2 标签冲突，修正隔离运行入口并完成四组前向验证 |

固定上游为 Retinexformer `2dd9ae0`、LLFormer `ed5e7bf`，完整提交与许可见 `configs/upstreams.json`、`THIRD_PARTY_NOTICES.md`。

Retinexformer 先从输入估计照度图和光照特征，用照度调制输入，再把光照信息送入 Transformer 的恢复过程，目标是在提亮时恢复细节并抑制退化。LLFormer 通过多尺度网络依次沿行和列计算轴向注意力，并用跨层特征融合整合不同阶段的信息。轴向注意力的上下文随切块而缩短，这一机制直接引出我们的分块研究问题。

## 从问题到结论的研究流程

1. **建立可信基线**。分别准备两个独立 CPU 环境，解决官方入口的设备与依赖兼容问题。记录源码、权重和输入哈希，先用同一张图确认两模型成功加载与推理。
2. **观察需要解释的差异**。两模型增强同一批 5 张官方示例，观察暗区纹理、色彩和噪声，由视觉差异提出统一定量比较需求。
3. **验证复现并比较性能**。在 LOL-v1 全部 15 对图上分别复算论文指标，再用统一 RGB PNG / Gaussian SSIM 协议比较质量。固定一张图、相同电脑与线程，测量一次预热后的五次运行。
4. **提出分块改进问题**。LLFormer 分块会缩短行列注意力上下文。重叠区同一像素有多个预测，均值融合会保留块边缘的预测影响，因此尝试用中心权重更高的 Hann 窗平滑过渡。
5. **用消融回答改进来自哪里**。在训练划分的 1 张开发图上扫描九种网格，冻结四组配置后运行全部 15 对测试图。固定网格比较融合，固定融合比较块大小。
6. **给出收益、代价与适用范围**。结合逐图差值、固定裁图、跨边界梯度误差、重复计时和峰值内存解释结果，再验证流式输出一致性并扩展到长边 2048。

```mermaid
flowchart TD
    A["研究目标与官方源码、预训练权重"] --> B["固定版本、核验哈希、独立环境"]
    B --> C["同图推理与五图视觉对照"]
    C --> D["完整配对测试划分"]
    D --> E["原论文指标复算"]
    D --> F["统一质量指标与同机资源测量"]
    E --> G["LLFormer 分块的上下文与接缝问题"]
    F --> G
    G --> H["开发图选配置并冻结"]
    H --> I["A/B/C/D 全测试集受控消融"]
    I --> J["接缝、PSNR、SSIM 与资源权衡"]
    J --> K["流式等价验证与长边 2048 扩展"]
    K --> L["结论、局限与原生 UHD 后续验证"]
```

## 数据、工具和评价方式

主要实测日期为 2026-11-25。Windows 环境为 Ryzen 5 5625U、CPU 四线程、Python 3.7.9、PyTorch 1.13.1+cpu 和 scikit-image 0.15.0。两模型在 LOL-v1 使用各自匹配的官方权重，batch=1、RGB float32、原尺寸补边后裁回。图像不做额外提亮或自集成。开发图和正式测试图承担不同用途。

| 指标 | 解释与方向 | 本课题如何使用 |
| --- | --- | --- |
| PSNR ↑ | 根据像素均方误差计算，单位 dB，越高越接近参考图 | 判断整图像素保真，报告逐图值和算术均值 |
| SSIM ↑ | 衡量局部亮度、对比度与结构相似性 | 论文复现沿用各自窗口，模型横向对照统一用 11×11 Gaussian 窗 |
| LPIPS ↓ | 基于学习特征的感知距离 | 复算 LLFormer 论文的 AlexNet LPIPS |
| MAE ↓ | 像素绝对误差的均值 | 复算 LLFormer 论文 [0,1] RGB 误差，边界分析另以 8-bit 灰阶报告 |
| 跨边界梯度误差 ↓ | 预测与 GT 在跨线相邻像素对上的一阶差之差的绝对值 | 在固定边界掩膜上诊断局部不连续，结合真实裁图解释 |
| 时间、峰值工作集 ↓ | 运行开销与进程高水位内存 | 时间给出五次实测分布，内存含加载与当前评估进程生命周期 |

论文中两套 SSIM 窗口不同。我们先用各论文口径验证复现，再用统一口径比较方法。边界指标与全图指标共同回答问题，单项分数不能覆盖人眼感受、颜色真实性与下游任务效果。

## 论文结果与复现实测有多接近

| 模型与测试集 | 图对数 | 论文 PSNR / SSIM | 本组论文口径实测 | PSNR 实测减论文 |
| --- | ---: | --- | --- | ---: |
| Retinexformer，LOL-v1 | 15 | 25.16 / 0.845 | **25.15527 / 0.845458** | −0.00473 dB |
| Retinexformer，LOL-v2 Real | 100 | 22.80 / 0.840 | **22.79550 / 0.839669** | −0.00450 dB |
| Retinexformer，LOL-v2 Synthetic | 100 | 25.67 / 0.930 | **25.67270 / 0.929550** | +0.00270 dB |
| LLFormer，LOL-v1 | 15 | 23.6491 / 0.8163 | **23.64912 / 0.816309** | +0.00002 dB |

LLFormer 另外两项为 LPIPS **0.169239**、MAE **0.063452**，论文分别为 0.1692、0.0635。以上数值按论文公开小数位均吻合。差值处于公开数值的舍入范围内，支持对应表项的复现成功。Retinexformer 的 PSNR 使用裁回后的浮点输出，SSIM 使用量化图。LLFormer 的论文指标按保存的 RGB PNG 计算。

来源 [Retinexformer 表 1](https://arxiv.org/html/2303.06705) · [LLFormer 表 2](https://arxiv.org/html/2212.11548)。逐图 CSV、配置及日志在 `results/m3/`。

## 两个模型的质量、速度与失败场景

在同一批 LOL-v1 图上，统一 RGB PNG 与 Gaussian SSIM 后得到下表。

| 模型 | 平均 PSNR ↑ | 平均 SSIM ↑ | 固定 111.png 前向中位数 | 端到端中位数 [最小, 最大] | 进程峰值工作集 |
| --- | ---: | ---: | ---: | --- | ---: |
| Retinexformer | 25.1531 dB | 0.84546 | 3.92 s | 4.16 s [3.88, 4.25] | 0.93 GiB |
| LLFormer | 23.6491 dB | 0.81846 | 42.60 s | 42.92 s [39.30, 48.66] | 1.78 GiB |

Retinexformer 平均高 **1.5040 dB / 0.02700 SSIM**，PSNR 在 10/15 张图上更高，SSIM 在 13/15 张图上更高。端到端中位数约相差 10.32 倍。该结论对应本机 CPU、600×400 的固定样本和发布权重，模型整体的训练与结构共同影响结果。

![全部15张图的配对PSNR差值](results/presentation/paired_quality.png)

图中正值表示 Retinexformer 更高，负值给出 LLFormer 更高的样本，保留全部 15 对。两种方法各有表现较好的场景，平均优势并未覆盖每张图片。

![同机固定图五次运行时间](results/presentation/runtime.png)

每个点是一轮端到端实测，竖线为中位数。一次预热后计时五次，读图、前向、裁回量化和保存计入端到端，权重加载单独记录。

![五图视觉对照](results/m2/figures/overview.png)

左、中、右依次为输入、Retinexformer、LLFormer。22、111、146、493、778 来自固定官方 demo 的 LOL-v1 测试示例。493.png 可观察彩色物体的亮度与颜色差异，778.png 可观察暗墙噪声和密集栏杆。浅色墙面和大面积暗区仍可见颗粒。视觉图用于解释场景差异，完整测试均值取上面的 15 对结果。

| 方法 | 在本课题中的优势 | 观察到的局限与评价依据 |
| --- | --- | --- |
| Retinexformer | 当前 LOL-v1 平均 PSNR/SSIM 较高，固定 CPU 样本较快 | 仍有浅墙颗粒与暗区噪声，5 张图的 PSNR 低于 LLFormer |
| LLFormer 整图 | 当前消融中的平均质量参照最高，保留整图行列上下文 | 固定 Windows 样本更慢，Apple 实验的进程峰值内存较高 |
| LLFormer 分块 + Hann | 固定网格下 SSIM 和接缝梯度误差改善，分块进程峰值较低 | PSNR 略降，分块在当前 Apple CPU 样本上耗时增加 |

## 本组改进与四组消融

我们把输出重建写成 `output = Σ(weight × prediction) / Σ(weight)`。Hann 窗降低块边缘权重，权重设置 0.001 正下限，末端锚点保证完整覆盖。流式实现每次预测一块并立即累加，减少同时保存全部预测图块的需求。

| 实验组 | 图块 / 步长 | 融合 | 平均 PSNR ↑ | 平均 SSIM ↑ | 跨边界梯度误差 ↓ |
| --- | --- | --- | ---: | ---: | ---: |
| 整图参照 | 整图 | — | 23.6486 | 0.81846 | 4.755 |
| A | 128 / 64 | 均值 | 21.8421 | 0.80287 | 7.220 |
| B | 256 / 128 | 均值 | 23.3641 | 0.81671 | 5.297 |
| C | 128 / 64 | Hann | 21.5599 | 0.80785 | 4.755 |
| D | 256 / 128 | Hann | 23.3059 | 0.81775 | 4.748 |

此表来自已归档的同一台 Apple CPU 实验。Windows 上两模型的计时另见前表。Apple 整图 PSNR 为 23.6486，Windows 为 23.6491，平台、浮点运算与量化会产生小差异，消融参照使用同机结果。

![融合方式的质量权衡](results/presentation/fusion_tradeoff.png)

连接线表示固定网格只改变融合。B−A 提高 **1.5220 dB**，表明增加上下文对平均质量的作用较大。D−B 的 SSIM 提高 **0.00103**，跨边界梯度误差从 **5.297 降至 4.748**，PSNR 下降 **0.0582 dB**。128 块下 C−A 的 SSIM 在全部 15 张上提高，PSNR 在全部 15 张上下降。由此把“更平滑”与“更接近 GT 像素值”两种效果分别量化。

![固定111图的全景、同位置裁图和差图](results/m4/lol_eval15_v1/fixed-crop.png)

相同局部区域展示墙面和管道的块间亮度台阶。差图以整图输出为参照，按原归档放大四倍显示。图片的处理和裁图位置沿用正式实验记录。

| 同机资源对照 | 整图 | B 256 均值 | D 256 Hann |
| --- | ---: | ---: | ---: |
| 111.png 端到端中位数 | 12.34 s | 34.36 s | 41.84 s |
| 进程峰值 RSS | 2.77 GiB | 0.88 GiB | 0.91 GiB |

这组 Apple CPU 实测体现了时间与内存的交换。分块占用更低的进程峰值内存，运行更慢。组间测量分时进行，融合本身的加速需要更严格的同条件测试。

流式实现通过 8 个合成等价用例，在 600×400 实图上两种融合与堆叠输出一致。Windows 上将同一张 LOL 图和 GT 双三次放大到 2048×1365，54 块共用预测时，Hann 的 SSIM 从 0.82121 提高到 0.82659，跨边界梯度误差从 9.308 降至 2.234，PSNR 从 16.3274 降至 16.2530 dB。两种融合合计前向与累加用时 411.72 s，进程峰值 0.712 GiB。这项扩展验证资源与拼接行为，原生 UHD 数据效果仍待测量。

## 我们得到的结论与自己的思考

- **复现可信度来自协议和来源可核对**。完整划分、匹配权重、严格加载、哈希与逐图指标共同支持四个数据集表项按论文精度复现。
- **模型评价需要质量和代价同时展示**。Retinexformer 在当前 LOL-v1 / CPU 对照中平均质量较高、固定图较快。LLFormer 的高分辨率设计动机仍需原生 UHD 测试检验。
- **上下文不足影响分块质量**。扩大图块在当前四组中带来较大 PSNR 收益。平滑权重能够减弱相邻块预测不一致，跨块的全局信息仍需其他机制提供。
- **改进有明确权衡**。Hann 带来接缝和结构改善，同时损失部分像素保真。将所有改动归成“整体性能提升”会掩盖这些差异。
- **本组的创新贡献属于推理工程与实验分析**。贡献包括覆盖修复、归一化融合、流式实现和可追溯消融。Hann 及分块思想均有既有基础，其应用价值由本课题的实际对照支持。

## 用当前研究进展看局限与展望

截至 2026-12-01，我们把两篇 2023 年方法作为可验证基线。后续研究已经扩展到颜色与亮度解耦、无配对数据与生成式恢复等问题。HVI-CIDNet（CVPR 2025）研究颜色空间和颜色/强度解耦，LightenDiffusion（ECCV 2024）研究潜在 Retinex 分解与无监督扩散恢复。它们提示后续比较同时关注色偏、训练数据依赖、感知效果及推理成本。当前仓库尚无这些方法的同条件实测排名。来源 [HVI](https://openaccess.thecvf.com/content/CVPR2025/html/Yan_HVI_A_New_Color_Space_for_Low-light_Image_Enhancement_CVPR_2025_paper.html) · [LightenDiffusion](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6440_ECCV_2024_paper.php)。

| 后续问题 | 具体补充方式 | 得到什么后再形成结论 |
| --- | --- | --- |
| 原生高分辨率是否成立 | 匹配 UHD-LOL4K/8K 数据与官方权重，先一对冒烟再完整测试 | 原生尺寸的质量、接缝、时间和显存数据 |
| 平滑与像素精度能否兼顾 | 在训练开发划分选重叠率和窗口，冻结后评估测试集 | 固定网格的逐图收益、反例与重复资源测量 |
| 流式实现实际节省多少 | 同机、同输入、单一融合方式，堆叠和流式各独立进程重复测量 | 输出一致性与峰值开销的直接差值 |
| 新方法与真实场景是否更好 | 增加现代基线、无配对暗场及下游检测评价 | 统一协议下质量、感知与任务效果的证据 |
| 历史模块消融能否归因 | 确认旧 A1/A2 架构记录，或按修正开关重训 | 可核验配置、重复训练曲线和独立验证 |

本机目前只有 AMD 集显，可用磁盘约束已记录在实验报告。原生 UHD 全量评估和完整训练需要配套数据、磁盘与计算资源。既有证据覆盖预训练模型的指定基准复现及 LOL 分块实验。

## 阶段验收与答辩展示

| 阶段 | 已交付内容 | 答辩展示 |
| --- | --- | --- |
| M1 | 两模型独立环境、严格加载、单图与日志 | 说明代码、权重、数据如何固定 |
| M2 | 五图视觉对照及逐图观察 | 展示有效恢复和仍有问题的场景 |
| M3 | LOL-v1 两模型、LOL-v2 两划分、同机质量与资源 | 先讲原文吻合，再讲横向比较 |
| M4 | 四组消融、边界裁图、覆盖检查、流式与分辨率扩展 | 用固定网格的因果对照解释收益与代价 |

PR #15 已合并，原有 #1–#11 Issues 和 M1–M4 里程碑已关闭。验收范围见本页表格和实验报告。老师问题的逐项核查、建议汇报顺序及待补充内容保存在 `docs/DEFENSE_STORY.md`，图表从归档数据生成，命令为 `python scripts/render_research_story.py`。

## 复现环境与运行方式

原始 M1/M2 运行环境：Windows 11、Ryzen 5 5625U、Python 3.7.9、PyTorch 1.13.1+cpu、torchvision 0.14.1+cpu。两个模型使用独立环境；精确依赖保存在 `environments/`。

```powershell
git clone https://github.com/xiaosen-017/LowLight-Transformer-Lab.git
cd LowLight-Transformer-Lab
./scripts/setup_upstreams.ps1
py -3.7 -m venv .venvs/retinexformer
py -3.7 -m venv .venvs/llformer
& ./.venvs/retinexformer/Scripts/python.exe -m pip install --index-url https://pypi.org/simple -r environments/requirements_cpu_py37.txt
& ./.venvs/llformer/Scripts/python.exe -m pip install --index-url https://pypi.org/simple -r environments/requirements_cpu_py37.txt
```

将官方权重放入下列位置，文件大小与SHA-256由运行脚本自动核对：

| 模型 | 权重位置 |
| --- | --- |
| Retinexformer | `weights/retinexformer/LOL_v1.pth` |
| LLFormer | `weights/llformer/model_bestPSNR.pth` |

```powershell
# M1单图
./scripts/run_retinexformer.ps1
./scripts/run_llformer.ps1
# M2五图
./scripts/run_m2.ps1 -OutputDir runs/m2/reproduce
& ./.venvs/retinexformer/Scripts/python.exe scripts/validate_m2.py --run runs/m2/reproduce --output runs/m2/reproduce/validation.json
& ./.venvs/retinexformer/Scripts/python.exe scripts/render_m2.py --run runs/m2/reproduce --output runs/m2/reproduce/figures
```

已有环境和权重可通过参数直接引用。M2脚本提供 `-RetPython`、`-LLPython`、`-RetUpstream`、`-LLUpstream`、`-RetWeights`、`-LLWeights`；单图入口提供 `-PythonExe`、`-Upstream`、`-Weights`、`-InputPath`。新运行输出保存在 `runs/`，归档结果保存在 `results/`。

## 协作流程

1. 组员将GitHub用户名发给仓库所有者，接受Collaborator邀请。
2. 从最新main创建自己的功能/实验分支，完成修改并推送该分支。
3. 创建目标为main的Pull Request，写明改动、运行命令、实际结果和对应Issue。
4. 仓库所有者xiaosen-017审核，确认后使用Squash and merge合并，并删除已合并分支。

main使用PR审核规则，代码所有者为xiaosen-017。权重、完整数据集、环境与运行缓存按现有.gitignore保存在本地。

## 项目目录

```text
configs/        上游版本、官方权重、M2五图清单
scripts/        推理、指标评估、视觉对照和分块融合
patches/        LLFormer CPU与Windows兼容适配
environments/   两套依赖与环境记录
results/m1/     单图复现档案
results/m2/     十张增强图、五张对照图、总览和运行记录
results/m3/     LOL-v1、Retinexformer LOL-v2 与同机对照
results/m4/     LLFormer 分块消融、资源记录和流式扩展
logs/           原M1与M2推理日志
experiments/    视觉观察、定量评估和消融实验记录
docs/           详细报告、运行说明和实验设计
.github/        Issue与PR模板
```
