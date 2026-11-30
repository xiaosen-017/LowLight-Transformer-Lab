# 汇报图表与数据来源

三张图从已有的完整 CSV / JSON 生成，运行 `python scripts/render_research_story.py`。需要 Matplotlib，沿用已有 Python 绘图环境。可加 `--pdf-dir runs/presentation-qa` 生成本地 PDF。

- `paired_quality.png` 展示两模型统一口径的 15 个配对 PSNR 差值，保留全部样本。正值代表 Retinexformer 更高。源数据为两模型 `results/m3/lolv1_eval15_windows/*/metrics.csv`。
- `runtime.png` 展示同机固定图的一次预热后五次运行，每点为一次测量、竖线为中位数。源数据为各自 `benchmark.json`。测量重复反映运行波动，质量指标来自一套固定官方权重。
- `fusion_tradeoff.png` 展示同一台 Apple CPU 上完整 15 对图的四组均值及整图参照。连接线只连接相同网格的均值/Hann。测试样本的算术均值用于描述当前基准，训练随机性的误差条需要独立训练种子。边界误差另保存在 `fusion_summary.csv`。
- `source_manifest.json` 登记使用的归档文本在 CRLF 统一为 LF 后的 SHA-256。其余 CSV 保存图表对应的数值，原始实验记录继续保留在原目录。

图均采用单坐标区，完整保留 15 对质量数据和每模型五次时间重复。导出 PNG 便于 GitHub 阅读，PDF 使用可编辑 TrueType 字体。性能结论限定于对应硬件、样本、权重与指标协议。研究图的配对差值、重复时间和消融权衡分别回答不同问题。

图表核查采用 nature-figure 的数据完整性与渲染检查。三图均为单坐标区，面板对齐检查不适用。原始 15 对样本与每模型五次计时均保留，哈希清单可追溯。可选 PDF 的最小文字为 10–11 pt，三份 PDF 的文字尺寸和碰撞检查通过。PNG 已逐张查看，标签与数据未遮挡。静态检查的分辨率、物理宽度和 TIFF 提示按 GitHub/课堂展示用途解释，当前导出为 300 dpi PNG 与可选 PDF/SVG。
