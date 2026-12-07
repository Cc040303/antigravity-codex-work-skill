the user，Phase 2 已导出六张 **7.16 英寸双栏图**，并核验了 Phase 1 的 **175 份独立运行、190 行逐种子记录和 112 项配对统计**。六组 CSV 与统计 JSON 均与原始归档一致。反演数据覆盖两组固定条件扫描，即 36 个传感器下改变噪声，以及 2% 噪声下改变传感器数量。

| 图件 | PDF | 600 DPI PNG | 可编辑 SVG |
|---|---|---|---|
| 图 1　物理场景与网络架构 | [PDF](../figures/fig1_framework.pdf) | [PNG](../figures/fig1_framework.png) | [SVG](../figures/fig1_framework.svg) |
| 图 2　多尺度热传导基准 | [PDF](../figures/fig2_multiscale_benchmark.pdf) | [PNG](../figures/fig2_multiscale_benchmark.png) | [SVG](../figures/fig2_multiscale_benchmark.svg) |
| 图 3　消融、时间误差与空间频谱 | [PDF](../figures/fig3_ablation_mechanisms.pdf) | [PNG](../figures/fig3_ablation_mechanisms.png) | [SVG](../figures/fig3_ablation_mechanisms.svg) |
| 图 4　参数代理模型与精度–延迟 | [PDF](../figures/fig4_parametric_surrogate.pdf) | [PNG](../figures/fig4_parametric_surrogate.png) | [SVG](../figures/fig4_parametric_surrogate.svg) |
| 图 5　连续扩散率场反演 | [PDF](../figures/fig5_inverse_field.pdf) | [PNG](../figures/fig5_inverse_field.png) | [SVG](../figures/fig5_inverse_field.svg) |
| 图 6　噪声、传感器数量与标量反演 | [PDF](../figures/fig6_inverse_robustness.pdf) | [PNG](../figures/fig6_inverse_robustness.png) | [SVG](../figures/fig6_inverse_robustness.svg) |

**六张图均通过 1.5 pt 对齐门槛、PDF 字形检查和严格碰撞审计，并完成逐面板目视复核。** 最小 PDF 字形为 **6 pt**，碰撞审计为 **0 失败、0 警告**。静态检查有两项提示，分别涉及交付格式采用 PNG 以及脚本共用宽度常量，实际导出宽度已测量核对。[完整 QA 报告](../results/figure_qa_report.md) · [绘图脚本](../src/plot_figures.py) · [16 份源数据 CSV](../figures/source_data)

有三处归档限制影响了图件的呈现：

- **图 2c** 使用实际记录的训练目标，最终 `Rel-L₂(u)` 另存为 CSV。Phase 1 缺少逐迭代预测，无法恢复相对误差收敛曲线。[最终相对误差](../figures/source_data/fig2_final_relative_errors.csv)
- **图 4b** 保留了 MATLAB 和神经代理各自的误差与计时口径。由于两者的误差范围和返回结果不同，图中省略了共同 Pareto 前沿。基于 Phase 1 的名义工况计时，单工况加速为 **GPU 20.97×、CPU 11.17×**。[MATLAB 计时与网格核验](../data/matlab_timing_and_grid_check.json)
- **图 6c** 使用四档噪声下的标量终值，归档缺少系数迭代轨迹。结果显示 α₀ 持续高估、α₁ 持续低估。连续扩散率反演在 36 个传感器、2% 噪声下的误差为 **11.16% ± 2.16%**，64 个传感器下有两个种子的误差偏高，图中保留了全部种子点。[统计汇总](../results/statistical_summary.json)

图 1a 由 Codex 原生生图生成，已确认 **6×6 探针阵列**，图内无嵌入文字或标识。原图和提示词已归档。IEEE 通用政策要求在致谢中披露 AI 生成内容，具体 Transactions 期刊对该插画的适用性尚未核验。[生图原件](../figures/fig1_ai_spreader_concept.png) · [生成溯源](../figures/fig1_ai_provenance.json) · [IEEE AI 披露政策](https://journals.ieeeauthorcenter.ieee.org/become-an-ieee-journal-author/publishing-ethics/guidelines-and-policies/submission-and-peer-review-policies/)