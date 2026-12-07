the user，**Phase 1 已完成**。175 组独立运行覆盖全部实验，每组比较使用指定的 5 个种子。复核通过了 28 个必需文件、190 行逐种子记录和 280 个绘图缓存数组，数值结果中没有缺失值、NaN 或无穷值。Python 训练、评估与导出耗时 **16 分 44 秒**，峰值 PyTorch 训练显存预留 **92 MiB**。首次下载与 CUDA 安装另计，本次从开工到交付超过了 18 分钟。

| 实验 | 五种子结果 |
|---|---|
| **Benchmark A 公共多尺度热传导** | FMC-PINN 温度场相对 \(L_2\) 误差为 **24.36% ± 1.79%**，Vanilla-PINN 为 **100.89% ± 0.66%**，两者均值之比为 **4.14×**。 |
| **A/B 消融** | 移除 Hard-BC/IC 的影响最大。A 的误差由 **24.36%** 增至 **100.90%**，B 名义工况由 **0.753%** 增至 **5.98%**。 |
| **Benchmark B 四个留出工况** | FMC-PINN 为 **1.305% ± 0.076%**，Vanilla-PINN 为 **10.79% ± 1.41%**，Data-MLP 为 **18.11% ± 1.62%**。FMC-PINN 的平均 MAE、\(L_\infty\) 和 PDE 残差 RMS 分别为 **0.001238、0.007982、0.02094**。 |
| **连续扩散率反演** | 在 36 个传感器、2% 相对噪声下，FMC-PINN-Inv 的扩散率场误差为 **11.16% ± 2.16%**，Vanilla-PINN-Inv 为 **17.77% ± 3.91%**。同条件下，FMC-PINN-Inv 的温度场误差为 **1.60% ± 0.18%**。 |
| **标量反演** | 在 2% 噪声下，\(\hat\alpha_0=0.05736\pm0.00044\)，\(\hat\alpha_1=0.02666\pm0.00023\)。两项真值均为 0.05，四个噪声水平下都观察到 \(\alpha_0\) 高估、\(\alpha_1\) 低估。 |

**MATLAB 与加速比。** Benchmark B 的 R2025b 参考数据覆盖 16 个工况。三档网格的联合收敛阶为 **2.0012**，129 网格相对 257 网格的误差为 **\(4.52\times10^{-5}\)**。沙箱内 MATLAB 启动受阻，本轮使用了随后在共享目录生成并经复核的 R2025b 实跑产物。以返回完整终时刻网格为计时口径，FMC-PINN 相对 MATLAB 的单工况和 16 工况加速比分别为 **GPU 20.97×、58.74×**，**CPU 11.17×、8.04×**。本轮单工况加速与连续扩散率重建精度均与研究计划中的 **100×** 和 **2% 误差**目标有差距。 [MATLAB 计时与网格核验](../data/matlab_timing_and_grid_check.json)

- [Phase 1 完整报告](../results/codex_phase1_report.md)和[逐种子 CSV 与汇总表目录](../results)
- [统计汇总 JSON](../results/statistical_summary.json)，含 112 项配对比较、双侧配对 \(t\) 检验、精确 Wilcoxon 检验和 Holm 校正
- [Phase 2 绘图缓存](../results/plot_fields_cache.npz)，含预测场、参考场、逐点误差、损失曲线和扩散率图
- [Benchmark A 处理归档](../data/benchmark_A_multiscale.npz)、[Benchmark B MATLAB 数据](../data/benchmark_B_matlab.mat)和[Python/CUDA 环境记录](../results/env_info.json)。[PINNacle 原始论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8c63299fb2820ef41cb05e2ff11836f5-Abstract-Datasets_and_Benchmarks_Track.html)