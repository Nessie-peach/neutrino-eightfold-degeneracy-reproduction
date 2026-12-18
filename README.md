# 中微子八重简并论文复现程序

Barger–Marfatia–Whisnant (2002), *Breaking Eight-fold Degeneracies in Neutrino CP Violation, Mixing, and Mass Hierarchy*, Phys. Rev. D 65, 073023, [arXiv:hep-ph/0112119](https://arxiv.org/abs/hep-ph/0112119) 的复现程序。

仓库只包含该论文对应的计算程序、PREM 密度表与运行说明。程序使用原文历史常数，从三味中微子振荡的 PMNS 混合与物质哈密顿量出发，实现：

- 原文 Eq. (5) 的 PMNS 参数化与 Eqs. (9)–(16) 的常数密度解析概率（NO/IO、ν/ν̄）；
- 独立 3×3 厄米矩阵对角化与分层常密度传播（精确数值参照）；
- Table IV 电子密度插值与 PREM 分层密度传播（含弦平均校准与层数收敛）；
- 原文 Fig. 2–4 三类二重简并九面板曲线与匹配对检查；
- 四分支（NO/IO × 上下八分圆）解析反解、精确求根、周期去重与八重简并见证、参数扫描；
- 原文二阶公式在低能长基线端的适用域分析，以及为达到全矩形 `|ΔP| ≤ 5×10⁻⁴` 验收而采用的 1–2 太阳–物质重求和（定稿规范 05，保持完整一阶 `s13` 耦合，未加入 `s13²` 二阶修正）。

## 快速开始

需要 Python 3（建议 3.10 及以上）、`numpy` 与 `scipy`。在仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh
```

`run_all.sh` 依次运行预检、匹配条件与极限检查、数值/PREM/Fig. 2–4/重求和验证、简并反解与扫描，约 20–30 秒。等价的分步命令：

```bash
python prechecks/check_classical_inputs.py
python prechecks/check_eightfold_scope.py
python prechecks/verify_matching_conditions.py
python prechecks/verify_resummed_limits.py
python numerical/run_lane2.py
python scan/run_all.py
```

运行结果写入 `numerical/results/` 与 `scan/results/`（测试输出未纳入版本控制）。数值部分只依赖 `numpy` 与 `scipy`。

也可以使用 `uv`：

```bash
uv run --isolated --no-project --with numpy --with scipy bash run_all.sh
```

## 仓库结构

| 路径 | 内容 |
|---|---|
| `prechecks/check_classical_inputs.py` | 原文 Fig. 2 的 24 点历史参数/相位核对（生成 `prechecks/classical_input_precheck.json`） |
| `prechecks/check_eightfold_scope.py` | 四分支八解见证预检（生成 `prechecks/eightfold_scope_precheck.json`） |
| `prechecks/verify_matching_conditions.py` | 原文 Eqs. (20)–(27) 三类简并匹配条件的解析验证 |
| `prechecks/verify_resummed_limits.py` | 1–2 重求和公式的极限与数值自洽检查 |
| `numerical/bmv_core.py` | PMNS 矩阵、原文 Eqs. (9)–(16) 解析概率、独立 3×3 精确对角化、分层传播、Table IV 密度插值 |
| `numerical/solar_resummation.py` | 定稿规范 05 的 1–2 太阳–物质子块精确对角化与完整一阶 `s13` 耦合 |
| `numerical/prem_model.py`、`numerical/data/prem_obspy_92fd028.nd` | PREM 密度表解析、弦几何、分层平均与电子密度 |
| `numerical/validate_grid.py` | 原文公式与独立对角化的网格误差、适用域与 PREM 交叉检查 |
| `numerical/analyze_validity.py` | 200×200 密集网格、最坏点 `expm`/ODE 独立核对、误差边界 |
| `numerical/run_prem_validation.py` | Table IV 弦平均校准、PREM 层数收敛、RK45 ODE 对照、Fig. 11/15 型扫描 |
| `numerical/make_figures.py` | 原文 Fig. 2–4 九面板曲线复现与 SVG/CSV 输出 |
| `numerical/validate_resummation.py` | 规范 05 在 200×200 全网格与 30/50/80 网格上的绝对/相对误差、极限检查与残差图 |
| `numerical/run_lane2.py` | 数值 lane 一键入口（依次运行上述五个验证模块并打印 `LANE2_SUMMARY`） |
| `scan/physics.py` | 简并反解使用的历史常数、解析公式、独立精确对角化与密度表 |
| `scan/inversion.py` | 四分支解析反解（SVD + 二次方程）、精确有界求根、多起点检验与去重 |
| `scan/panels.py` | Fig. 2–4 九面板目标/伙伴分支与曲线生成 |
| `scan/scans.py` | 五组参数扫描与解数统计 |
| `scan/run_all.py` | 简并反解/八解见证/扫描一键入口 |
| `run_all.sh` | 全仓库一键运行脚本 |
| `requirements.txt` | Python 依赖（`numpy`、`scipy`） |

## 复现结果摘要

### 1. 原文公式与精确对角化

历史常数固定为：相位系数 `1.27`，物质系数 `1.52×10⁻⁴`，`Δm²₂₁ = 5×10⁻⁵ eV²`，`|Δm²₃₁| = 3×10⁻³ eV²`，`sin²2θ₁₂ = 0.8`，基准 `q = sin²2θ₁₃ = 0.01`、`θ₂₃ = π/4`、`δ ∈ {0, π/2, π, 3π/2}`，覆盖 NO/IO 与 ν/ν̄。正文采用原文 Eq. (5) 的 PMNS 参数化；反中微子用 `U → U*` 与物质势反号，IO 取带符号的 `Δm²₃₁ = −3×10⁻³ eV²`。

- 24 点历史 Fig. 2 参数核对：最大绝对概率差 `1.264116×10⁻⁴`。
- 原文二阶公式 Eqs. (9)–(16) 在全矩形 `Eν ∈ [0.5, 20] GeV`、`L ∈ [100, 4000] km`（200×200 网格，Table IV 平均密度）上的最大差为 `2.54×10⁻²`（固定四 δ）/ `2.62×10⁻²`（连续 δ），来源是低能长基线端 `αΔ ≈ 0.51` 处的二阶截断误差；该失败作为历史对照如实保留。
- 1–2 太阳–物质重求和（定稿规范 05）在同一 200×200 全矩形上的最大绝对概率差为 `3.516621×10⁻⁴`（固定四 δ）/ `3.669098×10⁻⁴`（连续 δ），`0/40000` 格点超过 `5×10⁻⁴`；50×50 最大 `3.5071527×10⁻⁴`（固定 δ）/ `3.6667871×10⁻⁴`（连续 δ）；30/50/80 网格加密最大 `3.509/3.507/3.508 × 10⁻⁴`。相对误差（`P_exact ≥ 10⁻³`）最大 `6.093%`（固定 δ）/ `5.119%`（连续 δ），`P_exact ≥ 10⁻²` 时为 `2.662%` / `2.443%`。
- PREM 分层校准：33 个基线节点上 PREM 弦平均与 Table IV 的比值均值 `1.012092777`，有效 `Y_e = 0.494025855`，校准后最大相对差 `2.5168×10⁻⁴`；400 层与 1600 层最大概率差 `3.84×10⁻⁷`，1600 层与 DOP853 ODE 的 `P_μe` 最大差 `1.76×10⁻⁷`（3×3 概率矩阵最大差 `1.93×10⁻⁷`）。Fig. 11 型（`Eν=5 GeV`）解析对 PREM 分层最大差：`L ≤ 4000 km` 为 `5.17×10⁻⁴`，`4000–5000 km` 为 `1.07×10⁻³`，`> 5000 km` 为 `1.03×10⁻²`，与原文附录关于常数密度近似在 `L ≳ 4000–5000 km` 退化的说明一致。

### 2. 三类二重简并与八重简并

- 九面板（原文 Fig. 2–4，对应 `(δ, θ₁₃)` 内禀简并、`sgn(Δm²₃₁)` 质量排序简并、`(θ₂₃, π/2−θ₂₃)` 八分圆简并）：选中精确根最大残差 `3.129658×10⁻¹⁴`，曲线最大 `|解析−精确|` 约为 `1.838×10⁻⁴`。
- 四分支八解见证（`L=300 km, E=1 GeV, η=1.2844, sin²2θ₂₃=0.9, q=0.01, δ=0`）：NO_lower / NO_upper / IO_lower / IO_upper 每支 2 解、共 8 个不同精确解，最大精确残差 `1.214306×10⁻¹⁷`；同支最小分离远大于去重阈值。第二能量 `E₂=0.7 GeV` 下，随残差阈值 `10⁻¹⁰/10⁻⁸/10⁻⁶/10⁻⁴/10⁻³/10⁻²` 的存活候选数为 `1/1/1/2/4/8`。
- 58 点参数扫描：全局最多 8 个不同物理解，直方图 `{8:41, 6:9, 4:2, 2:6}`，最大精确残差 `2.767057×10⁻¹⁴`；无分支超过 2 解。
- 原文 Fig. 3a 与 Fig. 3b 的印刷 IO 参数对与 Eqs. (15)–(16) 及精确对角化不一致（精确残差 `7.42×10⁻⁴` 与 `5.27×10⁻³`），程序如实记录，未调参强行匹配；其余带 `δ` 的印刷对在圆整范围内一致（最大解析残差 `3.76×10⁻⁵`）。

## 方法要点

1. **物质中的有效哈密顿量与解析概率**：在味基取 `H = (1/2E)[U diag(0, Δm²₂₁, Δm²₃₁) U† + diag(A,0,0)]`，其中 `A = 1.52×10⁻⁴ η Eν`（`η = Y_e ρ`，单位按原文 Eq. (3)），解析概率采用原文 Eqs. (9)–(16) 的 `f, f̄, g` 形式，`g = sin(ÂΔ)/Â` 使用 `sinc` 形式处理可去奇点。
2. **精确数值参照**：对味基哈密顿量做独立 3×3 厄米对角化，`S = W diag(exp(−i 2×1.27 L/E λ)) W†`，`P(ν_μ→ν_e) = |S_{eμ}|²`；分层 PREM 传播为各层常密度传播矩阵的乘积。
3. **1–2 太阳–物质重求和（规范 05）**：对 1–2 子块精确对角化（`Δ_λ = √[(Â_eff − α cos2θ₁₂)² + α² sin²2θ₁₂]` 等），保留完整一阶 `s₁₃` 耦合（含 `O(α s₁₃)` 项与终态相位 `J± = exp(−i(λ±+h)Δ) 2Δ sinc((λ±−h)Δ/π)`），不加 `s₁₃²` 对角/二阶振幅修正。
4. **简并反解与扫描**：固定分支 `(ordering, θ₂₃)` 后，Eqs. (9)–(16) 对 `(z,u,v) = (x², x cosδ, x sinδ)` 为线性方程组；SVD 参数化后代入 `u²+v²=z` 得二次方程，最多两个解析根；再用独立精确对角化目标做有界 `least_squares` + 无约束 `hybr` 求根，并以多起点网格检查补漏，按 `|Δq| ≤ 10⁻⁶` 且圆周角距 `≤ 10⁻⁶` 去重。

## 输出文件

运行后会在以下位置生成结果（不纳入版本控制）：

- `numerical/results/grid_validation.json`、`grid_error_by_channel_delta.csv`、`grid_error_summary.csv`：原文公式与精确对角化的 50×50 误差及加密检查；
- `numerical/results/validity_domain.json`、`validity_map_200x200.csv`：200×200 密集误差与适用范围；
- `numerical/results/prem_validation.json`、`prem_fig11_curves.csv`、`prem_fig15_profiles.csv`：PREM 校准、层数收敛与 ODE 对照；
- `numerical/results/fig2_4_reproduction.json`、`fig2_4_curves.csv`、`figures/fig2.svg`、`fig3.svg`、`fig4.svg`：Fig. 2–4 九面板复现；
- `numerical/results/resummation_validation.json`、`resummation_error_summary.csv`、`resummation_error_by_channel_delta.csv`、`resummation_residual_map_200x200.csv`、`figures/resummation_residual_map.svg`：规范 05 全矩形误差与极限检查；
- `scan/results/summary.json`、`eightfold_witness.json/.md`、`degeneracy_pairs.json/.md`、`scan_statistics.json/.md`、`degeneracy_curves.csv`：三类简并九面板、八解见证与参数扫描。

## 适用范围与限制

- 复现目标使用原文历史参数与 Table IV 平均密度，不包含现代全球拟合先验、事件率或实验 `χ²` 拟合。
- 原文二阶公式在完整矩形的低能长基线端存在 `αΔ ≈ 0.5` 的截断误差；程序同时给出域内误差图与规范 05 重求和的对比，规范 05 未包含 `s₁₃²` 二阶修正。
- 常密度与 PREM 分层差异单独报告；主验收集中的 `5×10⁻⁴` 针对 Table IV 平均密度网格，不将常数密度近似外推到 `L ≳ 4000–5000 km` 的 PREM 结果。
- 简并扫描限定在原文历史小角域 `0 < q < 0.1` 与项目声明的 `L/E`、密度参数；精确求根采用解析种子加多起点网格检验，结果为该声明域内的数值结果。

## 数据与文献

- PREM 密度表 `numerical/data/prem_obspy_92fd028.nd` 取自 ObsPy 仓库固定提交 `92fd0283a2a4af909d072afc774d45663187ed0c` 的 `obspy/taup/data/prem.nd`，SHA-256 `efd8960973133957f14fad0f98e993e0e9236b045d20dda6be61e4bb73917f45`；弦几何与电子分数约定见 `numerical/prem_model.py`。文献：A. M. Dziewonski and D. L. Anderson, *Preliminary reference Earth model*, Phys. Earth Planet. Inter. 25 (1981) 297–356.
- V. Barger, D. Marfatia, K. Whisnant, *Breaking Eight-fold Degeneracies in Neutrino CP Violation, Mixing, and Mass Hierarchy*, Phys. Rev. D 65, 073023 (2002), arXiv:hep-ph/0112119.
