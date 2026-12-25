# 中微子八重简并论文复现程序

论文复现之外的拓展内容位于子仓库 [extensions/](https://github.com/Nessie-peach/neutrino-eightfold-degeneracy-extensions)。

> **由于缺少实验数据，因此无法复现实验能谱、事件率、探测器响应、系统误差与 χ² 拟合。** 原文只给出概率层面的配置判据，未提供束流通量、截面、探测器响应与协方差输入；本次文献检索也未找到与原文 2002 年超级束配置对应的公开数据集（现有公开产物来自其他实验或为简化模拟配置）。

复现目标：V. Barger, D. Marfatia, K. Whisnant, *Breaking Eight-fold Degeneracies in Neutrino CP Violation, Mixing, and Mass Hierarchy*, Phys. Rev. D 65, 073023 (2002), [arXiv:hep-ph/0112119](https://arxiv.org/abs/hep-ph/0112119)。

## 复现结果与论文结果对照

本仓库按原文 Eq. (5) 的 PMNS 参数化与 Eqs. (9)–(16) 的常数密度解析公式复现论文结果，并以独立 3×3 厄米矩阵对角化作为数值参照。历史参数固定为相位系数 `1.27`、物质系数 `1.52×10⁻⁴`、`Δm²₂₁ = 5×10⁻⁵ eV²`、`|Δm²₃₁| = 3×10⁻³ eV²`、`sin²2θ₁₂ = 0.8`；各图的具体 `q = sin²2θ₁₃`、`θ₂₃` 与相位优先能量见下文图注。原文位置按 arXiv:hep-ph/0112119 PDF 页码标注。

| 对照项（原文位置） | 论文结果 / 原文说法 | 本仓库复现结果 | 对照结论 |
|---|---|---|---|
| 三类二重简并与最大重数（p.1 摘要、p.23 总结） | 存在 `(δ, θ₁₃)`、`sgn(Δm²₃₁)`、`(θ₂₃, π/2−θ₂₃)` 三个独立二重简并，最多形成八重简并；`sin²2θ₂₃ ≈ 1` 时降为四重 | 四分支（NO/IO × 上下八分圆）精确求根每支 ≤2 解；基准 B 得到 8 个不同精确解（2/支），最大残差 `1.214306×10⁻¹⁷`；58 点扫描最大 8 解、直方图 `{8:41, 6:9, 4:2, 2:6}`，最大残差 `2.767057×10⁻¹⁴`；八分圆合并扫描出现 4 解 | 一致 |
| 内禀 `(δ, θ₁₃)` 简并，原文 Fig. 2（p.9） | `Δ = π/2` 或 `π` 时轨道椭圆退化为线，简并化为 `(δ, π−δ)` 或 `(δ, 2π−δ)`；正文示例 `(q, δ) = (0.01, 0)` 与 `(0.00298, 1.48π)` 简并 | 复现 Fig. 2 三面板；本仓库解析反解得到 `q' = 0.00296732`、`δ' = 1.476507π`，与圆整印刷对残差 `5.46×10⁻⁶`（精确模型 `5.67×10⁻⁵`）；九面板曲线最大 `|解析−精确| = 1.838×10⁻⁴` | 一致（印刷参数经过圆整） |
| 质量排序 `sgn(Δm²₃₁)` 简并，原文 Fig. 3（p.11） | NO 与 IO 可给出相同 `(P(ν_μ→ν_e), P̄(ν̄_μ→ν̄_e))`；正文示例 Fig. 3a NO `(0.01, 0)` 与 IO `(0.0138, 4π/3)`，Fig. 3b 等 | 复现 Fig. 3 三面板；5 组带 `δ` 的印刷对与公式/精确解在圆整范围内一致（最大解析残差 `3.76×10⁻⁵`）；**但 Fig. 3a、3b 的印刷 IO 参数对与 Eqs. (15)–(16) 及精确对角化不一致**：残差分别为精确/解析 `7.42×10⁻⁴ / 7.15×10⁻⁴` 与 `5.27×10⁻³ / 5.33×10⁻³`；实际 IO 解析伙伴如 Fig. 3b 在 `δ ≈ 1.45π / 1.55π` 附近，不在印刷的 `π/2` | 简并机制与曲线形态一致；两处印刷数值对不一致，已如实定位、未调参 |
| 八分圆 `(θ₂₃, π/2−θ₂₃)` 简并，原文 Fig. 4（p.13） | `sin²2θ₂₃` 无法区分 `θ₂₃` 与 `π/2−θ₂₃` | 复现 Fig. 4 三面板；Fig. 4a 印刷配对残差精确/解析 `3.88×10⁻⁵ / 2.30×10⁻⁵`，与圆整标签一致；Fig. 4b/4c 原文未印伙伴 `δ`，最近伙伴残差为精确/解析 `5.51×10⁻⁶ / 1.42×10⁻⁵` 与 `2.63×10⁻⁵ / 4.40×10⁻⁵` | 一致 |
| 解析公式与数值解适用域（Appendix，p.26–27） | 常密度解析式与 PREM 数值积分在 `L ≲ 4000 km` 符合很好，`L ≳ 5000 km` 时明显失效 | PREM Fig. 11 型对照最大差 `5.17×10⁻⁴`（`L ≤ 4000 km`）、`1.07×10⁻³`（`4000–5000 km`）、`1.03×10⁻²`（`> 5000 km`）；24 点历史 Fig. 2 参数最大差 `1.264116×10⁻⁴`；原文二阶式在 `Eν ∈ [0.5,20] GeV`、`L ∈ [100,4000] km` 的 200×200 网格（Table IV 平均密度）最大差 `2.543×10⁻²`（50×50 为 `2.505×10⁻²`，11.93% 格点超 `5×10⁻⁴`），来源为 `αΔ ≈ 0.51` 处二阶截断 | 支持原文适用域判断，并补充全矩形定量诊断 |
| Table IV 平均密度与 PREM（p.28） | Table IV 给出各基线平均电子密度 `η = Y_e ρ`，供解析式使用 | PREM 弦平均与 Table IV 33 节点比值均值 `1.012093`，取统一有效 `Y_e = 0.494026` 后最大相对差 `2.52×10⁻⁴`；400 层与 1600 层概率最大差 `3.84×10⁻⁷`；1600 层与 DOP853 ODE 的 `P_μe` 最大差 `1.76×10⁻⁷`（3×3 概率矩阵 `1.93×10⁻⁷`） | 一致 |
| 本文补充：1–2 太阳–物质重求和全矩形验收（原文二阶式之外） | 原文仅给出二阶截断解析式，未包含此重求和项 | 对 1–2 太阳–物质子块精确对角化并保留完整一阶 `s₁₃` 耦合（规范 05；无 `s₁₃²` 修正），200×200 网格最大差 `3.516621×10⁻⁴`（固定四 δ）/ `3.669098×10⁻⁴`（连续 δ），`0/40000` 格点超 `5×10⁻⁴`；相对误差（`P_exact ≥ 10⁻³`）最大 `6.09% / 5.12%` | 通过（本仓库验收口径，非原文图） |
| 原文实验配置判据（p.1 摘要、p.13–17、p.19、p.23） | 超束实验基线至少约 1290–2000 km（如 Fermilab–Homestake 1290 km）、窄带束能量调在第一振荡极大（`Δ = π/2`），可解除除 `(θ₂₃, π/2−θ₂₃)` 与残留 `(δ, π−δ)` 外的简并；第二测量取 `Δ₂ = π` 可消去 `(δ, π−δ)`；`Δ = 3π/2` 无效 | 按原文 Eq. (30) 与 Table IV 平均密度复现 Fig. 5 阈值：`L = 1290 km` 得 `q_min = 0.00935`（`δm²₂₁ = 5×10⁻⁵`）/ `0.03738`（`10⁻⁴`），对应原文 `>0.01 / >0.04`；`L = 2600 km` 得 `0.00182 / 0.00726`，对应 `0.002 / 0.008`；`q = 0.01` 所需 `L_min = 1259 km / 2259 km`，支持原文 `1290 km` 仅勉强足够及 `10⁻⁴` 时需 `>2000 km`。`Δ = π/2` 的 Table II 能量 5/7 格与 Eq. (6) 符合到两位小数，`2100 / 2600 km` 两格比 Eq. (6) 高约 `0.5%`。Scenario A 第二测量 `Δ₂ = π` 对 `δ = π/4` 与 `3π/4` 的解析分离 `2.70×10⁻³`（精确 `2.79×10⁻³`），第一测量解析差 `1.7×10⁻¹⁸`（精确 `7.2×10⁻⁵`）。**原文内部数值不一致**：`Δ = 3π/2` 时 Eq. (30) 最小 `q_min = 0.242`（`5×10⁻⁵`，与原文约 `0.25` 一致），按 Fig. 5 缩放到 `δm²₂₁ = 10⁻⁴` 得 `0.967`，与 p.16 文字中的 `0.06` 不一致；p.16 的 `δm²₃₂` 按上下文应指 `δm²₂₁` | 判据、阈值与第二测量机制一致；两处原文内部数值不一致如实记录，未调参；仍为概率层面，未作事件率/`χ²` 或束谱拟合 |

### 原文 Fig. 2：内禀 `(δ, θ₁₃)` 简并

![复现原文 Fig. 2：内禀 (δ, θ13) 简并](figures/fig2.svg)

图 1：对应原文 Fig. 2（PDF 第 9 页）。`L = 1290 km`，`η = 1.5122409`；三面板分别为 (a) `Eν = 2.086 GeV`（`Δ = 3π/4`）、(b) `3.129 GeV`（`Δ = π/2`）、(c) `1.564 GeV`（`Δ = π`）；每面板两条曲线为 `q = 0.01` 与 `0.00298`。实线为独立 3×3 精确对角化，虚线为原文 Eqs. (9)–(16) 解析式；坐标平面为 `(P(ν_μ→ν_e), P̄(ν̄_μ→ν̄_e))`。

### 原文 Fig. 3：`sgn(Δm²₃₁)` 质量排序简并

![复现原文 Fig. 3：sgn(Δm²31) 简并](figures/fig3.svg)

图 2：对应原文 Fig. 3（PDF 第 11 页）。`L = 730 km`，`η = 1.2844`；三面板分别为 (a) `Eν = 3.541 GeV`（`Δ = π/4`，NO `q=0.01` 与 IO `q=0.0138`）、(b) `1.771 GeV`（`Δ = π/2`，NO `q=0.01` 与 IO `q=0.0106`）、(c) `0.885 GeV`（`Δ = π`，NO/IO 均 `q=0.01`）。曲线线型与坐标同图 1。Fig. 3a/3b 的印刷 IO 参数对并不是公式/精确解的真实交点，详见上表。

### 原文 Fig. 4：八分圆 `(θ₂₃, π/2−θ₂₃)` 简并

![复现原文 Fig. 4：(θ23, π/2−θ23) 八分圆简并](figures/fig4.svg)

图 3：对应原文 Fig. 4（PDF 第 13 页）。`L = 1290 km`，`η = 1.5122409`；三面板分别为 (a) `Eν = 2.086 GeV`（`Δ = 3π/4`）、(b) `3.129 GeV`（`Δ = π/2`）、(c) `1.564 GeV`（`Δ = π`）。低/高八分圆分别取印刷值 `sin θ₂₃ = 0.585 / 0.811`，对应 `sin²2θ₂₃ = 0.9`；三面板中高八分圆曲线分别取 `q = 0.00107 / 0.0055 / 0.013`，低八分圆取 `q = 0.01`。曲线线型与坐标同图 1。

### 原文 Fig. 5 与 Scenario A 第二测量判据

![复现原文 Fig. 5 阈值曲线与 Scenario A 第二测量](figures/fig5_configuration.svg)

图 4：左面板为原文 Fig. 5（PDF 第 15 页）的 Eq. (30) 阈值曲线复现，纵轴按原文缩放为 `(sin²2θ₁₃)(5×10⁻⁵ eV²/δm²₂₁)²`，实线 `Δ = π/2`、虚线 `Δ = 3π/2`，曲线上数字为对应的 `Eν`（GeV）；使用 Table IV 平均密度 `η(L)`、`|δm²₃₁| = 3×10⁻³ eV²`、`sin²2θ₁₂ = 0.8`、`sin²2θ₂₃ = 1`。右面板为 Scenario A 第二测量（`L = 1290 km`、`E₂ = 1.564 GeV` 即 `Δ₂ = π`、`q = 0.01`、NO、`θ₂₃ = π/4`）的解析与精确概率：解析式的 `sin δ` 项为零（`δ ↔ 2π−δ` 不变），`δ = π/4` 与 `π−δ = 3π/4` 被分开；实线/虚线为解析 `P(νμ→νe)` / `P(ν̄μ→ν̄e)`，点线为独立 3×3 精确对角化。

### 解析公式适用域与 1–2 重求和误差图

![规范 05 的 200×200 全矩形误差图](figures/resummation_residual_map.svg)

图 5：规范 05（1–2 太阳–物质重求和）在 `Eν ∈ [0.5,20] GeV`、`L ∈ [100,4000] km` 的 200×200 网格上的最大绝对概率误差分布；取所有通道、NO/IO、ν/ν̄ 与连续 `δ` 的最大值。最大误差 `3.669098×10⁻⁴`，超 `5×10⁻⁴` 格点 `0/40000`。图中颜色分箱与最坏点位置由 `numerical/validate_resummation.py` 生成。

## 快速开始

需要 Python 3（建议 3.10 及以上）、`numpy` 与 `scipy`。在仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh
```

`run_all.sh` 依次运行预检、匹配条件与极限检查、数值/PREM/Fig. 2–4/重求和验证/配置判据与 Fig. 5、简并反解与扫描，约 20–40 秒。等价的分步命令：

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
| `figures/fig2.svg`、`fig3.svg`、`fig4.svg` | README 展示的原文 Fig. 2–4 复现九面板图（由 `numerical/make_figures.py` 生成） |
| `figures/fig5_configuration.svg` | README 展示的 Fig. 5 阈值曲线与 Scenario A 第二测量图（由 `numerical/make_configuration_figure.py` 生成） |
| `figures/resummation_residual_map.svg` | README 展示的规范 05 全矩形误差图（由 `numerical/validate_resummation.py` 生成） |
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
| `numerical/validate_configuration.py` | 原文 Eq. (30)/Fig. 5 阈值、Table II 能量与 Scenario A 第二测量判据的复现（生成 `configuration_criteria.json` 与 `configuration_threshold_curves.csv`） |
| `numerical/make_configuration_figure.py` | 由 `configuration_criteria.json` 生成 Fig. 5 阈值曲线与第二测量 SVG |
| `numerical/run_lane2.py` | 数值 lane 一键入口（依次运行上述数值验证、配置判据与图生成模块并打印 `LANE2_SUMMARY`） |
| `scan/physics.py` | 简并反解使用的历史常数、解析公式、独立精确对角化与密度表 |
| `scan/inversion.py` | 四分支解析反解（SVD + 二次方程）、精确有界求根、多起点检验与去重 |
| `scan/panels.py` | Fig. 2–4 九面板目标/伙伴分支与曲线生成 |
| `scan/scans.py` | 五组参数扫描与解数统计 |
| `scan/run_all.py` | 简并反解/八解见证/扫描一键入口 |
| `run_all.sh` | 全仓库一键运行脚本 |
| `requirements.txt` | Python 依赖（`numpy`、`scipy`） |

## 方法要点

1. **物质中的有效哈密顿量与解析概率**：在味基取 `H = (1/2E)[U diag(0, Δm²₂₁, Δm²₃₁) U† + diag(A,0,0)]`，其中 `A = 1.52×10⁻⁴ η Eν`（`η = Y_e ρ`，单位按原文 Eq. (3)），解析概率采用原文 Eqs. (9)–(16) 的 `f, f̄, g` 形式，`g = sin(ÂΔ)/Â` 使用 `sinc` 形式处理可去奇点。
2. **精确数值参照**：对味基哈密顿量做独立 3×3 厄米对角化，`S = W diag(exp(−i 2×1.27 L/E λ)) W†`，`P(ν_μ→ν_e) = |S_{eμ}|²`；分层 PREM 传播为各层常密度传播矩阵的乘积。
3. **1–2 太阳–物质重求和（规范 05）**：对 1–2 子块精确对角化（`Δ_λ = √[(Â_eff − α cos2θ₁₂)² + α² sin²2θ₁₂]` 等），保留完整一阶 `s₁₃` 耦合（含 `O(α s₁₃)` 项与终态相位 `J± = exp(−i(λ±+h)Δ) 2Δ sinc((λ±−h)Δ/π)`），不加 `s₁₃²` 对角/二阶振幅修正。
4. **简并反解与扫描**：固定分支 `(ordering, θ₂₃)` 后，Eqs. (9)–(16) 对 `(z,u,v) = (x², x cosδ, x sinδ)` 为线性方程组；SVD 参数化后代入 `u²+v²=z` 得二次方程，最多两个解析根；再用独立精确对角化目标做有界 `least_squares` + 无约束 `hybr` 求根，并以多起点网格检查补漏，按 `|Δq| ≤ 10⁻⁶` 且圆周角距 `≤ 10⁻⁶` 去重。
5. **实验配置判据（概率层面）**：按原文 Eq. (30) `x > 2 y g/(f − f̄)`（`Δ = (n−1/2)π`）与 Table IV 平均密度计算 `sgn(δm²₃₁)` 不重叠阈值，复现 Fig. 5；按 Eq. (6) 计算 `Δ = π/2` 的束流能量并比对 Table II；在 Scenario A 第二测量取 `Δ₂ = π`，此时解析概率的 `sin δ` 项消失、只剩 `cos δ` 项，从而把 `(δ, π−δ)` 分开，并与独立 3×3 精确对角化对照。

## 输出文件

运行后会在以下位置生成结果（不纳入版本控制）：

- `numerical/results/grid_validation.json`、`grid_error_by_channel_delta.csv`、`grid_error_summary.csv`：原文公式与精确对角化的 50×50 误差及加密检查；
- `numerical/results/validity_domain.json`、`validity_map_200x200.csv`：200×200 密集误差与适用范围；
- `numerical/results/prem_validation.json`、`prem_fig11_curves.csv`、`prem_fig15_profiles.csv`：PREM 校准、层数收敛与 ODE 对照；
- `numerical/results/fig2_4_reproduction.json`、`fig2_4_curves.csv`、`figures/fig2.svg`、`fig3.svg`、`fig4.svg`：Fig. 2–4 九面板复现；
- `numerical/results/resummation_validation.json`、`resummation_error_summary.csv`、`resummation_error_by_channel_delta.csv`、`resummation_residual_map_200x200.csv`、`figures/resummation_residual_map.svg`：规范 05 全矩形误差与极限检查；
- `numerical/results/configuration_criteria.json`、`configuration_threshold_curves.csv`：Eq. (30)/Fig. 5 阈值、Table II 能量、Scenario A 第二测量判据与 `figures/fig5_configuration.svg`；
- `scan/results/summary.json`、`eightfold_witness.json/.md`、`degeneracy_pairs.json/.md`、`scan_statistics.json/.md`、`degeneracy_curves.csv`：三类简并九面板、八解见证与参数扫描。

## 适用范围与限制

- 复现目标使用原文历史参数与 Table IV 平均密度，不包含现代全球拟合先验、事件率或实验 `χ²` 拟合。
- 原文二阶公式在完整矩形的低能长基线端存在 `αΔ ≈ 0.5` 的截断误差；程序同时给出域内误差图与规范 05 重求和的对比，规范 05 未包含 `s₁₃²` 二阶修正。
- 常密度与 PREM 分层差异单独报告；主验收的 `5×10⁻⁴` 针对 Table IV 平均密度网格，不将常数密度近似外推到 `L ≳ 4000–5000 km` 的 PREM 结果。
- 简并扫描限定在原文历史小角域 `0 < q < 0.1` 与项目声明的 `L/E`、密度参数；精确求根采用解析种子加多起点网格检验，结果为该声明域内的数值结果。
- 实验配置判据在原文的概率层面复现：Eq. (30) 基于常数密度近似解析式与 Table IV 平均密度，`Δ₂ = π` 检验使用解析公式与独立 3×3 精确对角化，样本验证取 `L = 1290 km`、`q = 0.01`、`θ₂₃ = π/4`；不包含实验能谱、事件率、探测器响应、系统误差或 `χ²` 拟合，也未超出原文进行基线优化。`(θ₂₃, π/2−θ₂₃)` 残留歧义沿用原文 Fig. 4 的复现与 `νe→ντ` 的定性讨论，未模拟 neutrino factory。

## 数据与文献

- PREM 密度表 `numerical/data/prem_obspy_92fd028.nd` 取自 ObsPy 仓库固定提交 `92fd0283a2a4af909d072afc774d45663187ed0c` 的 `obspy/taup/data/prem.nd`，SHA-256 `efd8960973133957f14fad0f98e993e0e9236b045d20dda6be61e4bb73917f45`；弦几何与电子分数约定见 `numerical/prem_model.py`。文献：A. M. Dziewonski and D. L. Anderson, *Preliminary reference Earth model*, Phys. Earth Planet. Inter. 25 (1981) 297–356。
- V. Barger, D. Marfatia, K. Whisnant, *Breaking Eight-fold Degeneracies in Neutrino CP Violation, Mixing, and Mass Hierarchy*, Phys. Rev. D 65, 073023 (2002), arXiv:hep-ph/0112119.
