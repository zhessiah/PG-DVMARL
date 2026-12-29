# PG-DVMARL：面向 IEEE TSG 的分布式配电网安全多智能体强化学习完整方案与代码编写规范

> **方法全称**：非对称物理引导分布可行域多智能体强化学习（Physics-Guided Distributional Viability MARL, **PG-DVMARL**）  
> **目标期刊**：IEEE Transactions on Smart Grid (TSG)  
> **核心定位**：彻底剥离机器人导向的 DGPPO/GCBF 基因，从分布式配电网“**空间瞬时代数耦合 + 时间跨期动态耦合**”的第一性原理出发，构建原生去中心化安全协同控制框架；并将原版 DGPPO（ICLR 2025）、单步物理安全层及拉格朗日 MARL 作为核心对比基线。

---

## 一、完整数学建模规范（对应论文 Section II）

### 1.1 三相不平衡网络与离散控制时序

考虑三相不平衡主动配电网 $\mathcal{G}_t = (\mathcal{V}, \mathcal{E}_t)$，包含平衡母线 $0$、可控 DER 节点集合 $\mathcal{V}_{\text{act}}$（节点数 $N_{\text{act}}$）以及关键监控集合 $\mathcal{V}_{\text{mon}}$（涵盖可控节点、关键末端电压监控节点、重载支路受端节点及首端配变虚拟监控节点 $0_{\text{tr}}$，总计 $N_{\text{mon}}$ 个监控实体）。定义联合节点集 $\mathcal{U} = \mathcal{V}_{\text{act}} \cup \mathcal{V}_{\text{mon}}$（计 $N_U$ 个实体）。每个节点 $i$ 的有效相集合记为 $\Phi_i \subseteq \{a, b, c\}$。

慢时间尺度离散设备（OLTC 分接头、并联电容器组 CB）按现实配网规程运行于本地 AVR 死区控制，作为环境的非线性外部动态。

**标准 1-Solve 离散控制时序（步长 $\Delta t = 15\text{ min}$，日周期 $H = 96$ 步）**：
1. 在时段 $t$ 初，智能体观测上一时段末的稳态量测电压 $v_{t-1}$、当前本地光伏可用出力 $P_{i,t}^{\text{av}}$、本地负荷 $(P_{i,t}^L, Q_{i,t}^L)$、当前储能荷电状态 $\text{SoC}_{i,t}$ 与配变顶层油温 $\theta_{\text{oil},t}$；
2. 各可控智能体并行输出标准化策略动作 $a_{i,\pi,t} \in [-1, 1]^2$，经本地 2D 解析护盾映射为物理可执行功率 $(P_{i,t}, Q_{i,t})$；
3. 将全部节点净注入输入 OpenDSS 求解一次精确三相不平衡交流潮流，更新节点电压 $v_t$、支路电流 $I_{ij,t}$、全网有功网损 $P_{\text{loss},t}$ 以及跨期状态 $\text{SoC}_{i,t+1}$、$\theta_{\text{oil},t+1}$。

### 1.2 异构 DER 动作映射与状态依赖可行集 $\mathcal{A}_i(s_t)$

所有智能体统一采用 2 维标准化输出 $a_i = (\tilde{a}_{i,P}, \tilde{a}_{i,Q}) \in [-1, 1]^2$，按设备类型确定性映射至真实物理可行集 $\mathcal{A}_i(s_t)$：

* **纯光伏节点（PV-only）**：
  $$P_{i,t}^{\text{pv}} = \frac{1 + \tilde{a}_{i,P}}{2} P_{i,t}^{\text{av}}, \qquad Q_{i,t}^{\max}(P_{i,t}^{\text{pv}}) = \sqrt{\max\big(0, \; S_{i,\max}^2 - (P_{i,t}^{\text{pv}})^2\big)}, \qquad Q_{i,t} = \tilde{a}_{i,Q} Q_{i,t}^{\max}$$
* **储能节点（BESS）或光储一体节点（PV+BESS）**：
  结合当前荷电状态与充放电效率 $\eta_i^{\text{ch}}, \eta_i^{\text{dis}}$，计算当前步储能物理允许功率区间 $[P_{i,t}^{\text{bess,min}}, P_{i,t}^{\text{bess,max}}]$（充电为负、放电为正）：
  $$P_{i,t}^{\text{bess,min}} = -\min\!\left(P_{i,\text{rat}}^{\text{ch}}, \; \frac{(\text{SoC}_{\max} - \text{SoC}_{i,t}) E_{i,\text{cap}}}{\eta_i^{\text{ch}} \Delta t}\right), \qquad P_{i,t}^{\text{bess,max}} = \min\!\left(P_{i,\text{rat}}^{\text{dis}}, \; \frac{(\text{SoC}_{i,t} - \text{SoC}_{\min}) \eta_i^{\text{dis}} E_{i,\text{cap}}}{\Delta t}\right)$$
  $\tilde{a}_{i,P}$ 线性映射至 $[P_{i,t}^{\text{bess,min}}, P_{i,t}^{\text{bess,max}}]$（光储共逆变器时，净有功 $P_{i,t} = P_{i,t}^{\text{pv}} + P_{i,t}^{\text{bess}}$ 受逆变器视在功率圆 $P_{i,t}^2 + Q_{i,t}^2 \le S_{i,\max}^2$ 约束）；$\tilde{a}_{i,Q}$ 映射至对应可用无功圆区间。
* **单相与三相接入**：单相 DER 全额注入其所属相 $\phi_i$；三相 DER 默认对称按 $(P_{i,t}/3, Q_{i,t}/3)$ 注入三相。

### 1.3 跨期状态动力学

* **分布式储能荷电状态（BESS SoC）**：
  $$\text{SoC}_{i,t+1} = \text{SoC}_{i,t} - \frac{\Delta t}{E_{i,\text{cap}}}\left(\frac{\max(P_{i,t}^{\text{bess}}, 0)}{\eta_i^{\text{dis}}} + \eta_i^{\text{ch}}\min(P_{i,t}^{\text{bess}}, 0)\right)$$
* **配变热点温升热惯性（IEEE Std C57.91，推荐以 $\Delta t_{\text{sub}} = 1\text{ min}$ 做 15 次子步积分防数值失稳）**：
  $$\theta_{\text{oil},t+1} = \theta_{\text{oil},t} + \frac{\Delta t}{\tau_{\text{oil}}}\left[\Delta\theta_{\text{to,R}}\left(\frac{K_t^2 R_{\text{tr}} + 1}{R_{\text{tr}} + 1}\right)^n + \theta_{\text{amb},t} - \theta_{\text{oil},t}\right], \qquad \theta_{\text{hs},t} = \theta_{\text{oil},t} + \Delta\theta_{\text{hs,R}} K_t^{2m}$$
  其中 $K_t = S_{\text{tr},t}/S_{\text{tr,R}}$ 为配变负载率。典型 ONAN 油浸配变参数：$\tau_{\text{oil}} = 120\text{ min}$，$R_{\text{tr}} = 5.0$，$n = 0.8$，$m = 0.8$，$\Delta\theta_{\text{to,R}} = 55^\circ\text{C}$，$\Delta\theta_{\text{hs,R}} = 23^\circ\text{C}$，安全上限 $\theta_{\max} = 110^\circ\text{C}$，额定安全中心 $\theta_{\text{nom}} = 65^\circ\text{C}$。

### 1.4 全维度无量纲瞬时危险函数 $h_j(s_t, a_t)$

将量纲迥异的物理约束统一无量纲化至**“安全边界处严格为 $0$，理想额定点为 $-1$，越限为正”**：

1. **节点相电压指标**（$[V_{\min}, V_{\max}] = [0.95, 1.05]\text{ p.u.}$，$\Delta V_{\text{ref}} = 0.05\text{ p.u.}$）：
   $$h_{j,t}^V = \max_{\phi \in \Phi_j} \frac{|v_{j,t}^\phi - 1.0| - 0.05}{0.05}$$
2. **三相电压不平衡度指标**（仅对三相节点 $|\Phi_j|=3$ 计算，非三相节点置 $-\infty$；$\text{VUF}_{\max} = 2\%$）：
   $$V_{1,j} = \frac{1}{3}(V_j^a + \alpha V_j^b + \alpha^2 V_j^c), \quad V_{2,j} = \frac{1}{3}(V_j^a + \alpha^2 V_j^b + \alpha V_j^c), \quad \text{VUF}_{j,t} = \frac{|V_{2,j}|}{|V_{1,j}|}, \quad h_{j,t}^{\text{VUF}} = \frac{\text{VUF}_{j,t} - 0.02}{0.02}$$
   其中 $\alpha = e^{j 2\pi/3}$。
3. **关联支路热稳定指标**（每条受监控重载支路 $(u, j)$ 的电流越限归属至其受端节点 $j$）：
   $$h_{j,t}^I = \max_{e \in \mathcal{E}_{\text{in}}(j)} \max_{\phi \in \Phi_e} \frac{|I_{e,t}^\phi| - I_{e,\max}}{I_{e,\max}}$$
4. **首端配变热点热安全指标**（归属至监控节点 $j = 0_{\text{tr}}$）：
   $$h_{0_{\text{tr}}, t}^{\text{tr}} = \frac{\theta_{\text{hs}, t} - \theta_{\max}}{\theta_{\max} - \theta_{\text{nom}}}$$
5. **融合护盾残差的最终瞬时危险函数**（**严格采用加法形式**，保留安全区负裕度不被归零）：
   $$h_j(s_t, a_t) = h_{j,t}^{\text{phys}} + \mathbb{I}(j \in \mathcal{V}_{\text{act}})\Big(c_{\text{sh}}\|a_{j,\text{safe},t} - a_{j,\pi,t}\|_2 + c_{\text{inf}}\,\xi_{j,\text{infeas},t}\Big)$$
   其中对普通/可控节点 $h_{j,t}^{\text{phys}} = \max(h_{j,t}^V, h_{j,t}^{\text{VUF}}, h_{j,t}^I)$；对配变节点 $h_{0_{\text{tr}}, t}^{\text{phys}} = \max(h_{0_{\text{tr}},t}^{\text{tr}}, h_{0_{\text{tr}},t}^I)$。

### 1.5 与 AC-OPF 严格对齐的经济目标奖励函数

$$r_t = -\frac{1}{C_{\text{scale}}}\left[ \lambda_t^{\text{tou}} P_{\text{sub},t} \Delta t + c_{\text{loss}} P_{\text{loss},t} \Delta t + c_{\text{curt}} \sum_{i \in \mathcal{V}_{\text{pv}}} \big(P_{i,t}^{\text{av}} - P_{i,t}^{\text{pv}}\big)\Delta t + c_{\text{deg}} \sum_{i \in \mathcal{V}_{\text{bess}}} |P_{i,t}^{\text{bess}}|\Delta t \right]$$

> **同口径原则**：$P_{\text{sub},t}$ 已天然包含网损 $P_{\text{loss},t}$。若论文以总运行购电成本为主目标，设 $c_{\text{loss}} = 0$ 避免重复计价；若聚焦网损最小化，则设 $\lambda_t^{\text{tou}} = 0$ 并启用 $c_{\text{loss}}$，确保与集中式 AC-OPF（Oracle）逐项完全一致。

---

## 二、PG-DVMARL 核心算法细则（对应论文 Section III）

### 2.1 精确三相 $Z_{\text{red}}$ 提取与非满相张量对齐

给定拓扑 `topo_id` 下的 OpenDSS 全网复导纳矩阵 $Y_{\text{bus}}$：
1. 剔除平衡节点 $0$ 对应的行与列，得到非奇异稀疏复矩阵 $Y_{\text{ns}}$；
2. 设联合节点集 $\mathcal{U} = \mathcal{V}_{\text{act}} \cup \mathcal{V}_{\text{mon}}$ 对应的活跃相索引集为 $\mathcal{I}_U$；
3. 对 $Y_{\text{ns}}$ 执行一次稀疏 LU 分解，求解 $Y_{\text{ns}} X = E_{\mathcal{I}_U}$ 并取 $\mathcal{I}_U$ 对应行，直接得到精确 Kron 缩聚等效阻抗矩阵：
   $$Z_{\text{red}} = \big(Y_{\text{ns}}^{-1}\big)_{\mathcal{I}_U, \mathcal{I}_U} = R_{\text{red}} + j X_{\text{red}}$$
4. **三相张量对齐**：建立统一形状 `[N_U, N_U, 3, 3]` 的 $(R_{\text{red}}, X_{\text{red}})$ 复阻抗张量（缺失相对应行列补 $0$），并构建二值相存在掩码 `phase_mask` $\in \{0, 1\}^{N_U \times 3}$。将 $R_{ij}^{3\times 3}, X_{ij}^{3\times 3}$ 展平并按系统阻抗均值归一化，形成物理边特征张量 $e_{ij}^{\text{phys}} \in \mathbb{R}^{18}$。

### 2.2 非对称物理引导 CTDE 网络规格

| 组件 | 输入特征明细（全部标准化至约 $[-1, 1]$） | 网络结构与激活规范 | 输出形状 |
| :--- | :--- | :--- | :--- |
| **去中心化 Actor $\mu_\theta$**（参数共享，支持异构类型编码） | **节点自身特征 $x_i^{\text{loc}} \in \mathbb{R}^{23}$**：三相电压幅值 $v_{i,t-1}^\Phi$ (3) + 相掩码 (3) + 当前本地净负荷 $(P_{i,t}^L, Q_{i,t}^L, P_{i,t}^{\text{av}})$ (3) + 过去 4 步净有功滑动窗口 (4) + 当前 SoC 与可用功率上下限 (3) + 设备类型 one-hot [PV, BESS, PV+BESS] (3) + 周期时间编码 $(\sin, \cos)$ (2) + 首端配变热负载比 $\rho_{\text{tr},t} = \theta_{\text{hs},t}/\theta_{\max}$ 与首端功率标量 (2)。<br>**$K$-hop ($K=1$ 或 $2$) 邻居交换向量 $m_j \in \mathbb{R}^{6}$**：邻居三相平均/最差电压 (2) + SoC (1) + 剩余上下调功率裕度 (2) + 上一步局部安全余量 (1)。<br>**边特征**：邻接支路阻抗特征 (18)。 | 2 层局部无向 Edge-Conditioned GAT（隐藏维 128，`LayerNorm` + `SiLU`），仅在 $K$-hop 局部邻接掩码内聚合，末层接 `Tanh` 输出。 | `[B, N_act, 2]`（范围 $[-1, 1]^2$） |
| **经济 Twin Critic $Q_{r,1}, Q_{r,2}$** | 联合节点 $\mathcal{U}$ 状态特征 $x_i^{\text{glob}}$ + 所有可控节点原始动作 $a_i$（非可控位填 0）+ 全网阻抗偏置 $e_{ij}^{\text{phys}}$ + `node_mask`。 | 2 层多头阻抗偏置 GAT（4 头、每头 32 维，`LayerNorm` + **`SiLU` 平滑激活**）$\to$ 节点级池化（Sum+Mean）$\to$ 2 层 MLP。 | `[B, 1]` |
| **分布可行域 Twin Critic $Z_{h,1}, Z_{h,2}$** | 同上（独立参数，不与 $Q_r$ 共享骨干以防梯度污染）。 | 2 层多头阻抗偏置 GAT（4 头、每头 32 维，`LayerNorm` + **`SiLU` 平滑激活**）$\to$ **节点级独立输出头**（每个监控节点输出 $M$ 个分位点）。 | `[B, N_mon, M]` |

阻抗偏置注意力权重计算公式：
$$\alpha_{ij} = \text{softmax}_j\left(\frac{(W_Q x_i)^\top (W_K x_j)}{\sqrt{d_k}} + \beta_{\text{phys}}\,\phi_{\text{phys}}\big(e_{ij}^{\text{phys}}\big)\right)$$
其中 $\phi_{\text{phys}}$ 末层权重初始化为极小值（`std=0.01`），门控标量 $\beta_{\text{phys}}$ 初值设为 `1.0`，防止训练初期注意力塌缩。

### 2.3 下界截断分布 Bellman 备份与 CVaR 计算

默认采用 **$M = 64$ 均匀分位数**，中点 $\hat{\tau}_m = \frac{2m - 1}{2M}$（$m = 1, \dots, M$）：
1. **目标策略平滑动作**：$a' = \Pi_{[-1, 1]^2}\big(\mu_{\theta'}(o') + \text{clip}(\epsilon, -c_{\text{noise}}, c_{\text{noise}})\big)$，$\epsilon \sim \mathcal{N}(0, \sigma_{\text{tgt}}^2 I)$；
2. **悲观 Twin 目标分布**：$Z'_{h,j}(m) = \max\big(Z_{h,j}^{(1)'}(s', a')_m, \; Z_{h,j}^{(2)'}(s', a')_m\big)$；
3. **下界截断 HJI 分布目标**（24 小时自然截断 `truncated=True` 保留自举项，仅真实潮流发散死亡 `terminated=True` 置零）：
   $$\bar{h}_j = \max\big(h_j(s, a), \; -\delta_{\text{cap}}\big), \qquad y_{j, m} = (1 - \gamma)\bar{h}_j + \gamma \max\Big(\bar{h}_j, \; (1 - d_{\text{term}}) Z'_{h,j}(m) + d_{\text{term}}\bar{h}_j\Big)$$
4. **分位数 Huber 损失**（$\kappa_H = 0.05$）：
   $$\mathcal{L}_{Z}^{(k)} = \frac{1}{N_{\text{mon}} M^2}\sum_{j \in \mathcal{V}_{\text{mon}}} \sum_{m=1}^M \sum_{l=1}^M \rho_{\hat{\tau}_m}^{\kappa_H}\!\left(y_{j,l} - Z_{h,j}^{(k)}(s, a)_m\right), \quad k \in \{1, 2\}$$
   *(注：若切换为非均匀尾部加密网格 $0=\tau_0 \lt \dots \lt \tau_M=1$，内层 $\frac{1}{M}\sum_{l=1}^M$ 必须严格替换为 $\sum_{l=1}^M w_l$，其中 $w_l = \tau_l - \tau_{l-1}$。)*
5. **$\text{CVaR}_\alpha$ 精确提取**（均匀网格下，取满足 $\hat{\tau}_m \ge \alpha$ 的上尾分位集合 $\mathcal{M}_\alpha$）：
   $$B_{\alpha, j}(s, a) = \frac{1}{|\mathcal{M}_\alpha|}\sum_{m \in \mathcal{M}_\alpha} \max\big(Z_{h,j}^{(1)}(s, a)_m, \; Z_{h,j}^{(2)}(s, a)_m\big)$$

### 2.4 尺度无关 $C^1$ 平滑 E-步动作投影与 M-步摊销回归

1. **全网活跃安全势能与单位化动作梯度**：
   $$L_{\text{safe}}(s, a) = \frac{1}{2}\sum_{j \in \mathcal{V}_{\text{mon}}} \max\big(0, \; B_{\alpha,j}(s, a) + \delta\big)^2$$
   对脱离 Actor 计算图的动作叶张量 $a$ 求导得 $u_{r,i} = \nabla_{a_i} Q_{r,1}(s, a)$、$u_{b,i} = -\nabla_{a_i} L_{\text{safe}}(s, a)$，并单位归一化消除量级错配：
   $$\hat{u}_{r,i} = \frac{u_{r,i}}{\|u_{r,i}\|_2 + \varepsilon}, \qquad \hat{u}_{b,i} = \frac{u_{b,i}}{\|u_{b,i}\|_2 + \varepsilon}$$
2. **基于物理耦合掩码计算智能体有效风险等级 $\sigma_i$**：
   定义与智能体 $i$ 显著电气耦合的监控集合 $\mathcal{N}_{\text{coup}}(i) = \{j \in \mathcal{V}_{\text{mon}} : \|Z_{\text{red}, ij}\|_F / \|Z_{\text{red}, jj}\|_F \ge \tau_z\} \cup \{0_{\text{tr}}\}$（默认 $\tau_z = 0.05$）：
   $$B_{\text{eff},i} = \max_{j \in \mathcal{N}_{\text{coup}}(i)} B_{\alpha,j}(s, a), \qquad \sigma_i = \text{clip}\!\left(\frac{B_{\text{eff},i} + \delta}{\delta}, \; 0, \; 1\right)$$
   定义平滑门控 $g_i = \frac{\|u_{b,i}\|_2^2}{\|u_{b,i}\|_2^2 + \varepsilon_g^2}$ 与 $C^1$ Smoothstep 函数 $S(x) = 3x^2 - 2x^3$（截断于 $[0,1]$）：
   $$\eta_i = g_i \cdot S(2\sigma_i), \qquad \lambda_i = g_i \cdot S(2\sigma_i - 1)$$
3. **E-步有界平滑方向与安全目标动作**：
   $$d_i^*(s) = (1 - \lambda_i)\Big(\hat{u}_{r,i} - \eta_i \min\big(0, \; \langle \hat{u}_{r,i}, \hat{u}_{b,i}\rangle\big)\hat{u}_{b,i}\Big) + \lambda_i \hat{u}_{b,i}, \qquad a_i^{\text{tgt}}(s) = \Pi_{[-1, 1]^2}\big(a_i(s) + \alpha_a d_i^*(s)\big)$$
   恒满足 $\|d_i^*(s)\|_2 \le 1$；在安全内带与违约区（$\sigma_i \ge 0.5$）恒有 $\langle d_i^*, \hat{u}_{b,i} \rangle \ge \lambda_i \gt 0$，彻底杜绝二阶曲率与 $J_i J_i^\top$ 雅可比扭曲破坏安全下降。
4. **M-步加权摊销回归**（不调用 Critic，仅对 Actor 执行 $K_{\text{m}} = 2\text{--}3$ 步，权重 $\omega_i(s) = 1 + w_{\text{act}} \sigma_i$）：
   $$\mathcal{L}_{\text{actor}}(\theta) = \frac{1}{|\mathcal{B}| N_{\text{act}}} \sum_{s \in \mathcal{B}} \sum_{i \in \mathcal{V}_{\text{act}}} \omega_i(s) \big\|\mu_\theta(o_i) - \text{sg}\big(a_i^{\text{tgt}}(s)\big)\big\|_2^2$$

### 2.5 本地 2D 闭式 Volt-VAR-Watt 护盾精确解析算法

1. **带相角旋转的本地电压灵敏度**（额定平衡相角 $(\theta_a, \theta_b, \theta_c) = (0^\circ, -120^\circ, +120^\circ)$）：
   $$s_{P,i}^\phi = \frac{1}{|\Phi_i|}\text{Re}\!\left(\sum_{\psi \in \Phi_i} Z_{ii}^{\phi\psi} e^{j(\theta_\psi - \theta_\phi)}\right), \qquad s_{Q,i}^\phi = \frac{1}{|\Phi_i|}\text{Im}\!\left(\sum_{\psi \in \Phi_i} Z_{ii}^{\phi\psi} e^{j(\theta_\psi - \theta_\phi)}\right)$$
2. **基于净注入增量的线性电压预测**：
   $$\hat{v}_{i,t}^\phi(P, Q) = v_{i,t-1}^\phi + s_{P,i}^\phi \Delta P_{\text{net},i} + s_{Q,i}^\phi \Delta Q_{\text{net},i} \in [V_{\min} + \epsilon_{\text{sh}}, \; V_{\max} - \epsilon_{\text{sh}}]$$
3. **2D 精确解析有效集求解（零 QP 求解器依赖，耗时小于 $5\text{ }\mu\text{s}$）**：
   * 设物理可行域 $\mathcal{C}_i = \{ (P, Q) : P \in [P_{\min}, P_{\max}], \; P^2 + Q^2 \le S_{\max}^2 \}$。
   * **步骤 1**：先将原始策略动作 $(P_\pi, Q_\pi)$ 映射至 $\mathcal{C}_i$。若满足全部相电压线性约束，直接输出（残差为 $0$）；
   * **步骤 2**：若违背最严重的一条电压直线 $a_v P + b_v Q = c_v$，解析枚举候选点——垂足、直线与圆 $P^2+Q^2=S_{\max}^2$ 的最多 2 个交点、直线与竖直线 $P=P_{\min}, P_{\max}$ 的最多 2 个交点；在落入 $\mathcal{C}_i$ 的候选点中取距 $(P_\pi, Q_\pi)$ 欧氏距离最小者作为 $(P_{\text{safe}}, Q_{\text{safe}})$，置 $\xi_{i,\text{infeas}} = 0$；
   * **步骤 3（无交集不可行回退）**：若无交点，在 $\mathcal{C}_i$ 边界（圆切点与盒-圆交角点）解析求取最小化线性越限 $a_v P + b_v Q - c_v$ 的极值点，并输出 $\xi_{i,\text{infeas}} = \max(0, a_v P_{\text{safe}} + b_v Q_{\text{safe}} - c_v) / \Delta V_{\text{ref}}$。

### 2.6 完整训练与在线执行伪代码

```text
Algorithm 1: PG-DVMARL Training & Decentralized Online Execution
====================================================================
Input:  OpenDSS circuit, topology cache {topo_id -> (Z_red, adj)},
        Actor mu_theta, Twin Critics (Q_r1, Q_r2), (Z_h1, Z_h2),
        Target nets (theta', Q_r', Z_h'), Replay Buffer D.

--- PHASE 1: Offline Centralized Training ---
1. Precompute Z_red and local rotated sensitivities (s_P, s_Q) for nominal topology.
2. For episode = 1 to E_max:
3.   Reset OpenDSS (without recompiling), sample daily PV/load/EV profile & initial SoC/theta_oil.
4.   For t = 0 to H - 1 (H = 96):
5.     For each DER i in V_act (parallel):
6.       Construct local obs o_i and K-hop messages m_j.
7.       Sample noisy action a_{i,pi} = clip(mu_theta(o_i) + eps_explore, -1, 1).
8.       Run 2D analytic shield -> (a_{i,safe}, xi_{i,infeas}).
9.     Solve 1-step 3-phase AC power flow in OpenDSS with a_safe; update SoC & theta_oil.
10.    Compute reward r_t, dimensionless h_j(s_t, a_{pi}) (with additive shield residual),
       d_term = not Converged(), d_trunc = (t == H - 1).
11.    Store (s_t, o_t, a_{pi}, r_t, h_t, s_{t+1}, o_{t+1}, d_term, topo_id) in D.
       [CRITICAL: strictly store raw a_{pi}, NOT a_{safe}!]
12.    If |D| >= B_warmup and t % update_freq == 0:
13.      Sample mini-batch B from D.
14.      Update Twin Q_r1, Q_r2 via standard TD3 target (using 1 - d_term).
15.      Update Twin Z_h1, Z_h2 via truncated HJI Quantile Huber Loss.
16.      If total_updates % policy_delay == 0:
17.        [E-step] Detach a_leaf = mu_theta(o).detach().requires_grad_(True).
18.                 Compute u_r = grad(Q_r1, a_leaf), u_b = -grad(L_safe, a_leaf).
19.                 Compute normalized C^1 smooth direction d_i^* & target a_i^{tgt}.
20.        [M-step] For k = 1 to K_m (2~3):
21.                   Update theta by minimizing weighted MSE ||mu_theta(o) - sg(a^{tgt})||^2.
22.        Soft-update target networks (theta', Q_r', Z_h') with tau_polyak.

--- PHASE 2: Decentralized Online Execution (Zero Critic, O(Kd) Comm) ---
1. At interval t, each DER i reads local meters + 1 scalar rho_tr from substation
   and exchanges 6-D vector m_j with K-hop (K=1 or 2) neighbors.
2. Compute a_{i,pi} = mu_theta(o_i) (< 0.4 ms).
3. Pass through local 2D analytic Volt-VAR-Watt shield (< 0.01 ms) and dispatch (P_i, Q_i).
```

---

## 三、理论分析骨架（对应论文 Section IV）

1. **定理 1（下界截断分布峰值压缩与有限时域随机可行域界）**：
   证明投影算子 $\Pi_{W_1}\mathcal{T}_{\text{HJ}}^\pi$ 在 $\bar{d}_\infty$ 度量下严格 $\gamma$-压缩；并导出若 $B_{\alpha,i}^\pi(s_t) \le -(1-\gamma^H)\delta_{\text{cap}} - \epsilon_{\text{approx}}$（含分位数离散与神经网络近似界），则有限时域 $H$ 内真实峰值越限概率满足 $\mathbb{P}(\max_{0 \le k \le H} h_i(s_{t+k}, a_{t+k}) \gt 0 \mid s_t) \le 1 - \alpha$。
2. **定理 2（两步动作空间投影的安全单调下降与摊销近似界）**：
   证明 E-步在 $L$-平滑步长 $\alpha_a$ 下对所有活跃/违约状态严格满足 $L_{\text{safe}}(s, a^{\text{tgt}}) \le L_{\text{safe}}(s, a)$ 且消除边界震荡；结合 M-步拟合误差 $\epsilon_{\text{proj}}$ 给出参数化策略的闭环安全单调界。
3. **定理 3（代数-动态耦合 OOD 误差界与线性可扩展复杂度）**：
   结合非线性 AC 潮流线性化残差界 $\epsilon_{\text{AC}}$ 给出本地护盾兜底后的最大瞬时电压/VUF 偏差显式上界；证明在线执行通信与推理复杂度为 $O(Kd)$（与全网节点总数 $N$ 无关）。

---

## 四、实验验证矩阵（对应论文 Section V）

* **仿真算例**：IEEE 33-bus（精细消融）+ **IEEE 123-bus 三相不平衡配电网**（OpenDSS 精确交流潮流，真实 15 min 光伏/负荷/EV 数据集）。
* **核心压力场景**：
  1. **跨期可行域陷阱**：80%–100% 光伏渗透率 + 30%–40% 2h 储能 + 午后真实云层骤变 + 18:00–22:00 高比例 EV 晚高峰爬坡，直击单步安全层短视导致储能耗尽/配变超温无解崩溃；
  2. **$N-1$ 故障重构合环**：零样本泛化测试；
  3. **DER 即插即用**：在线增删可控节点测试；
  4. **$\pm 20\%$ 线路阻抗台账失配**：Critic 与护盾仅输入带 $\mathcal{U}[-20\%, +20\%]$ 乘性噪声的台账阻抗，OpenDSS 运行真实参数。
* **对比基线**：集中式多时段 AC-OPF（Oracle 理想下界）、分布式 ADMM、IEEE 1547-2018 Volt-VAR-Watt Droop、MAPPO-Lagrangian、单步物理投影 Safety Layer（配精确 $Z_{\text{red}}$）、**原版 DGPPO（ICLR 2025，含等步数与 5 倍步数两组）**。
* **核心消融**：① 去下界截断 $\delta_{\text{cap}}$；② 单步链式反传 vs. 两步 E-M 投影；③ 去阻抗偏置改普通 GAT；④ 去护盾残差回灌。
* **必报指标**：电压越限率（VVR）、最大电压/VUF/配变热点温升越限幅值、训练期累计越限次数、与 AC-OPF 的运行成本差距（%）、护盾触发率（%）、单步在线推理耗时（ms）、5 种子均值/标准差与单侧 Mann-Whitney U 显著性检验。

---

## 五、工程目录结构与超参数基准

### 5.1 推荐模块化工程目录

```text
pg_dvmarl_grid/
├── configs/                  # YAML 配置文件（算例参数、超参、随机种子、消融开关）
├── envs/
│   ├── dss_wrapper.py        # opendssdirect.py 底层封装（单步潮流、节点量测、N-1 开关切换）
│   ├── thermal_bess.py       # IEEE C57.91 配变温升积分器（1 min 子步）& BESS SoC 动态模块
│   ├── kron_physics.py       # Y_bus 提取、稀疏 LU 提取三相 Z_red 与相角旋转灵敏度缓存
│   └── adn_marl_env.py       # 统一多智能体环境接口（观测拼接、无量纲 h_j 计算、奖励结算）
├── shields/
│   └── local_vvw_shield.py   # 纯 NumPy/Torch 微秒级本地 2D 精确解析 Volt-VAR-Watt 投影护盾
├── models/
│   ├── local_actor.py        # 1–2 跳轻量无向局部图 Actor（带邻接掩码，支持变节点数）
│   └── impedance_gat.py      # 批量张量 [B, N, N] 阻抗偏置 GAT 双经济/双分布安全 Critic（SiLU）
├── algos/
│   ├── replay_buffer.py      # 图结构化回放池（严格存原始 a_pi、topo_id、掩码）
│   └── pg_dvmarl.py          # 截断分布 Bellman 备份 + E-step 2D 平滑投影 + M-step 摊销回归
├── baselines/                # DGPPO, MAPPO-Lagrangian, Single-Step Safety Layer, Droop, AC-OPF
├── scripts/
│   ├── train.py              # 多随机种子训练主入口 + TensorBoard/WandB 实时监控
│   └── eval_and_latex.py     # 全场景压力测试 + Mann-Whitney U 检验 + 自动导出 LaTeX 表格
└── tests/                    # 5 项必过 pytest 单元测试
```

### 5.2 默认超参数推荐基准

| 类别 | 超参数符号 | 推荐默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| **物理安全** | $\alpha$（CVaR 置信度） | `0.95` | 对齐配电网电能质量 95% 合规标准 |
| **物理安全** | $\delta_{\text{cap}}$（下界截断） | `0.08`（无量纲） | 对应约 $0.004\text{ p.u.}$，24h 折扣误差仅约 $0.0025\text{ p.u.}$ |
| **物理安全** | $\delta$（活跃边界带宽度） | `0.06`（无量纲） | 对应 $1.047\text{--}1.050\text{ p.u.}$ 贴边平滑过渡区 |
| **物理安全** | $c_{\text{sh}}, c_{\text{inf}}$ | `0.5`, `2.0` | 护盾介入残差与不可行松弛回灌权重 |
| **物理安全** | $\epsilon_{\text{sh}}$（护盾电压裕度） | `0.002 p.u.` | 吸收单步线性灵敏度对非线性 AC 潮流的近似残差 |
| **分布 Critic** | $M$（均匀分位点数） | `64` | 零质量权重偏差，单步耗时小于 $0.3\text{ ms}$ |
| **分布 Critic** | $\gamma$（折扣因子） | `0.99` | 有效前瞻窗口约 25 小时，覆盖完整昼夜周期 |
| **E-M 更新** | $\alpha_a$（E-步动作步长） | `0.08` | 标准化空间步长，确保 $L$-平滑下降 |
| **E-M 更新** | $K_{\text{m}}, w_{\text{act}}$ | `3`, `3.0` | M-步轻量局部拟合步数与活跃边界样本权重 |
| **Off-Policy** | 批大小 `B` / 回放池容量 | `256` / `200,000` | 单张 RTX 4090 显存占用小于 4 GB |
| **优化器** | Critic LR / Actor LR / `tau_polyak` | `3e-4` / `2e-4` / `5e-3` | AdamW（权重衰减 `1e-4`），`policy_delay = 2`，梯度裁剪 `1.0` |

---

## 六、代码编写规则与防坑红线

### 6.1 张量 Shape 契约

全项目强制执行以下张量维度定义，杜绝静默索引错位：
* `obs_actor`: `[B, N_act, 23]`，`local_adj`: `[B, N_act, N_act]`（$K$-hop 0/1 掩码，含自环）。
* `state_critic`: `[B, N_U, D_glob]`，`act_full`: `[B, N_U, 2]`（可控位填 `a_pi`，纯监控位恒填 `0`）。
* `z_edge`: `[B, N_U, N_U, 18]`，`node_mask`: `[B, N_U]`（离网/即插即用节点置 `0`）。
* `mon_idx`: 长度 `N_mon` 的固定整型索引；`act_idx`: 长度 `N_act` 的固定整型索引。

### 6.2 OpenDSS 底层编码规则

1. **强制使用 `opendssdirect.py`**：禁用 Windows COM 接口，确保 Linux 集群跨平台运行与 1.2–2.0 ms 单步潮流速度。
2. **禁止在 `reset()` 中重新 `Compile`**：仅在环境初始化时编译一次 `.dss` 文件；每次 `reset()` 仅重置负荷/光伏曲线、开关状态、OLTC 初始分接头、储能 SoC 与配变油温，再 `Solve()` 刷新。
3. **严格按相序对齐三相量测**：提取电压时必须联合 `dss.Bus.puVmagAngle()` 与 `dss.Bus.Nodes()` 映射至固定 `[a, b, c]` 槽位（缺失相幅值填 `1.0` 并将 `phase_mask` 置 `0`），严禁假设数组第 0 项永远是 A 相。
4. **多进程隔离**：`opendssdirect.py` 引擎为进程级全局单例，并行采样时每个子进程只能持有唯一一个环境实例。
5. **发散兜底**：每步 `Solve()` 后必须检查 `dss.Solution.Converged()`；若发散则置 `d_term = True` 并赋予极大危险值 $h_j = 5.0$，不可直接崩溃。

### 6.3 PyTorch 与 RL 核心防呆红线

1. **采用掩码批量张量 `[B, N, N]`，不用 PyG `scatter`**：配合 `adj_mask`（未连接位置在 softmax 前置 `-1e9`），GPU 吞吐提速 5–10 倍。
2. **Critic 强制使用 `SiLU`/`GELU` 与 `float32`**：禁用 `ReLU`（防动作梯度不连续）与 `fp16`（防安全边界与投影分母精度丢失，设 $\varepsilon = 10^{-8}$）。
3. **回放池严格存储原始动作 $a_\pi$**：绝不可存储护盾修正后的 $a_{\text{safe}}$。
4. **先无量纲归一化、再加法叠加护盾残差、最后施加下界截断 $-\delta_{\text{cap}}$**：严禁用 $\max(h_{\text{phys}}, \text{residual})$ 取代加法，防止安全区负裕度被归零。
5. **区分 `terminated` 与 `truncated`**：24 小时自然结束时必须保留 Bellman 自举项，仅真实潮流发散死亡时乘以 `1 - d_term`。
6. **E-步叶张量求导标准范式**：

```python
# E-step: 冻结 Critic，不触碰 Actor 计算图，安全高效地提取 2D 动作梯度
with torch.no_grad():
    a_raw = actor(obs, local_adj, node_mask)          # [B, N_act, 2]
a_leaf = a_raw.detach().requires_grad_(True)

q_r = critic_r.q1(state, a_leaf, z_edge, node_mask).sum()
u_r = torch.autograd.grad(q_r, a_leaf, retain_graph=False)[0]

z_h1, z_h2 = critic_h(state, a_leaf, z_edge, node_mask)  # [B, N_mon, M]
z_h = torch.maximum(z_h1, z_h2)
b_cvar = compute_cvar(z_h, alpha=0.95)                   # [B, N_mon]
l_safe = 0.5 * torch.relu(b_cvar + delta_band).pow(2).sum()
u_b = -torch.autograd.grad(l_safe, a_leaf)[0]            # [B, N_act, 2]

# 归一化后按 C^1 Smoothstep 计算 d_i^* 与 a_tgt = clip(a_raw + alpha_a * d_star, -1, 1).detach()
```

### 6.4 动工前必过的 5 项 `pytest` 单元测试（`tests/`）

1. **`test_dss_reset_determinism`**：两次 `reset(seed=42)` 喂入相同 96 步动作，断言电压/网损/油温/奖励最大误差小于 $10^{-10}$。
2. **`test_kron_zred_accuracy`**：在可控节点注入 $\Delta P = 1\text{ kW}$，断言 $Z_{\text{red}}$ 线性预测压降与 OpenDSS 非线性压降相对误差小于 $3\%$。
3. **`test_shield_2d_exactness`**：随机生成 1,000 组含可行/边界/无解样例，断言自研 2D 解析护盾与 `CVXPY`/`scipy` 精确解欧氏距离差小于 $10^{-6}$ 且平均耗时小于 $20\text{ }\mu\text{s}$。
4. **`test_estep_descent_direction`**：断言所有 $\sigma_i \ge 0.5$ 且 $\|u_{b,i}\|_2 \gt 10^{-5}$ 的智能体满足 $\|d_i^*\|_2 \le 1 + 10^{-6}$、$\langle d_i^*, \hat{u}_{b,i} \rangle \ge \lambda_i - 10^{-6}$，且微小步长下 $L_{\text{safe}}$ 严格下降。
5. **`test_buffer_action_alignment`**：强触发护盾 10 步，断言回放池采样动作严格等于 `a_pi`，且额定安全点 $h_j \lt 0$。

---

## 七、开发阶段高危 Bug 自检表

| 潜在异常现象 | 高概率根因 | 精准排查与修复手段 |
| :--- | :--- | :--- |
| **安全 Critic 全部卡在 $0$ 附近，学不出负裕度** | 护盾残差误用 $\max$ 取代加法；或 $\delta_{\text{cap}}$ 过小 | 改回加法形式 $h_{\text{phys}} + \text{residual}$；检查归一化中心是否为 $-1$，设 $\delta_{\text{cap}} = 0.08$ |
| **策略极度保守、晴天中午大量弃光** | 漏加下界截断 $-\delta_{\text{cap}}$；或非均匀网格漏乘 $w_l$ | 核查 `h_bar` 截断；优先采用 $M=64$ 均匀分位数 |
| **贴近 $1.05\text{ p.u.}$ 运行时出力锯齿震荡** | 梯度未归一化导致经济分量淹没安全分量；或 $\alpha_a$ 过大 | 核查 $\hat{u}_{r,i}, \hat{u}_{b,i}$ 单位化与 Smoothstep 过渡；将 $\alpha_a$ 下调至 `0.05` 起调 |
| **晚高峰护盾高频触发但 Critic 无反应** | 回放池错存了 $a_{\text{safe}}$；或 $c_{\text{sh}}$ 过小 | 运行 `test_buffer_action_alignment`；调大 $c_{\text{sh}}$ 使显著介入时 $h_j \gt 0$ |
| **OpenDSS 跑久后电压莫名漂移** | `reset()` 漏重置 OLTC 分接头、电容器或初始油温 | 运行 `test_dss_reset_determinism` 定位残留状态 |