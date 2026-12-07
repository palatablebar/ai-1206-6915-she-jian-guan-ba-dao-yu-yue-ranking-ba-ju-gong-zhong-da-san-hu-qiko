# `archery_range_rank` 数据契约与算法规范

## 1. 核心数据契约

### 1.1 射手预约请求（`SanitizedArcherRequest`）
| 字段 | 类型 | 约束与默认兜底 |
|---|---|---|
| `request_id` | `str` | 非空标识，缺失时按规范哈希生成 |
| `archer_id` | `str` | 会员号字符串，去首尾空白与零宽字符 |
| `bow_type` | `str` | 规范枚举：`recurve`、`compound`、`barebow`；未知弓种保留原值并置 `is_recognized_bow=False` |
| `target_distance_m` | `int` | 支持档位 `10`、`18`、`30`、`50`；缺失或哨兵值按弓种默认距离兜底（反曲 `18`、复合 `50`、光弓 `10`） |
| `draw_weight_lbs` | `float` | 合理区间 `[10.0, 80.0]`；超限保留原始标记供异常检测，并记录诊断码 |
| `slot_start_utc` / `slot_end_utc` | `datetime` | 带时区 ISO-8601 字符串统一折算为 UTC，满足 `slot_start_utc < slot_end_utc` |
| `top_k` | `int` | 终排展示条数，限制在 `[1, 20]`，默认 `6` |

### 1.2 靶道物理特征（`LaneTelemetry` & `NormalizedLaneFeatures`）
每条靶道包含四维物理特征：`lux_level`（照度 lx）、`wind_baffle_score`（风挡稳定分）、`avg_ring_score`（近 30 日平均环数）与 `target_butt_wear`（靶墩损耗度）。

单趟 Welford 更新公式：
$$\delta_n = x_n - \mu_{n-1}, \quad \mu_n = \mu_{n-1} + \frac{\delta_n}{n}, \quad M_{2,n} = M_{2,n-1} + \delta_n (x_n - \mu_n)$$
$$\sigma_n^2 = \max\left(0, \frac{M_{2,n}}{n}\right), \quad z = \begin{cases} 0.0, & M_{2,n} = 0 \\ \frac{x - \mu_n}{\sqrt{\sigma_n^2 + \varepsilon}}, & M_{2,n} > 0 \end{cases}$$
默认平滑常量 $\varepsilon = 10^{-8}$。

## 2. 精排打分、校准与异常拒识

### 2.1 平移 LogSumExp 与温度缩放
对有效候选掩码位集合 $V$ 内的原始打分 $\{s_i\}_{i \in V}$ 与温度参数 $T > 0$：
$$m = \max_{i \in V} \left(\frac{s_i}{T}\right), \quad \text{LogSumExp}_T(s) = T \cdot \left(m + \ln \sum_{i \in V} \exp\left(\frac{s_i}{T} - m\right)\right)$$
$$p_i = \frac{\exp(s_i / T - m)}{\sum_{j \in V} \exp(s_j / T - m)}, \quad i \in V; \qquad p_i = 0, \quad i \notin V$$

- 数值容限：在 $[-500, +500]$ 极端对数几率输入下，相对 `decimal.Decimal` 高精度参考实现的最大绝对误差 `< 1e-6`。
- 批不变性：单个请求独立打分与混长动态填充批打分的有效槽位概率与自由能最大绝对差 `< 1e-6`。

### 2.2 Helmholtz 自由能 OOD 拒识
$$E(x) = -T \cdot \ln \sum_{i \in V} \exp\left(\frac{s_i}{T}\right) = -\text{LogSumExp}_T(s)$$
当满足以下任一条件时触发异常拒识（`is_ood = True`）：
1. 射手弓种不在场馆支持清单内（`is_recognized_bow == False`）；
2. 拉力磅数严重偏离场馆安全域（`draw_weight_lbs < 8.0 or draw_weight_lbs > 95.0`）；
3. 自由能 $E(x)$ 高于策略阈值 `ood_energy_threshold`，或最高匹配对数几率过低且分布熵过高（平坦低证据特征）。

## 3. 配额守恒与半开检修窗口

### 3.1 `Decimal` 最大余额配额分配
对策略权重 $\{w_d\}_{d \in D}$ 与总配额 $K \ge 0$：
$$q_d = \frac{K \cdot w_d}{\sum_{u \in D} w_u}, \quad a_d^{(0)} = \lfloor q_d \rfloor, \quad r_d = q_d - a_d^{(0)}$$
剩余名额 $R = K - \sum_{d \in D} a_d^{(0)}$ 按 $(r_d \text{ 降序}, w_d \text{ 降序}, d \text{ 升序})$ 依次加 1，保证：
$$\sum_{d \in D} a_d = K$$

### 3.2 严格半开检修窗与时效加权
- 预约窗口 $[t_{\text{req,start}}, t_{\text{req,end}})$ 与检修窗口 $[t_{\text{maint,start}}, t_{\text{maint,end}})$ 存在交集的充要条件为：
  $$t_{\text{req,start}} < t_{\text{maint,end}} \quad \land \quad t_{\text{maint,start}} < t_{\text{req,end}}$$
- 靶面新换靶墩时效衰减因子：$\exp(-\lambda \cdot \Delta h)$，其中 $\Delta h \ge 0$ 为距离上次换靶的小时数；黄金时段内叠加策略权重 `peak_hour_boost`。

## 4. 终榜管线与预约回执契约

### 4.1 终榜重排管线顺序
预约接口（`POST /api/rank/lanes` / `CLI rank`）对每个请求按以下顺序产出结果：
1. 请求清洗与精排打分（全量靶道打分池）；
2. 首批候选：对打分池做可行性保障打散得到检修前 `top_k` 名单；
3. 检修过滤：全量打分池过严格半开检修窗，得到**可约靶道名单**（`bookable_lanes`），封道靶道列入 `blocked_lanes`；
4. 终榜：在可约名单上按换靶时效分（新鲜度 + 黄金时段加权）重排，再次做可行性保障打散；首批缺额时从可约余量补足至 `top_k`；
5. 回执对账并入台账。

### 4.2 预约回执（`receipt`）字段
| 字段 | 含义 |
|---|---|
| `final_lane_ids` | 终榜有序靶道名单（对账基准） |
| `first_batch_lane_ids` | 检修前首批候选名单 |
| `bookable_lane_ids` / `blocked_lane_ids` | 检修后可约名单 / 当前封道名单 |
| `substitutes[]` | 替补条目：`lane_id`、`final_rank`、`replaces_lane_id`（被顶替的首批靶道，同靶距优先配对）、`replaces_blocked`、`replaces_reason`（`MAINT_WINDOW_BLOCKED` 封道顶替 / `OUTSCORED_AFTER_RERANK` 换靶时效分挤占） |
| `dropped_first_batch[]` | 掉出终榜的首批靶道及 `was_blocked` 标记 |
| `quota_gaps[]` | 各靶距配额缺口：`allocated`（原始 `top_k` 配额）、`achieved`（终榜实得）、`gap = max(0, allocated - achieved)` |
| `churn` | 改动量指标：`changed_slots`（终榜与首批同位不一致槽数）、`kept`、`reordered`、`substitutes`、`dropped` |

可行性保底：只要可约池中存在同时满足靶距配额与靶距、弓种滑窗上限的排法，`final_lineup` 必然满足全部规则（完备回溯搜索）；无可行排法时确定性降级并保留 `DIVERSITY_RELAXED` / `QUOTA_SHORTFALL` 原因码。策略切换再回滚后，重排仍按请求时的当前封道集合计算（重排缓存签名含全部检修窗口）。

## 5. 状态码与诊断枚举
- 清洗诊断：`ALIAS_MAPPED`、`DEFAULTED_DISTANCE`、`DEFAULTED_DRAW_WEIGHT`、`UNRECOGNIZED_BOW_TYPE`、`DRAW_WEIGHT_OUT_OF_RANGE`、`TIMEZONE_NORMALIZED_UTC`
- 特征诊断：`ZERO_VARIANCE_FEATURE`、`NON_FINITE_TELEMETRY_REPLACED`
- 精排诊断：`OOD_UNSUPPORTED_BOW_SPEC`、`OOD_FREE_ENERGY_EXCEEDED`、`EMPTY_VALID_CANDIDATES`
- 打散与检修诊断：`DIVERSITY_RELAXED`、`MAINT_WINDOW_BLOCKED`、`OVERLAPPING_MAINT_WINDOWS_DETECTED`
- 版本与评测诊断：`STALE_VERSION_CONFLICT`、`CACHE_INVALIDATED`、`EMPTY_CANDIDATE_POOL`、`NO_RELEVANT_LANES`、`ALL_NEGATIVE_POOL`
