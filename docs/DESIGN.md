# 射箭馆靶道预约精排与靶距弓种打散及换靶检修时段重排 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（精排重排与多样性-时效约束）
- 工程定位：提供从射手预约请求清洗、靶道特征在线归一化、数值稳定精排打分、靶距弓种配额打散到换靶检修窗口拦截及策略版本控制的完整后端排道服务，并在 SQLite WAL 与原子 JSON 文件中持久化决策台账。
- 目标场景：射箭馆会员在多弓种（反曲弓、复合弓、光弓）与多靶距（10m、18m、30m、50m）并发预约时，平台需兼顾靶道物理适配度、展示面靶距弓种均衡度，以及严格避开换靶检修与校靶占用时段。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `archer_pref_prep` | 弓种别名映射、靶距与时区规范化、哨兵缺省兜底 | `CLI rank` / `POST /api/pref/prepare` | `src/archery_range_rank/archer_pref_prep/service.py` | `tests/test_archer_pref_prep.py` |
| `bow_welford_norm` | 单趟 Welford 靶道照度、风挡、环数与靶墩损耗归一化 | `POST /api/features/normalize` | `src/archery_range_rank/bow_welford_norm/service.py` | `tests/test_bow_welford_norm.py` |
| `lane_match_ranker` | 平移 LogSumExp 精排、温度校准、Helmholtz 自由能 OOD 拒识、批不变推理 | `POST /api/rank/lanes` / `POST /api/rank/batch` | `src/archery_range_rank/lane_match_ranker/service.py` | `tests/test_lane_match_ranker.py` |
| `distance_div_mix` | 靶距弓种滑动窗口不连屏打散、`Decimal` 最大余额配额分配与可行性回溯保底 | `ranker_flow.py` / `POST /api/rank/lanes` | `src/archery_range_rank/distance_div_mix/service.py` | `tests/test_distance_div_mix.py` |
| `target_maint_rerank` | 换靶检修严格半开时段 `[maint_start, maint_end)` 剔除与黄金时段时效加权 | `ranker_flow.py` / `POST /api/rank/lanes` | `src/archery_range_rank/target_maint_rerank/service.py` | `tests/test_target_maint_rerank.py` |
| `range_policy_vault` | 靶距配额与检修策略换版/回滚（SQLite WAL `BEGIN IMMEDIATE` 乐观锁与缓存广播） | `CLI policy` / `POST /api/policy/publish` | `src/archery_range_rank/range_policy_vault/service.py` | `tests/test_range_policy_vault.py` |
| `archery_rank_journal` | 终排与换靶拦截哈希链台账及原子 `os.replace` JSON 导出 | `GET /api/journal/entries` / `POST /api/journal/export` | `src/archery_range_rank/archery_rank_journal/service.py` | `tests/test_archery_rank_journal.py` |
| `range_ranking_eval` | `NDCG@K`、MRR、熵多样性与配额偏差离线评测（含空池安全边界） | `CLI eval` / `POST /api/eval/probe` | `src/archery_range_rank/range_ranking_eval/service.py` | `tests/test_range_ranking_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 靶道物理特征高常数偏置或全相同常数 | 普通二阶矩方差公式发生灾难性抵消得负方差或零方差除零崩溃 | 采用单趟 Welford 在线算法累积 `M2`，`eps` 置于 `sqrt(var + eps)` 内部并对零方差通道输出安全零值与诊断标记 | `src/archery_range_rank/bow_welford_norm/service.py` | `tests/test_bow_welford_norm.py::TestBowWelfordNorm::test_large_offset_and_zero_variance_stability` |
| 极端匹配打分（`±500` 量级 Logits） | 直接指数运算上溢为 `inf` 或全下溢成 `0/0` 导致 `NaN` | 计算前减去局部最大值 `max(logits)` 执行平移 LogSumExp 与 Softmax，并与高精度 `Decimal` 参考结果对齐 | `src/archery_range_rank/lane_match_ranker/service.py` | `tests/test_lane_match_ranker.py::TestLaneMatchRanker::test_extreme_logits_shifted_logsumexp_precision` |
| 未校准高置信放行与未知弓种输入 | 对分布外弓种（如重型弩具）或平坦低证据打分输出伪高置信推荐 | 应用温度缩放校准概率以降低 ECE，并基于 Helmholtz 自由能与弓种域约束触发显式 OOD 拒识 | `src/archery_range_rank/lane_match_ranker/service.py` | `tests/test_lane_match_ranker.py::TestLaneMatchRanker::test_temperature_calibration_and_ood_free_energy_rejection` |
| 混合长度候选列表动态拼批推理 | 填充位（Padding）参与最大值或归一化计算，导致批推理与单条推理结果不一致 | 批内每条请求独立维护有效掩码与冻结目录统计量，填充槽位完全剔除于 LogSumExp 与排序之外 | `src/archery_range_rank/lane_match_ranker/service.py` | `tests/test_lane_match_ranker.py::TestLaneMatchRanker::test_batch_invariance_with_dynamic_padding` |
| 靶距配额出现循环小数导致舍入尾差 | 各自四舍五入后总配额偏离 `top_k`，出现少发或多发靶道位 | 基于 `decimal.Decimal` 计算精确配额后执行最大余额法（Hamilton 方法）分配余数并强校验总额守恒 | `src/archery_range_rank/distance_div_mix/service.py` | `tests/test_distance_div_mix.py::TestDistanceDivMix::test_decimal_largest_remainder_quota_conservation` |
| 换靶检修与预约时段边界首尾相接 | 闭区间误判导致刚结束检修的靶道（如 `[09:00, 10:00)` 与 `[10:00, 11:00)`）被错误拦截 | 全部时段统一折算为 UTC 并采用严格半开区间 `[maint_start, maint_end)` 重叠判定（`a < d and c < b`） | `src/archery_range_rank/target_maint_rerank/service.py` | `tests/test_target_maint_rerank.py::TestTargetMaintRerank::test_strict_half_open_maintenance_window_boundary` |
| 并发策略换版与陈旧版本写入竞争 | 后发陈旧请求无条件覆盖当前生效靶距配额或检修策略 | 在 SQLite WAL `BEGIN IMMEDIATE` 事务内校验 `expected_version == active_version`，不匹配即拒绝对账 | `src/archery_range_rank/range_policy_vault/service.py` | `tests/test_range_policy_vault.py::TestRangePolicyVault::test_wal_optimistic_lock_rejects_stale_commit` |
| 策略换版或回滚后下游继续命中旧缓存 | `lane_match_ranker`、`target_maint_rerank` 与 `archery_rank_journal` 仍返回旧策略计算结果 | 每次激活版本号与 `config_hash` 变更时，由策略仓库主动向三个下游模块广播失效并核验缓存清理计数 | `src/archery_range_rank/range_policy_vault/service.py` | `tests/test_end_to_end.py::TestEndToEndArcheryPipeline::test_policy_change_broadcast_invalidates_downstream_caches` |
| 贪心打散中途卡死但可行排法存在 | 高分优先贪心先占位后把后续候选逼入滑窗死胡同，终榜被迫放松配额或连发上限 | 先执行带剪枝的完备回溯搜索（配额精确匹配 + 连发上限必要条件 + 节点预算兜底），只要存在同时满足靶距配额与靶距、弓种滑窗上限的排法就必然返回；确认无解才走确定性分层降级 | `src/archery_range_rank/distance_div_mix/service.py` | `tests/test_distance_div_mix.py::TestDistanceDivMix::test_feasibility_search_finds_lineup_when_greedy_would_dead_end` |
| 临时封道后首批候选凑不齐展示位 | 仅过滤封道靶道会让终榜短少，保留未封靶道原位又会错过换靶后时效分更高的靶道 | 检修过滤改为作用于全量打分池得到可约名单，终榜在可约名单上按时效分重排并再次做可行性保障打散；可约余量自动补足至 `top_k`，改动量以 churn 指标（保留/换位/替补/掉出）量化 | `src/archery_range_rank/ranker_flow.py` | `tests/test_booking_receipt.py::TestBookingReceiptPipeline::test_first_batch_shortfall_backfilled_with_substitutes` |
| 策略切换再回滚后重排命中旧封道结果 | 回滚仅恢复策略参数，若缓存残留会按过期封道集合出榜 | 重排缓存签名包含全部检修窗口，回滚触发广播失效后按请求时的当前封道重新计算 | `src/archery_range_rank/target_maint_rerank/service.py`、`src/archery_range_rank/range_policy_vault/service.py` | `tests/test_booking_receipt.py::TestBookingReceiptPipeline::test_policy_switch_then_rollback_reranks_with_current_closures` |
| 预约回执与终榜口径不一致 | 回执若按首批或中间态对账，替补与配额缺口会对不上 | 回执统一按终榜对账：替补逐条配对被顶替的首批靶道（同靶距优先，区分 `MAINT_WINDOW_BLOCKED` 与 `OUTSCORED_AFTER_RERANK`），配额缺口按原始 `top_k` 配额与终榜实得差值列示，并随台账哈希链持久化 | `src/archery_range_rank/ranker_flow.py`、`src/archery_range_rank/archery_rank_journal/service.py` | `tests/test_booking_receipt.py::TestBookingReceiptPipeline::test_receipt_churn_consistency_and_journal_final_lineup` |

## 4. 核心一致性与工程不变式
- **配额守恒与不连屏规则**：在候选充足条件下，各靶距分配配额之和恒等于目标展示位 `top_k`，且滑动窗口内相同靶距或相同弓种受控打散；候选不足时保留确定性降级原因码。
- **终榜可行性保底**：检修过滤作用于全量打分池得到可约名单后，终榜在可约名单上重排产生；只要可约池中存在同时满足靶距配额与靶距、弓种滑窗上限的排法，终榜必然满足这些规则（完备回溯搜索保证），无可行排法时才确定性降级并记录原因码。
- **可约余量补足与回执对账**：首批候选因封道缺额时，终榜从可约余量补足至 `top_k`；预约回执按终榜对账，替补与掉出首批的靶道一一配对，各靶距配额缺口按原始 `top_k` 配额与终榜实得差值列示。
- **版本单调与缓存对齐**：策略版本号严格单调递增，所有下游精排、重排与台账缓存条目必须携带与当前生效策略一致的 `config_hash`，跨版本命中率为零；策略切换再回滚后，重排仍按请求时的当前封道集合计算。
- **批不变性与数值稳定性**：单条请求得分与任意混长填充批推理得分绝对误差低于 `1e-6`，极端 Logits 相对高精度 `Decimal` 基线误差低于 `1e-6`。
- **台账哈希链与原子落盘**：每条决策台账通过 `prev_entry_hash` 链接并支持全链校验，JSON 导出通过同目录临时文件落盘后调用 `os.replace` 原子替换。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线运行，不依赖外部数据库服务、消息中间件或模型权重仓库。
- 当前版本面向单场馆或单集群排道调度实例（基于 SQLite WAL 本机事务持久化），不包含跨多机房分布式共识协议或射箭馆物联网硬件网关直连驱动。
