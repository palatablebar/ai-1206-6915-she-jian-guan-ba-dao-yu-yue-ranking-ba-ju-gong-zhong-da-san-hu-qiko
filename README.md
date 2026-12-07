> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 射箭馆靶道预约精排与靶距弓种打散及换靶检修时段重排 (`archery_range_rank`)

基于 Python 3.11 纯标准库构建的射箭馆靶道预约精排与重排引擎，面向射箭馆会员预约大厅与场馆排班调度系统，完成请求清洗兜底、单趟 Welford 特征稳健归一化、数值稳定精排打分与自由能异常弓种拒识、靶距弓种滑动打散与最大余额配额分配（含可行排法回溯保底）、换靶检修半开时段拦截与黄金时段时效加权、封道后可约名单与可约余量补足、按终榜对账的预约回执（替补配对与各靶距配额缺口）、策略版本乐观锁与跨模块缓存失效、防篡改台账导出及离线评测。

## 技术特点与运行约束

- **Python 3.11 纯标准库**：零第三方运行时依赖，直接兼容原生 Python 3.11 环境与 `linux/arm64` / `linux/amd64` 容器镜像。
- **模块化分层**：8 个业务子包物理隔离，仅通过公开契约与 `service` 门面通信，依赖关系为严格有向无环图（DAG）。
- **数据持久化**：基于 SQLite WAL（`BEGIN IMMEDIATE` 事务与单调版本号）维护策略版本库，并通过 `os.replace` 原子写入导出终排台账。

## 目录结构

```text
.
├── configs/
│   ├── lane_seed.json          # 靶道物理属性、照度风挡与换靶检修初始数据
│   └── range_policy.json       # 默认靶距配额、温度缩放、自由能阈值与黄金时段策略
├── docs/
│   ├── DESIGN.md               # 系统模块划分、关键边界策略与工程不变式
│   └── SPEC.md                 # 数据契约、数学公式、容限与错误码规范
├── sample_data/
│   ├── archer_requests_mixed.json   # 正常及全角/缺失/异常弓种预约样本
│   ├── eval_relevance_edge.json     # 离线评测标注样本（含空池与全负桶）
│   └── maint_windows_dirty.json     # 含重叠、跨时区与边界贴合的换靶检修窗口
├── src/archery_range_rank/
│   ├── archer_pref_prep/       # 弓种与靶距请求清洗与缺省兜底
│   ├── bow_welford_norm/       # 单趟 Welford 靶道物理特征归一化
│   ├── lane_match_ranker/      # 平移 LogSumExp 精排、温度校准、OOD 拒识与批不变推理
│   ├── distance_div_mix/       # 滑动窗口打散与 Decimal 最大余额配额分配
│   ├── target_maint_rerank/    # 换靶检修半开窗剔除与黄金时段时效加权
│   ├── range_policy_vault/     # 策略换版/回滚乐观锁与 config_hash 广播失效
│   ├── archery_rank_journal/   # 终排重排台账、哈希链与原子 JSON 导出
│   ├── range_ranking_eval/     # NDCG@K 与分布偏差离线评测探针
│   ├── wal_store.py            # SQLite WAL 连接与事务辅助层
│   ├── ranker_flow.py          # 端到端精排重排编排管线
│   ├── http_server.py          # 标准库 ThreadingHTTPServer JSON API
│   └── cli.py                  # CLI 入口（demo / degraded / rank / policy / eval / serve）
└── tests/                      # 8 个子包单测与端到端测试套件
```

## 快速运行

### 1. 运行完整单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. CLI 场景演示与退化测试

```bash
# 运行标准预约精排与重排演示
PYTHONPATH=src python3 -m archery_range_rank.cli demo

# 运行脏输入、零方差特征、异常弓种与边界换靶窗口退化验证
PYTHONPATH=src python3 -m archery_range_rank.cli degraded

# 启动 HTTP API 服务（默认监听 0.0.0.0:8000）
PYTHONPATH=src python3 -m archery_range_rank.cli serve --host 0.0.0.0 --port 8000
```

### 3. Docker Compose 启动与健康检查

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:19415/healthz
curl -fsS http://127.0.0.1:19415/routes
```
