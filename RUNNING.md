# 本地运行

当前执行环境不提供 Docker。第一次准备：

```sh
bash scripts/solo-dev.sh
```

之后的 Python 命令统一使用仓库内的虚拟环境：

```sh
.venv/bin/python -m pytest -q
```

启动服务时沿用 README 里的业务入口，把 `docker compose exec -T app` 去掉；不要先尝试 Docker。
