# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`fuzz`/`fault-replay`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

重传/乱序分片/重复采样/晚到分片/确认冻结的端到端验收（含并发重传耗时与 tracemalloc 峰值内存）可直接运行：

```sh
PYTHONPATH=src python3 -m pi_shrink_align.cli shard-replay --items 60 --workers 16 --calls 128
# 别名：retransmit / replay / shard-delivery / delivery-replay / confirm-replay / shard-fuzz
```

该命令退出码为 0 当且仅当 18 项验收检查全部通过（去重后与干净整批权重/预测差为 0、并发重传全部取回同一已确认预测、审计重算一致）。
