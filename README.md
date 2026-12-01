# 饮料灌装头工况密度

原町商超配饮试生产线的纯后端工作流。用称重采样记录不同灌装头的液量偏差和泡沫清退时间，按单一均匀公差会漏掉少见组合。向换班取样员交接占用分箱、稀有灌装记录及适用的参考范围。

## 本机启动

```bash
cp .env.example .env
docker compose up -d --build --wait
curl --fail http://127.0.0.1:18267/healthz
curl --fail http://127.0.0.1:18267/api/workflow
```

直接访问 API 使用端口 19267，通过网关使用 18267，PostgreSQL 映射至 17767。所有对外端口绑定到回环地址。`/openapi.json` 提供请求与响应结构。Redis、PostgreSQL、API、后台作业和 Nginx 网关各自带健康检查。

首次启动会按 `SEED_DEMO=true` 准备 `filler-head-C6.csv` 的合成观测及三种角色。可在容器里执行 `docker compose exec -T backend python -m scripts.seed_demo` 重跑装载。密码 `Local-bottle-2026!` 仅供本地演示。非演示部署应设置独立的 `JWT_SECRET` 和 `POSTGRES_PASSWORD`，禁用 `SEED_DEMO`，并按部署环境配置 TLS。手工清理使用 `docker compose down`。只有明确要清除本地数据时才加 `-v`。

| 用户 | 角色权限 |
|---|---|
| analyst | 导入观测、提交计算、浏览并下载已发布产物 |
| reviewer | 审核门槛、记录最终结论、读取审计、下载已发布产物 |
| reader | 查看观测、运行摘要和已发布产物 |

## 按班次交接

1. 分析员在 08:30 从 `POST /api/auth/login` 获得令牌。
2. 值班员通过 `GET /api/fill-cycles` 定位 `filler-head-C6.csv`。自有批次通过 `POST /api/fill-cycles` 以名称和 JSON 行导入。CSV 文件通过 `POST /api/fill-cycles/csv?name=<文件名>` 上传，请求类型为 `text/csv`。
3. 通过 `POST /api/runs` 提交 `dataset_id` 及可选 `parameters`。重复请求复用 `Idempotency-Key`。
4. 运行从 `queued` 进入 `running`，最终保存 `succeeded` 或 `failed`。使用 `GET /api/runs/{id}` 获取结果。通过 `GET /api/runs/{id}/triage` 分页取得待复核项。
5. 审核员检查 二维平滑直方图密度 指标 `holdout_inside_grid`。门槛为 ≥ 0.75，低质量输出只能拒绝。
6. 审核员向 `PUT /api/runs/{id}/review` 写入 `approve` 或 `reject` 及说明。
7. 下游从 `GET /api/runs/{id}/release` 取带输入 SHA-256 的发布清单，并从同前缀的 `release.csv` 获取观测级或特征级交付。

登录请求样例

```bash
curl --fail http://127.0.0.1:18267/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"analyst","password":"Local-bottle-2026!"}'
```

后续请求需提供 `Authorization: Bearer <access_token>`。读接口使用 `limit`、`offset` 分页。数据名称在同一工程内唯一，重复上传相同内容返回同一批次 ID。

## 下游接口

批准后可从 `GET /api/runs/{id}/release/pattern-catalog` 获取群组与异常分数目录。下游可按 `mode=all|routine|review` 筛选，并以 `limit` 和 `offset` 分页。每次分页都返回发布批次 SHA-256。

## 剔瓶机拦瓶

获批密度格里的稀有格（历史支持数 ≤ `rare_cell_support_cutoff`，含空格）需要交给剔瓶机按矩形拦瓶。机器按矩形工作，只支持每步加一条或删一条，槽位数固定。

1. 值班员登记机器：`POST /api/rejectors`，名称、槽位数 `slots` 以及当前已有矩形表 `table`。矩形用物理量给出，四个字段为 `volume_low`、`foam_low`、`volume_high`、`foam_high`。
2. 预演：`GET /api/runs/{run_id}/rejector/plan?machine_id=<id>` 返回新版目标表、当前基线表以及可行换法。`feasible=false` 表示无完整换法，调用方应沿用旧表。
3. 开换：`POST /api/runs/{run_id}/rejector/switch`，请求体 `{"machine_id": "<id>"}`，并带 `Idempotency-Key`。仅审核通过的成功运行可换来表。
4. 中断后续跑：`POST /api/rejectors/switches/{id}/resume`。
5. 回读：`GET /api/rejectors/{machine_id}` 返回机器当前拦瓶范围及 `verified`。

换表安全约束：

- 目标表由稀有格最少矩形覆盖得到；每条矩形只落在稀有格上，不越过非稀有格。
- 仅在存在完整加删序列、且任一步的拦瓶范围都落在 `旧版 ∩ 新版 ⊆ 当前 ⊆ 旧版 ∪ 新版` 之内、并且不超出槽位数时才开换；否则不开换、沿用旧表。
- 每步以 `(换表批次, 增删, 矩形)` 生成操作键。机器按操作键去重并记账，重试或续跑不会重复增删。
- 进度在机器确认后才记录。中断后恢复时按机器实收规则续跑：先回读机器当前拦瓶范围，再据此重算剩余换法。
- 换完后回读机器，拦瓶范围必须与新版一致，否则判为失败。

本地验收使用模拟剔瓶机（见 `backend/tests/test_rejector.py`）；接入真实机器时以同样的两层接口替换 `DatabaseRejector` 链路即可。

## 观测与算法

每行均需提供批次内唯一的 `id`。范围、参数默认值和错误由 `/api/workflow` 与 API 共同约束。

| 字段 | 输入范围 |
|---|---|
| `volume_delta_ml` | -60–60 |
| `foam_clearance_s` | 0–84 |

调优字段为 `bins`。可查阅 `backend/src/domain/algorithm.py` 中的拟合、指标和导出字段。`fixture.py` 固定模拟数据随机种子，作业保存输入哈希及算法参数。演示数据用于验证代码和交接流程，门槛为该模拟团队的验收设置。

## 源码

- `backend/src/domain/` 定义观测、算法、复核门槛和样本。
- `backend/src/routes/`、`schemas/`、`services/`、`models/` 分别处理 HTTP、数据结构、业务和查询。
- `backend/src/worker.py` 执行后台任务。PostgreSQL 保存队列和领取租约，Redis 加速唤醒并执行请求配额。
- `backend/migrations/` 保存数据库约束。角色、作业状态及审核枚举同时见 `backend/src/enums.py`。

本地开发可在宿主机运行 Python 3.11。安装 `backend/requirements.txt` 并设置 `DATABASE_URL`、`REDIS_URL`、`JWT_SECRET` 后，在 `backend/` 执行 `uvicorn src.app:app` 及 `python -m src.worker`。也可以直接通过 Compose 验证完整工作流。

License: MIT
