# stupidsimplerag

专用、高效、节省资源的单机 RAG：重预处理，轻运行时。

入库阶段通过 LLM 把原始文档转成“富语义切片”（摘要 / 表格叙述 / 关键词），查询阶段使用 Qdrant 混合检索（Dense + Sparse）+ 可选 Rerank + 时间衰减，兼顾质量与成本。

## 架构与能力

- FastAPI 无状态服务，内置 1 小时 TTLCache 查询缓存。
- 入库 ETL：`chonkie` 切分 + LLM 三合一分析 + metadata 注入。
- 检索链路：Hybrid Retrieval -> 可选 Rerank -> 内容过滤 -> 关键词过滤 -> 时间衰减。
- 存储：单集合 Qdrant（Dense `text-dense` + Sparse BM42）。
- 前端：内置 HTMX + Jinja2 控制台（仪表盘、上传、查询、文档管理）。

## 项目结构

```text
/stupidsimplerag
├── app/
│   ├── __init__.py              # 自动加载 .env + 初始化日志
│   ├── main.py                  # FastAPI 路由（API + UI）
│   ├── core.py                  # Qdrant、检索引擎、Rerank、后处理器
│   ├── ingest.py                # 文档分析与切分
│   ├── models.py                # Pydantic 请求/响应模型
│   ├── openai_utils.py          # OpenAI 兼容配置与 LLM 包装
│   ├── logging_config.py        # Loguru/stdlib 日志桥接
│   ├── templates/               # Jinja2 页面与 HTMX partial
│   └── static/                  # CSS/Favicon
├── offline_ingest.py            # 离线批量入库脚本
├── reset_qdrant.py              # 危险：删除并重建集合
├── preload_models.py            # 预下载 FastEmbed 稀疏模型
├── test/                        # 集成与功能测试
├── Dockerfile
├── docker-compose.yml
└── AGENTS.md
```

## 快速启动

```bash
git clone <repo>
cd stupidsimplerag
cp .env.example .env
docker compose up -d
```

默认 `docker-compose.yml` 使用镜像 `ghcr.io/highkay/stupidsimplerag:latest`：

> 仅限本地试用。`:latest` 是会被 CI 覆盖的移动 tag，生产部署一律按下一节固定到 commit sha。

- API: `http://localhost:8005`（容器内 8000）
- Qdrant: `http://localhost:6333`

使用自托管 `llama.cpp + Vulkan + F16 GGUF` Embedding（独立服务，不混入主 API 镜像）：

```bash
docker compose -f docker-compose.yml -f docker-compose.llama-embedding.yml up -d
```

启用该模式前，需先准备本地 GGUF 目录并设置：

- `EMBEDDING_GGUF_HOST_PATH`
- `EMBEDDING_GGUF_FILE`
- `EMBEDDING_COLLECTION_NAME`（建议新集合，如 `financial_reports_jina_v5_1024`）

该覆盖文件默认运行 `ghcr.io/highkay/stupidsimplerag:${API_IMAGE_TAG:-llama-embedding}`，不会从当前 checkout 自动构建 API 镜像，避免生产机源码滞后时 `compose up` 回滚运行时；需要源码构建时应先确认 checkout 已同步，再显式执行 `docker compose build api`。Embedding 计算由 `ghcr.io/ggml-org/llama.cpp:server-vulkan` 独立服务承担。

Vulkan 模式要求宿主机可用 `/dev/dri`，并且容器需加入 `video` group；覆盖文件已内置这些配置。

该覆盖文件会把 API 自动切到：

- `EMBEDDING_API_BASE=http://embedding:8080/v1`
- `EMBEDDING_MODEL=jina-embeddings-v5-text-small-retrieval`
- `EMBEDDING_DIM=1024`
- `EMBEDDING_QUERY_PREFIX=Query:`
- `EMBEDDING_DOCUMENT_PREFIX=Document:`
- `EMBEDDING_UBATCH=1024`（默认推荐值）
- `EMBEDDING_THREADS_BATCH=8`（当前推荐值）

注意：从 `768` 维模型切到 `1024` 维时，必须迁移到新 Qdrant 集合后再回灌，不能直接复用旧 dense 向量集合。

本地开发（不走容器）：

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

需要可复现版本时改用 `pip install -r requirements.lock`（版本锁定快照，Windows 专用包带 `sys_platform == "win32"` 标记）。

## HTTP API

### 健康检查

| Endpoint | Method | 说明 |
| --- | --- | --- |
| `/health` | `GET` | 轻量存活检查，供容器健康检查与负载均衡探测使用 |

### 入库

| Endpoint | Method | 说明 |
| --- | --- | --- |
| `/ingest` | `POST` | 单文件入库（`multipart/form-data`） |
| `/ingest/batch` | `POST` | 批量入库（`files` 多字段） |
| `/ingest/text` | `POST` | 直接上传文本（`application/json`） |

`/ingest` 与 `/ingest/batch`：

- 支持 `.md` / `.txt`
- `force_update`（可选）：`true` 时先成功写入新版本，再按插入前扫描到的 `(filename, scope)` 旧 `doc_hash` 集合精确删除旧切片（不再用 `filename + exclude 当前 hash` 的全量删除），避免分析或写入失败导致旧文档丢失
- `force_update` 快路径：若 `(filename, scope)` 下已存在相同 `doc_hash`、`chunk_index` 从 0 连续完整、且所有切片的 `pipeline_version` 都等于当前 `PIPELINE_VERSION`，则跳过 LLM 分析、切分、embedding 与删除，直接返回 `status=ok`、`reused=true`、`chunks=现有切片数`；缺版本字段的旧数据或版本不一致仍全量重算
- `force_update` 收缩裁剪：`doc_hash` 未变但新版本切片数 M 少于旧版本 N 时，写入后删除同一 `doc_hash` 下 `chunk_index >= M` 的残留尾部
- `force_update` 空产出：切分不出任何切片时删除旧文档并返回 `status=error`（`chunks=0`，`error=no chunks produced ...`），不会留下旧文档还报 `ok`
- 旧版本清理失败（新版本已写入）→ `503`，响应 `detail` 带 `status=partial_write` / `partial_write=true` 标记（避免 `ok` 掩盖残留）
- `scope`（可选）：逻辑命名空间，作为文档身份的一部分写入 metadata
- 可选请求头 `X-File-Mtime`：支持 Unix 时间戳（秒/毫秒）或 ISO 时间，按 `APP_TIMEZONE`（或 `TZ`）归一为日期
- 若无可解析 `X-File-Mtime` 且文件名无日期，默认使用应用时区当天日期（与 `/ingest/text` 一致）
- 同一 `(filename, scope, doc_hash, ingest_date, force_update)` 的并发重复请求会做 in-flight 合并；若同一 `(filename, scope)` 的不同版本同时到达，则会串行执行。`force_update` 的旧版本集合在插入前扫描，插入后只删除该集合，跨 worker 并发写入的新版本不会被误删

`/ingest/text` 请求体：

```json
{
  "content": "# 文档正文",
  "filename": "optional.md",
  "force_update": false,
  "scope": "reports/2025"
}
```

### 查询与检索

| Endpoint | Method | 说明 |
| --- | --- | --- |
| `/grounding/query` | `POST` | 单文档、多候选项的结构化 grounding，返回可直接消费的证据包 |
| `/chat` | `POST` | 标准检索 + 可选生成 |
| `/chat/lod` | `POST` | 两阶段 LOD 检索（先选文档，再聚焦生成，过滤维度与 `/chat` 对齐） |

`/grounding/query` 请求体：

```json
{
  "document": {
    "doc_hash": "optional-doc-hash",
    "filename": "optional.md",
    "scope": "reports/2025"
  },
  "candidates": [
    {
      "identifier": "002475.SZ",
      "name": "立讯精密",
      "aliases": ["立讯"],
      "candidate_type": "stock"
    }
  ],
  "max_excerpts": 3,
  "skip_rerank": false
}
```

`/grounding/query` 说明：

- 与 `/chat` 独立，不返回自然语言问答，只返回结构化证据。
- 文档定位优先级：`doc_hash + scope` -> `doc_hash` -> `filename + scope`。
- 响应包含 `document` 与 `candidate_results[]`，后者含 `relevance_tier`、`source_zone`、`source_reason`、`excerpts`、`candidate_brief`。
- 响应顶层含 `rerank_degraded`：任一候选的 rerank 调用降级（异常或无有效结果）时为 `true`，tier 仍由确定性规则给出。
- tier 判定：`title/body/qa` 中任一显式命中（含法定全称）时不会降为 `list_only`；旧数据中被误标为 appendix 的正文块按内容重新认定为正文证据。只有真正的名单/附录命中才是 `list_only`。
- 生成式股票短称（如「宁波银行」→「宁波」）需要上下文词才计入命中，正文与附录使用同一门禁。`风险`、`客户`、`订单` 这类泛词不再作为关系词。
- 当前支持 `body_grounded`、`relation_grounded`、`list_only`、`not_found` 四类相关性层级。

`/chat` 支持字段：

- `query`（必填）
- `start_date` / `end_date`
- `filename`（精确匹配）
- `filename_contains`（不区分大小写模糊匹配）
- `keywords_any` / `keywords_all`（匹配 `keyword_list`；`strong/moderate/weak` 兼容 `high/medium/low`。已知行为 D18：关键词过滤生效时只匹配 `keyword_list`，`scope`/`filename` 标签 token 不参与，详见 `AGENTS.md` §5）
- `scope`
- `skip_rerank`（跳过重排）
- `skip_generation`（仅返回切片，不调用生成）

`skip_rerank` / `skip_generation` 同样适用于 `/chat/lod`（透传两阶段检索）；`/chat/lod` 的 `rerank_degraded` 返回 L2 重排的真实降级状态，`skip_generation=true` 时回答由切片拼接兜底。

`/chat` 与 `/chat/lod` 的响应 `sources[]` 会返回 `filename/date/score/keywords/text/scope`，
其中 `scope` 从切片 metadata 透传；无该字段时为 `null`。

示例：

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "英伟达最新财报表现",
    "start_date": "2025-01-01",
    "keywords_any": ["NVDA", "GPU"],
    "skip_generation": true
  }'
```

### 文档管理

| Endpoint | Method | 说明 |
| --- | --- | --- |
| `/documents` | `GET` | 列出文档（按 `filename + scope` 聚合）；支持 `limit=1..1000`、`search` |
| `/documents/{filename}` | `DELETE` | 删除指定文档切片；可选查询参数 `scope`，未传时仅删除无 scope 文档 |

## Web 控制台

| 页面/接口 | 说明 |
| --- | --- |
| `/` | Dashboard（当前集合、缓存、能力入口） |
| `/ui/upload` | 单文件上传页面；支持 `.md/.txt`，结果里显示 `doc_hash` |
| `/ui/upload/batch` | 批量上传页面；支持 `.md/.txt`，结果里显示每个文件的 `doc_hash` |
| `/ui/chat` | 查询页面；支持标准检索与 `/chat/lod` 两阶段模式切换 |
| `/ui/grounding` | 单文档 grounding 页面；表单提交到 `/grounding/query` |
| `/ui/documents/manage` | 文档管理页面 |
| `/ui/documents` | 文档列表 partial |
| `/ui/documents/{filename}` | 删除文档（HTMX） |

说明：当前 UI 上传表单已与后端保持一致，直接支持 `.md` 和 `.txt`。

## 关键实现细节（与代码一致）

1. 去重与幂等
- `doc_hash = sha256(content.strip())`：`/ingest`、`/ingest/batch` 与 `/ingest/text` 走同一归一化（先 `strip`），同一文档不管从哪个入口进来 hash 一致。
- 若同一 `scope` 内已存在相同 `doc_hash` 且未 `force_update`，入库返回 `status=skipped`。
- `force_update` 在文档内容、切片完整性与 `pipeline_version` 全部匹配时返回 `status=ok`、`reused=true`，不重复调用 LLM 或 embedding；流水线变更时 bump `app/ingest.py` 的 `PIPELINE_VERSION` 即可让旧切片全量重算。
- 切片数为 0 时（空文件或切分不出内容）返回 `status=error`、`chunks=0`；`force_update` 下旧文档会被删除。
- 节点 ID 使用 `md5(doc_hash + scope + chunk_idx)`，避免跨 scope 冲突。
- `scope` 参与文档身份；同内容可在不同 scope 中并存。

1.1 grounding metadata
- `process_file()` 会额外写入 `doc_summary`、`section_type`、`section_order`、`block_index`、`chunk_index`、`heading_path`、`is_list_zone`、`is_qa_zone`、`pipeline_version`。
- 这些字段服务于 `/grounding/query`，不会改变 `/chat` 与 `/chat/lod` 的请求/响应合同。
- 当前切块不是“整篇文档固定 512 token 生切”。实现会先做 `split_document_blocks()` 语义分区，再对连续 `body` block 做合并（首个 `title` block 保留标签，避免标题被正文吞并），并按文档规模对正文 chunk 做自适应放大（默认 `512 -> 768 -> 1024 -> 1536 -> 3072`）；几十万字的超大正文会直接使用更大的 chunk 以降低 embedding 次数，而 `qa` / `appendix_list` / `appendix_table` 仍保持小块以保留 grounding 精度。
- 当 embedding 后端暴露 `/tokenize`（例如自托管 `llama.cpp`）时，`process_file()` 会对大 chunk 做最终输入 token 准入检查；若拼上 `doc_summary` / `Tags` / `Document:` 前缀后仍超过预算，会在写入前递降 rechunk，避免把超长 node 直接打进 embedding 服务。
- `analyze_document()` 的分析上下文采用 head+tail 窗口（上限 `INGEST_ANALYSIS_CHAR_LIMIT`，默认 `8000` 字符）：文档超过上限时保留头部 `LIMIT - min(2000, LIMIT//4)` 字符与尾部 `min(2000, LIMIT//4)` 字符，中间以 `...[中段内容省略]...` 占位，避免长文档只截头部导致文末名单/附录（相关标的、受益标的、股票池等 `APPENDIX_HINTS`）漏出摘要与关键词提取上下文。

2. 检索后处理顺序
- `ContentFilterPostprocessor`
- `KeywordFilterPostprocessor`
- `TimeDecayPostprocessor`
- `APIReranker`（可跳过）

`keywords_any` / `keywords_all` 会在 Qdrant 侧对 `keyword_list` 生成前置过滤（`IN`→MatchAny、逐关键词 `EQ` 并集），避免命中切片因 top-k 截断被丢弃；`KeywordFilterPostprocessor` 随后在同一批候选上按 `keyword_list`/`keywords` 复核（含别名与小写归一）。已知行为 D18：该后处理器还会从 `scope`/`filename` 抽取标签 token，但 Qdrant 预过滤已把 `keyword_list` 不匹配的切片排除，这些 token 无法把任何切片救回，因此在带关键词的请求中不可达；不带关键词时后处理器直接放行。Rerank 重试采用带抖动的指数退避（`RERANK_RETRY_BACKOFF * 2**(attempt-1) + uniform(0,1)`，上限 `RERANK_RETRY_BACKOFF * 4`），且只对网络传输错误与 HTTP 429/5xx 重试；400/401/404/422 等客户端错误直接降级到检索顺序。

3. Rerank 协议兼容
- `RERANK_API_URL` 包含 `/rerank`：按 rerank endpoint 协议调用。
- 否则按 OpenAI Chat Completions 协议调用重排模型。

4. 缓存行为
- `/chat` 结果使用 TTLCache（1h）。
- 缓存键包含 query、日期范围、文件过滤、关键词过滤、skip 标志、scope。
- `rerank_degraded=true` 的降级结果不写缓存，避免把降级排序固化到 TTL 内。
- 任一入库接口成功写入新切片后会清空查询缓存。
- `/chat/lod` 当前不缓存。

5. 时区基线
- 应用统一使用 `APP_TIMEZONE`（回退 `TZ`，默认 `Asia/Shanghai`）。
- 时间戳解析、所有入库接口（`/ingest`、`/ingest/batch`、`/ingest/text`）的默认日期、时间衰减均按同一时区计算。
- 依赖 `tzdata` 保证无系统 IANA 时区数据库环境下的行为一致性。

## 配置说明（.env）

### 核心配置

- `LLM_MODEL`, `OPENAI_API_KEY`, `OPENAI_API_BASE`
- `CHAT_LLM_MODEL`, `INGEST_LLM_MODEL`（可选；只能从 `LLM_MODEL` 中选择子集和顺序，不能引入新的模型来源）
- `CHAT_LLM_API_BASE`, `CHAT_LLM_API_KEY`, `INGEST_LLM_API_BASE`, `INGEST_LLM_API_KEY`（可选；为 chat / ingest 指向不同 gateway group）
- `LLM_ROUTER_STATS_INTERVAL`（可选；控制模型池周期性 deployment 摘要日志）
- `EMBEDDING_MODEL`, `EMBEDDING_API_KEY`, `EMBEDDING_API_BASE`, `EMBEDDING_DIM`, `EMBEDDING_TIMEOUT`
- `EMBEDDING_MAX_INPUT_TOKENS`（可选；自托管 embedding 的最终单输入 token 预算，未显式设置时按 `EMBEDDING_CONTEXT_WINDOW` 和 `EMBEDDING_SERVER_PARALLEL` 推导）
- `EMBEDDING_QUERY_PREFIX`, `EMBEDDING_DOCUMENT_PREFIX`（为空时保持旧行为；Jina retrieval 建议分别设为 `Query:` / `Document:`）
- `RERANK_API_URL`, `RERANK_API_KEY`, `RERANK_MODEL`
- `QDRANT_HOST`, `QDRANT_PORT`, `QDRANT_URL`, `QDRANT_API_KEY`, `COLLECTION_NAME`
- `QDRANT_TEST_URL`（仅测试；设置后 `test/conftest.py` 将其写入 `QDRANT_URL` 并启用 `test/test_api.py`）
- `API_PUBLIC_PORT`, `QDRANT_PUBLIC_PORT`, `API_IMAGE_TAG`
- `GUNICORN_WORKERS`, `GUNICORN_THREADS`
- `EMBEDDING_PUBLIC_PORT`, `EMBEDDING_GGUF_HOST_PATH`, `EMBEDDING_GGUF_FILE`
- `SELF_HOSTED_EMBEDDING_MODEL`, `SELF_HOSTED_EMBEDDING_DIM`, `EMBEDDING_COLLECTION_NAME`
- `APP_TIMEZONE`（默认 `Asia/Shanghai`）、`TZ`（容器系统时区，建议与 `APP_TIMEZONE` 一致）

### 检索与策略

- `TOP_K_RETRIEVAL`
- `TOP_N_RERANK`
- `FINAL_TOP_K`
- `SPARSE_TOP_K`
- `TIME_DECAY_RATE`
- `HYBRID_FUSION_MODE`（默认 `relative_score`；`rrf` 启用 Reciprocal Rank Fusion，opt-in，rank-based 融合，忽略 alpha）
- `RRF_K`（默认 `60`；RRF 的 rank 平滑常数，仅 `HYBRID_FUSION_MODE=rrf` 时生效）
- `RERANK_MAX_INPUT_NODES`（默认 `50`；重排前截断候选数，防止上下文爆炸）
- `GROUNDING_MAX_CANDIDATES`（默认 `50`；`/grounding/query` 候选数上限，超出返回 400）
- `GROUNDING_CONCURRENCY`（默认 `4`；grounding 候选并行处理的信号量上限）

### 并发 / 重试 / 超时（高级）

- `LLM_CONTEXT_WINDOW`, `LLM_CONCURRENCY`, `LLM_MAX_RETRIES`, `LLM_RETRY_BACKOFF`
- `INGEST_ANALYSIS_CHAR_LIMIT`（默认 `8000`；入库 LLM 分析上下文字符上限，超过时按 head+tail 窗口裁剪，保证文末名单/附录进入分析上下文）
- `EMBEDDING_MAX_RETRIES`, `EMBEDDING_RETRY_BACKOFF`, `EMBEDDING_CONCURRENCY`, `EMBEDDING_REQUEST_BATCH_SIZE`
- `EMBEDDING_CONTEXT_WINDOW`, `EMBEDDING_SERVER_BATCH`, `EMBEDDING_SERVER_PARALLEL`, `EMBEDDING_UBATCH`, `EMBEDDING_THREADS_BATCH`
- `RERANK_TIMEOUT`, `RERANK_MAX_RETRIES`, `RERANK_RETRY_BACKOFF`, `RERANK_RETURN_DOCUMENTS`
- `INSERT_BATCH_SIZE`, `INGEST_INSERT_MAX_RETRIES`, `INGEST_INSERT_RETRY_BACKOFF`
- `QUERY_MAX_RETRIES`, `QUERY_RETRY_BACKOFF`
- `BATCH_INGEST_CONCURRENCY`, `BATCH_MAX_FILES`
- `DOCUMENT_LIST_COUNT_CONCURRENCY`, `DOCUMENT_LIST_MAX_POINTS_TO_SCAN`
- `QDRANT_CLIENT_TIMEOUT`

### 日志

- `APP_LOG_LEVEL`（优先）
- `LOG_LEVEL`

## 运维脚本

1. `offline_ingest.py`
- 递归导入目录下 `.md/.txt` 或单文件。
- 支持 `--batch-size`、`--skip-completed`、`--progress-file`、`--max-retries`、`--dry-run`。
- 批量模式对超时采用指数退避重试。

2. `reset_qdrant.py`
- 删除并重建集合（危险操作）。
- 默认会交互确认；`-y` 跳过确认。
- 重建后会创建 `date_numeric`、`doc_hash`、`scope`、`filename`、`keyword_list` payload index；创建失败只记 WARNING。

3. `preload_models.py`
- 提前下载 FastEmbed 稀疏模型到 `FASTEMBED_CACHE_PATH`。

4. `scripts/refresh_regression_fixtures.py`
- 只读滚动 Qdrant，把 7 个 grounding 回归样本的 chunk payload 写入 `test/fixtures/grounding_regression/`。
- 支持 `--host`、`--port`、`--collection`、`--out-dir`、`--api-key`、`--https`，缺省从 `QDRANT_*` / `COLLECTION_NAME` 读取；0 点的样本写 `{"absent": true}` 标记。

## 测试

```bash
pytest -q
```

当前为 mock/隔离套件（`--ignore=test/test_api.py` 时 257 项），构成：

- `test/test_features_scope.py`：scope 透传、去重、文档列表与 scoped 删除、LOD 路由。
- `test/test_grounding.py`、`test/test_grounding_regression.py`：grounding 路由与 tier 判定；后者读取 6 篇真实文档 fixture + 1 个缺失样本，覆盖 skip_rerank 两种模式。
- `test/test_preprocess_zoning.py`：分区启发式与入库/查询分区契约。
- `test/test_ingest_chunking.py`、`test/test_ingest_llm_parsing.py`、`test/test_ingest_dedupe.py`、`test/test_ingest_pipeline_version.py`、`test/test_ingest_replacement.py`：切分、LLM 响应解析、并发合并、`pipeline_version` 快路径与替换清理。
- `test/test_embedding_budget.py`、`test/test_embedding_service.py`、`test/test_rerank_degraded.py`、`test/test_retry_jitter.py`、`test/test_llm_router.py`、`test/test_infra_error_mapping.py`：embedding 预算/前缀、rerank 降级、退避抖动、模型池路由与错误映射。
- `test/test_chat_lod_contract.py`、`test/test_main_capacity.py`、`test/test_ui_console.py`、`test/test_observability_logs.py`：`/chat` 与 LOD 契约、容量/scheduler、UI 路由与日志信号。
- `test/test_payload_index.py`、`test/test_qdrant_isolation.py`、`test/test_reset_qdrant.py`：payload index、导入期不依赖 Qdrant、集合重建。
- `test/test_audit_collection.py`、`test/test_offline_ingest.py`、`test/test_rrf_fusion.py`：对账脚本、离线入库与 RRF 融合。
- `test/test_api.py`：真实链路测试（依赖可用的 LLM/Embedding/Qdrant）；默认跳过，设置 `QDRANT_TEST_URL` 后启用。

提示：`test/conftest.py` 加载 `.env` 后强制 `QDRANT_HOST=127.0.0.1`、`QDRANT_PORT=1`、`COLLECTION_NAME=test-stupidsimplerag`，测试不会触达 `.env` 中的生产 Qdrant。需要真实链路时设置 `QDRANT_TEST_URL`（写入 `QDRANT_URL` 并启用 `test/test_api.py`）。

## Docker 与 CI

- Dockerfile 使用 `python:3.13-slim`，启动命令为 Gunicorn + Uvicorn worker。
- `docker-compose.yml` 维持基础 API + Qdrant 栈，默认使用 GHCR API 镜像；`docker-compose.llama-embedding.yml` 以覆盖文件方式增加独立 `llama.cpp` Vulkan Embedding 服务，避免把模型塞进主镜像。
- Dockerfile 构建层依赖 BuildKit cache mount 复用 `apt`、`pip` 与 FastEmbed 缓存；推荐本地构建时启用 `DOCKER_BUILDKIT=1`。
- Docker 镜像内置 `HEALTHCHECK`，探测 `GET /health`。
- 镜像内默认 `TZ=Asia/Shanghai`，并安装 `tzdata`；`docker-compose` 同步为 `api`/`qdrant` 注入 `TZ`。
- 镜像构建阶段默认执行 `preload_models.py`，从 `HF_ENDPOINT`（默认 `https://huggingface.co`）下载并缓存 BM42；临时快速构建可传 `--build-arg PRELOAD_FASTEMBED=0` 跳过，国内构建可传 `--build-arg HF_ENDPOINT=https://hf-mirror.com`。
- GitHub Actions（`.github/workflows/docker-publish.yml`）在 `main` 相关文件变更时自动推送镜像：
  - `highkay/stupidsimplerag:latest`
  - `highkay/stupidsimplerag:<commit_sha>`
  - `highkay/stupidsimplerag:llama-embedding`
  - `ghcr.io/highkay/stupidsimplerag:latest`
  - `ghcr.io/highkay/stupidsimplerag:<commit_sha>`
  - `ghcr.io/highkay/stupidsimplerag:llama-embedding`

## 生产部署（固定 sha 镜像）

生产机（`192.168.1.11`）不把仓库 checkout 当部署来源。基础栈是 `/mnt/stupidsimplerag/docker-compose.yml`（其 `api` 默认是移动 tag：仓库里是 `ghcr.io/highkay/stupidsimplerag:latest`，生产副本是 `ghcr.1ms.run/highkay/stupidsimplerag:latest`），镜像版本与资源边界由运维者家目录下的持久 override 覆盖（重启、拉取新代码都不会丢）：

- `~/stupidsimplerag-ops/deploy-override.yml`：把 `api` 固定到 CI 产出的 40 位 commit sha tag。
- `~/stupidsimplerag-ops/host-override.yml`：qdrant `mem_limit`、healthcheck、`depends_on: service_healthy` 与日志轮转。

以下命令全部在生产机执行（`ssh highkay@192.168.1.11`）；`.env` 由基础栈的 `env_file` 读取，端口来自 `API_PUBLIC_PORT`（默认 `8005`）。

### 1. 选定并校验镜像

```bash
SHA=20bfb16549e6c676a15d79d3d67a6a7923a8af88   # 替换为要部署的 40 位 commit sha
docker manifest inspect ghcr.io/highkay/stupidsimplerag:$SHA
```

只有 `manifest inspect` 返回 manifest JSON（而不是 `no such manifest`）才继续；若拉取失败，可临时改用镜像镜像源 `ghcr.1ms.run/highkay/stupidsimplerag:$SHA`，但 override 里仍写同一 sha。

### 2. 写入 deploy override

```bash
mkdir -p ~/stupidsimplerag-ops
cat > ~/stupidsimplerag-ops/deploy-override.yml <<EOF
services:
  api:
    image: ghcr.io/highkay/stupidsimplerag:${SHA}
EOF
cat ~/stupidsimplerag-ops/deploy-override.yml
```

### 3. 拉取并核对 digest

```bash
timeout 600 docker pull ghcr.io/highkay/stupidsimplerag:$SHA
docker image inspect ghcr.io/highkay/stupidsimplerag:$SHA --format '{{index .RepoDigests 0}}'
```

### 4. 部署（三层 compose 链）

```bash
cd /mnt/stupidsimplerag
docker compose -f docker-compose.yml -f ~/stupidsimplerag-ops/deploy-override.yml -f ~/stupidsimplerag-ops/host-override.yml up -d
```

qdrant 回放约 3 分钟时 `depends_on: service_healthy` 会让 `api` 等到 qdrant healthy 再启动；不要在回放期间重跑命令。ssh 会话容易被中断，长命令建议用 `setsid nohup` 或 `tmux` 脱离会话执行。

### 5. 部署后验证

```bash
docker inspect stupidsimplerag-api-1 --format '{{.Config.Image}}|{{.State.Status}}'
docker exec stupidsimplerag-api-1 python -c "import app.openai_utils as o; print(hasattr(o,'_is_permanent_exception'), hasattr(o,'_retry_after_seconds'))"
curl -sS --max-time 10 http://127.0.0.1:8005/health
```

期望：镜像为 40 位 sha、状态 `running`、两个符号都为 `True`、health 返回 `{"status":"ok"}`。

### 6. 回滚

```bash
PREV_SHA=20bfb16549e6c676a15d79d3d67a6a7923a8af88   # 替换为要回滚到的 40 位 sha
cat > ~/stupidsimplerag-ops/deploy-override.yml <<EOF
services:
  api:
    image: ghcr.io/highkay/stupidsimplerag:${PREV_SHA}
EOF
cd /mnt/stupidsimplerag
docker compose -f docker-compose.yml -f ~/stupidsimplerag-ops/deploy-override.yml -f ~/stupidsimplerag-ops/host-override.yml up -d api
```

回滚只改 `deploy-override.yml`，不改基础栈与 qdrant 数据。

### 7. 离线备份 / 恢复（可选）

GHCR 或 CI 不可用时，用镜像 tar 保底：

```bash
docker save ghcr.io/highkay/stupidsimplerag:$SHA | gzip > ~/stupidsimplerag-ops/stupidsimplerag-$SHA.tar.gz
docker load < ~/stupidsimplerag-ops/stupidsimplerag-$SHA.tar.gz
```

### 8. 防回退红线

- 永不 `docker pull :latest` / `:llama-embedding`，也不要在不带 `-f ~/stupidsimplerag-ops/deploy-override.yml` 的情况下执行 `docker compose up -d` 或 `docker compose pull`：基础栈的 `api` 默认是移动 tag，一次 pull 就会静默退回旧构建（2026-08 的镜像曾在生产以 `ghcr.1ms.run/highkay/stupidsimplerag:latest` 运行）。
- 每次部署后先看 `docker inspect stupidsimplerag-api-1 --format '{{.Config.Image}}'`：不是 40 位 sha 就说明 override 没进链，立即补 `-f` 重跑。
- `API_IMAGE_TAG` 只影响 `docker-compose.llama-embedding.yml` 的默认镜像，不参与生产 pin。
- 生产固定用 sha 后，`docker compose config` 里的 `image:` 必须是 `ghcr.io/highkay/stupidsimplerag:<sha>`，不是 `latest`。

## 迁移到 1024 维 Embedding

`gemini-embedding-001` 的 `768` 维 dense 向量集合，不能直接切换到 `jina-embeddings-v5-text-small-retrieval` 的 `1024` 维集合继续使用。推荐蓝绿迁移：

1. 启动 `docker-compose.llama-embedding.yml`，使用新的 `EMBEDDING_COLLECTION_NAME`。
2. 用 `python reset_qdrant.py --collection <new_collection> --dim 1024 -y` 创建新集合。
3. 通过现有 `/ingest`、`/ingest/batch`、`/ingest/text` 或 `offline_ingest.py` 对原始文档全量回灌。
4. 验证 `/chat`、`/chat/lod`、`/grounding/query` 后，再把生产流量切到新集合。
5. 旧 `768` 维集合确认不再需要后再删除。

若接受停机，最简单路径是直接切换 `.env` 中的 `COLLECTION_NAME` / `EMBEDDING_DIM` 后执行 `python reset_qdrant.py -y`，然后重新回灌全部文档。

共享自托管 embedding 服务时，建议显式设置：

- `EMBEDDING_TIMEOUT=60`
- `INSERT_BATCH_SIZE=8`
- `EMBEDDING_CONCURRENCY=2`
- `EMBEDDING_REQUEST_BATCH_SIZE=4`
- `EMBEDDING_MAX_INPUT_TOKENS=3500`
- `EMBEDDING_SERVER_BATCH=1024`
- `EMBEDDING_SERVER_PARALLEL=2`
- `EMBEDDING_UBATCH=1024`
- `EMBEDDING_THREADS_BATCH=8`

这样可以把 `llama.cpp` server 的 `parallel / batch / ubatch` 显式固定下来，并在入库阶段提前截断危险的超长 node，避免多个超长 embedding 任务同时把 slot/KV cache 打穿。
同时，当前实现仍会对 embedding 请求做全局并发限流与子批次切分，避免多个长文本批次同时压垮 `llama.cpp` 的 slot/KV cache。
在 `192.168.1.11` 上的同口径 Vulkan 对照里，`ubatch=1024` 相比 `2048` 同时降低了平均时延和 CPU 峰值；在相同 `ubatch=1024` 下，再显式设置 `threads-batch=8` 也带来了小幅时延改善和更低的平均 CPU 占用，因此当前默认值已调整为 `ubatch=1024`、`threads-batch=8`。

## 离线回填

`offline_ingest.py` 支持从进度文件断点续跑，并可通过低负载模式慢速回填：

```bash
python offline_ingest.py \
  --dir ./data \
  --api-base http://localhost:8000 \
  --batch-size 1 \
  --skip-completed \
  --progress-file ./ingest_progress.json \
  --delay-seconds 1.5
```

建议：

- `batch-size=1` 配合 `delay-seconds`，作为长期低负载后台回填模式。
- 需要更快时，再逐步把 `batch-size` 提到 `2` 或 `4`，不要和在线流量一起盲目放大。

## LLM 路由

外部配置只保留一个模型来源：`LLM_MODEL`。

```env
LLM_MODEL=model-a,model-b,model-c
```

运行时会自动从 `LLM_MODEL` 生成 `chat` 与 `ingest` 两个模型池，并保留 least-inflight 选路、可重试错误熔断、pool 并发上限、retry budget、`chat` 预留槽位和 `ingest` 自适应并发窗口。默认规则：

- `chat` 使用 `LLM_MODEL` 全量列表，pool 上限最多 `6`，获取槽位超时 `3s`，最多重试 `1` 个其它 deployment。
- `ingest` 使用 `LLM_MODEL` 全量列表，pool 上限最多 `3`，获取槽位超时 `60s`，最多重试 `2` 个其它 deployment。
- 每个 deployment 默认 `max_inflight=1`，避免单个模型别名被并发打穿。
- 当同时存在 `chat` 与 `ingest` 池时，全局预算最多 `6`，并给 `chat` 预留最多 `2` 个槽位。
- `ingest` 池在容量大于等于 `2` 时启用自适应窗口，默认在 `2..3` 间根据成功率与长尾延迟上探或回落。

如果要拆分用途，只能从 `LLM_MODEL` 中选择子集和顺序：

```env
LLM_MODEL=model-a,model-b,model-c
CHAT_LLM_MODEL=model-a,model-b
INGEST_LLM_MODEL=model-c,model-a
```

`CHAT_LLM_MODEL` / `INGEST_LLM_MODEL` 中出现未列入 `LLM_MODEL` 的模型时，应用会在启动或构建 LLM 时直接报错。这样可以保证线上 `.env` 里只有一个“可用模型来源”，不会出现多个入口互相覆盖。

如需让不同 purpose 指向不同 gateway group，可继续使用：

```env
CHAT_LLM_API_BASE=http://chat-gateway.example.com/v1
INGEST_LLM_API_BASE=http://ingest-gateway.example.com/v1
```

旧的 `LLM_ROUTER_CONFIG` 与 `LLM_ROUTER_CONFIG_FILE` 已移除。若环境中仍设置这两个变量，应用会 fail-fast，提示改用 `LLM_MODEL` 与可选 purpose 子集变量。

如需观察真实流量下各 deployment 的表现，可临时设置：

```env
LLM_ROUTER_STATS_INTERVAL=8
```

模型池会按固定完成事件数输出一次摘要，包含每个 deployment 的累计请求数、成功数、失败数、可重试失败数、EWMA 延迟、熔断状态与最近错误。

错误处理语义（2026-10-24 起）：

- 可重试错误（超时、连接错误、429、5xx、空/畸形响应）会在 retry budget 内**自动换其它 deployment 重试**；永久性错误（401/402/403，或 400/404/422 命中永久 token）同样会在 retry budget 内先换 deployment，全部耗尽后才对外抛出；其余不可重试错误立即抛出。
- 内容校验失败只在异常本身可重试（空响应、JSON 解析失败等）时换 deployment；不可重试的 schema 校验错误（如 pydantic `ValidationError`）立即抛出，不再污染其余 deployment 的失败计数。
- 单模型池的 `retry_budget` 为 0，启动时输出 `failover disabled (retry_budget=0) pool=<purpose>` WARNING。
- 永久性故障（401/402/403，或 400/404/422 且报文命中 “no provider / does not exist / insufficient / authorization failed” 等）会把该 deployment 隔离（quarantine）至少 5 分钟，且其快速失败不会拉低选型 EWMA（避免坏渠道反而被优先选中）。
- 熔断器除“连续失败阈值”外还有失败率信号：失败得分按 `score = score*0.8 + 1` 累积、成功按 `score*0.8` 衰减，`score >= 2.5` 即熔断（约对应 50% 以上失败率）。
- 熔断冷却时间带 ±20% jitter；上游返回 `Retry-After` 时取 `max(cooldown_s, Retry-After)`（上限 300s）。
- API 边界：`/chat` 与 `/chat/lod` 在上游 429/5xx/超时时返回 503（透传 `Retry-After`），在上游 4xx 配置错误时返回 502；`/ingest` 与 `/ingest/text` 对暂时性分析失败返回 503、对永久性配置错误返回 502。Analyzer 不再重试 4xx 与池耗尽错误。

## 关联文档

- 维护者/代理协作规则与代码约束：`AGENTS.md`
