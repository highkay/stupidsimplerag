# AGENTS.md

本文件面向维护者与代码代理，描述 **当前仓库真实实现**、关键约束与改动时的联动检查点。

## 1. 项目定位

`stupidsimplerag` 是一个单机高性能 RAG 服务，核心策略是：

- 入库阶段重处理：LLM 提取摘要/表格叙述/关键词，构建富语义切片。
- 查询阶段轻逻辑：混合检索 + 可选 Rerank + 应用层过滤与时间衰减。

## 2. 实际运行架构

1. 接入层（`app/main.py`）
- FastAPI API + HTMX/Jinja2 控制台。
- `TTLCache(maxsize=1000, ttl=3600)` 做查询缓存。

2. 计算层
- `app/ingest.py`：文档分析、切分、metadata 注入。
- `app/core.py`：Embedding/Rerank/Qdrant 初始化与检索链路。

3. 存储层
- Qdrant 单集合（Dense: `text-dense`；Sparse: BM42）。
- 自动创建 payload index：`date_numeric`、`doc_hash`、`scope`、`filename`、`keyword_list`。已存在的索引原样保留（即使配置不同，如手工建的 `prefix: true`），创建失败只记 WARNING，不中断启动。

4. 模型层
- LLM/Embedding/Rerank 均走 OpenAI 兼容协议。
- 自托管 embedding 推荐通过独立 `llama.cpp` Vulkan 服务接入，不与主 API 镜像混装；Jina retrieval 场景可通过 `EMBEDDING_QUERY_PREFIX` / `EMBEDDING_DOCUMENT_PREFIX` 启用 query/document 前缀。
- Rerank 同时支持 `/rerank` endpoint 与 `/chat/completions` 风格。

## 3. 代码地图（按职责）

- `app/__init__.py`
  - 自动加载 `.env`。
  - 初始化日志桥接（`configure_logging`）。

- `app/main.py`
  - API 路由：`/health`、`/ingest`、`/ingest/batch`、`/ingest/text`、`/grounding/query`、`/chat`、`/chat/lod`、`/documents`。
  - UI 路由：`/`、`/ui/upload`、`/ui/upload/batch`、`/ui/chat`、`/ui/grounding`、`/ui/documents/manage`、`/ui/documents`。
  - 关键行为：缓存键构造、重试策略、成功入库后缓存失效、`scope` 归一化、按 `(filename, scope)` 删除重建、同文档 in-flight ingest 合并/串行化、`force_update` 快路径（相同 `doc_hash` + 完整 chunk + 相同 `pipeline_version` 时跳过重算）、HTMX 入口。

- `app/ingest.py`
  - `compute_doc_hash(content)`（SHA256）。
  - `analyze_document()`：LLM 返回 `LLMAnalysis`。
  - `process_file()`：先按语义 block 预处理，再按文档规模/区块类型自适应切片并写 metadata（含 grounding 所需文档摘要与区域标签）。

- `app/core.py`
  - Embedding 封装（OpenAI 原生 + fallback 到兼容 REST）。
  - `APIReranker`（双协议 + 重试 + 同步/异步）：仅网络错误与 429/5xx 重试，4xx 直接降级。
  - Qdrant store 首次使用时惰性初始化（`_get_vector_store()`），导入 `app.core` 不连接 Qdrant。
  - `get_query_engine()`：统一组装过滤器与后处理器链。
  - Qdrant 文档管理：`adoc_exists`、`get_doc_pipeline_state`、`delete_nodes_by_filename`、`delete_nodes_by_doc_hashes`、`delete_nodes_from_chunk_index`、`list_all_documents`。
  - 独立 grounding 查询：单文档 chunks 拉取、候选项命中分类、可选 rerank 精排。

- `app/models.py`
  - `ChatRequest` / `ChatResponse` / `IngestResponse` / `DocumentInfo` / `TextIngestRequest` / `LLMAnalysis` / `Grounding*`。

- `app/preprocess.py`
  - 文档分区 helper：确定性切分 `title/body/qa/appendix_list/appendix_table`。

- `app/openai_utils.py`
  - API key/base 分派逻辑。
  - `LLM_MODEL` 是唯一可用模型来源；`CHAT_LLM_MODEL` / `INGEST_LLM_MODEL` 只能从中选择子集和顺序。
  - `build_llm()` / `GatewayRoutedLLM` 会从环境自动生成 `chat` / `ingest` purpose 分池，支持 least-inflight、熔断，以及内部 scheduler（全局并发预算 / 预留槽位 / 自适应 pool limit）。
  - failover 语义：可重试错误与永久性错误都在 retry budget 内换 deployment；内容校验只在异常可重试时换 deployment。单模型池 `retry_budget=0` 启动时输出 WARNING。

- `app/utils.py`
  - 文件名日期提取：时间戳、`YYYYMMDD`、`MMDD`、两位年份兜底。
  - 兼容 `NodeWithScore` metadata 访问。

- 运维脚本
  - `offline_ingest.py`：离线递归入库与进度跟踪。
  - `scripts/refresh_regression_fixtures.py`：只读滚动 Qdrant，刷新 grounding 回归 fixture。
  - `reset_qdrant.py`：危险重置集合。
- `preload_models.py`：预下载 FastEmbed 稀疏模型。
- `Dockerfile`：使用 BuildKit cache mount 缓存 `apt`、`pip` 与 FastEmbed 构建依赖；构建期默认从 `HF_ENDPOINT` 下载 BM42 到镜像内 `model_cache`，不依赖本地 `model_cache`。
- `docker-compose.llama-embedding.yml`：可选覆盖文件，增加独立 `llama.cpp` Embedding 服务，默认运行 `ghcr.io/highkay/stupidsimplerag:${API_IMAGE_TAG:-llama-embedding}`，不会从当前 checkout 自动构建 `api` 镜像，并把 API 切到 1024 维自托管检索栈。
- 生产部署：基础栈 `/mnt/stupidsimplerag/docker-compose.yml` + 运维者家目录的 `~/stupidsimplerag-ops/deploy-override.yml`（40 位 sha tag）与 `host-override.yml`（资源边界）；完整步骤与防回退约束见 `README.md` 的“生产部署”一节。

## 4. API 合同（当前实现）

### 4.1 健康检查

1. `GET /health`
- 轻量存活检查，仅返回 `{"status": "ok"}`，供 Docker healthcheck / 负载均衡探测使用。

### 4.2 入库

1. `POST /ingest`
- `multipart/form-data`：`file` + 可选 `force_update`、`scope`。
- 支持 `.md` / `.txt`。
- 可选 header：`X-File-Mtime`（Unix 秒/毫秒 或 ISO）。
- 若无可解析 `X-File-Mtime` 且文件名无日期，默认使用应用时区当天日期（`APP_TIMEZONE`，回退 `TZ`，默认 `Asia/Shanghai`），与 `/ingest/text` 一致。

2. `POST /ingest/batch`
- `files` 多文件上传。
- 受 `BATCH_MAX_FILES` 与 `BATCH_INGEST_CONCURRENCY` 约束。
- 日期默认规则与 `/ingest` 相同（当天日期）。

3. `POST /ingest/text`
- JSON：`content`、可选 `filename`、`force_update`、`scope`。
- 若无可解析 `X-File-Mtime`，默认使用应用时区当天日期（`APP_TIMEZONE`，回退 `TZ`，默认 `Asia/Shanghai`）。

入库响应模型统一为 `IngestResponse`：

```json
{
  "status": "ok|skipped|error",
  "chunks": 12,
  "filename": "example.md",
  "doc_hash": "...",
  "scope": "reports/2025",
  "error": null,
  "reused": false
}
```

`force_update=true` 时，若 `(filename, scope)` 下已存在相同 `doc_hash`、`chunk_index` 从 0 连续完整、且所有切片的 `pipeline_version` 都等于当前 `PIPELINE_VERSION`，则跳过 LLM 分析、切分、embedding 与删除，返回 `status=ok`、`reused=true`、`chunks=现有切片数`；旧数据缺 `pipeline_version` 或版本不一致时全量重算。

替换语义（`force_update` 非快路径）：

- 插入前扫描 `(filename, scope)` 的现有切片，记录旧 `doc_hash` 集合与各 hash 的 `chunk_index`；插入成功后只删除该旧 hash 集合（不再按 filename + 排除当前 hash 删除，避免跨 worker 并发写入的新版本被误删）。
- `doc_hash` 未变但新切片数 M 小于旧尾部时，删除同一 `doc_hash` 下 `chunk_index >= M` 的残留。
- 切分不出任何切片：删除旧文档并返回 `status=error`、`chunks=0`。
- 旧版本清理失败（新版本已写入）：返回 `503`，`detail` 带 `status=partial_write` / `partial_write=true`。
- 所有入口（`/ingest`、`/ingest/batch`、`/ingest/text`）使用同一 `content.strip()` 归一化后再计算 `doc_hash`。

### 4.3 查询

1. `POST /grounding/query`
- 独立于 `/chat` 的结构化 grounding API。
- 输入：单篇文档选择器（`doc_hash` 优先，或 `filename + scope`）+ 一组 `candidates[]`。
- 输出：文档摘要、逐候选项 `relevance_tier/source_zone/source_reason/excerpts/candidate_brief`，响应顶层含 `rerank_degraded`。
- `skip_rerank=true` 时仍可完全工作。
- tier 判定：`title/body/qa` 中任一显式命中（含法定全称）时不会降为 `list_only`；旧数据中被误标为 appendix 的正文块按内容重新认定为正文证据；生成式股票短称在正文和附录都要求上下文词。
- 候选数受 `GROUNDING_MAX_CANDIDATES`（默认 `50`）限制，超出抛 `ValueError`→400；候选在 `GROUNDING_CONCURRENCY`（默认 `4`）信号量下并行处理，结果顺序与输入一致。

1. `POST /chat`
- 过滤维度：日期范围、filename 精确、filename_contains 模糊、`keywords_any/all`、`scope`。
- `keywords_any/all` 匹配 `keywords/keyword_list`；`strong/moderate/weak` 兼容 `high/medium/low`。已知行为 D18：带关键词过滤时 `scope`/`filename` 标签 token 不参与匹配，见 §5。
- `skip_rerank`：跳过重排。
- `skip_generation`：只跑检索，回答由切片拼接兜底；检索失败与生成失败使用同一错误映射。
- 错误映射：上游 LLM 429/5xx/超时 → 503（透传 `Retry-After`）；上游 4xx 配置错误 → 502；池耗尽 → 503。`/chat/lod` 一致。
- 查询缓存：成功结果写入 TTLCache（1h）；`rerank_degraded=true` 的降级结果不写缓存，避免把降级排序固化到 TTL 内。

2. `POST /chat/lod`
- 两阶段：L1 选 Top 文档（仅检索，不重排）-> L2 仅在这些文档内检索并生成（LOD 请求唯一的重排阶段）。
- `skip_rerank` / `skip_generation` 与 `/chat` 一致透传；`skip_generation=true` 时 L2 只检索，回答由切片拼接兜底。
- `rerank_degraded` 返回 L2 重排的真实降级状态，不是固定值。
- 过滤维度与 `/chat` 对齐：L2 会保留日期、filename_contains、keywords 与 scope 过滤，并按 L1 选中的精确 `(filename, scope)` 对过滤（无 scope 文档用 payload 缺失匹配）。
- 当前不接入缓存。

### 4.4 文档管理

- `GET /documents`：按 `(filename, scope)` 聚合并返回 chunk 数；支持 `limit=1..1000` 与 `search`。
- `DELETE /documents/{filename}`：支持可选查询参数 `scope`；未传时仅删除无 scope 文档，并清缓存。

## 5. 检索与排序流水线

`get_query_engine()` 组装顺序：

1. Qdrant metadata filter
- `date_numeric` 范围过滤
- `filename` 精确匹配
- `filename_contains` 文本匹配（不区分大小写）
- `scope` 精确匹配
- `keyword_list`：`keywords_any` 生成单个 `IN`（MatchAny）条件；`keywords_all` 生成逐关键词 `EQ` 条件（AND 语义）。仅关键词非空时添加。
- 已知行为 D18（刻意保留，本轮不扩检索语义）：关键词预过滤命中 `keyword_list` 后，`KeywordFilterPostprocessor` 虽然还会从 `scope`/`filename` 抽取标签 token，但 Qdrant 已把 `keyword_list` 不匹配的切片排除，这些 token 无法把任何切片救回，属于不可达分支；不带关键词时该后处理器直接放行。因此对外契约是：`keywords_any/all` 只匹配 `keyword_list`。
- `doc_identities`（LOD 二阶段：按 L1 选中的精确 `(filename, scope)` 对构造 OR-of-AND 过滤，无 scope 文档用 `IS_EMPTY` 匹配，避免 filenames×scopes 交叉泄漏）

2. Postprocessor 链（按顺序）
- `ContentFilterPostprocessor`
- `KeywordFilterPostprocessor`
- `TimeDecayPostprocessor`
- `APIReranker`（可跳过）

## 6. Metadata 约束（切片入库）

`process_file()` 生成节点 metadata 字段：

- `filename`
- `date`（`YYYY-MM-DD`）
- `date_numeric`（`YYYYMMDD` 整数）
- `doc_hash`
- `doc_summary`
- `keywords`（逗号拼接）
- `keyword_list`（数组）
- `original_text`
- `section_type`
- `section_order`
- `block_index`
- `chunk_index`
- `heading_path`
- `is_list_zone`
- `is_qa_zone`
- `pipeline_version`（当前 `PIPELINE_VERSION` 整数；`force_update` 快路径判定用）
- `scope`（可选）

补充：`_node_to_source()` 会从节点 metadata 显式回填 `scope` 到 `SourceItem.scope`；
若节点无该字段则返回 `null`。
补充：`app/core.py` 的 `_chunk_to_blocks()` 优先信任入库 payload 的 `section_type` / `is_list_zone`；
仅当 payload 缺少这些字段时才用 `app/preprocess.py` 的启发式重新分区。
补充：节点 ID 会纳入 `scope`，避免相同内容跨 scope 写入时冲突。

## 7. 环境变量（代码中实际读取）

1. 模型与协议
- `LLM_MODEL`, `OPENAI_API_KEY`, `OPENAI_API_BASE`
- `CHAT_LLM_MODEL`, `INGEST_LLM_MODEL`
- `CHAT_LLM_API_BASE`, `CHAT_LLM_API_KEY`, `INGEST_LLM_API_BASE`, `INGEST_LLM_API_KEY`
- `LLM_ROUTER_STATS_INTERVAL`
- `EMBEDDING_MODEL`, `EMBEDDING_API_KEY`, `EMBEDDING_API_BASE`, `EMBEDDING_DIM`, `EMBEDDING_TIMEOUT`
- `EMBEDDING_QUERY_PREFIX`, `EMBEDDING_DOCUMENT_PREFIX`
- `RERANK_API_URL`, `RERANK_API_BASE`, `RERANK_API_KEY`, `RERANK_MODEL`, `RERANK_TIMEOUT`, `RERANK_RETURN_DOCUMENTS`

补充：`LLM_ROUTER_CONFIG` / `LLM_ROUTER_CONFIG_FILE` 已移除；代码只会读取它们用于 fail-fast，不能再作为配置入口。

2. 检索策略
- `TOP_K_RETRIEVAL`, `TOP_N_RERANK`, `FINAL_TOP_K`, `SPARSE_TOP_K`, `TIME_DECAY_RATE`, `RERANK_MAX_INPUT_NODES`
- `HYBRID_FUSION_MODE`（默认 `relative_score`；`rrf` 启用 Reciprocal Rank Fusion，opt-in，rank-based 融合，忽略 alpha）、`RRF_K`（默认 `60`，RRF rank 平滑常数）

3. 并发/重试/批处理
- `LLM_CONTEXT_WINDOW`, `LLM_CONCURRENCY`, `LLM_MAX_RETRIES`, `LLM_RETRY_BACKOFF`
- `INGEST_ANALYSIS_CHAR_LIMIT`（默认 `8000`；入库 LLM 分析上下文字符上限，超过时 head+tail 窗口裁剪，保证文末名单/附录进入分析上下文）
- `EMBEDDING_MAX_RETRIES`, `EMBEDDING_RETRY_BACKOFF`, `EMBEDDING_CONCURRENCY`, `EMBEDDING_REQUEST_BATCH_SIZE`
- `RERANK_MAX_RETRIES`, `RERANK_RETRY_BACKOFF`
- `INSERT_BATCH_SIZE`, `INGEST_INSERT_MAX_RETRIES`, `INGEST_INSERT_RETRY_BACKOFF`
- `QUERY_MAX_RETRIES`, `QUERY_RETRY_BACKOFF`
- `BATCH_INGEST_CONCURRENCY`, `BATCH_MAX_FILES`
- `DOCUMENT_LIST_COUNT_CONCURRENCY`, `DOCUMENT_LIST_MAX_POINTS_TO_SCAN`
- `GROUNDING_MAX_CANDIDATES`（默认 `50`；grounding 候选数上限，超出抛 ValueError→400）
- `GROUNDING_CONCURRENCY`（默认 `4`；grounding 候选并行处理信号量）
- `RAG_API_BASE`（`offline_ingest.py` 的 `--api-base` 默认值，默认 `http://localhost:8000`）
- `offline_ingest.py` CLI 额外支持 `--delay-seconds`，用于低负载慢速回填

4. Qdrant
- `QDRANT_HOST`, `QDRANT_PORT`, `QDRANT_HTTPS`, `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_CLIENT_TIMEOUT`, `COLLECTION_NAME`
- `QDRANT_TEST_URL`（仅 `test/conftest.py` 读取；设置后写入 `QDRANT_URL` 并启用 `test/test_api.py`，否则强制隔离到 `127.0.0.1:1`）

5. Docker / 端口 / 自托管 Embedding
- `API_PUBLIC_PORT`, `QDRANT_PUBLIC_PORT`, `API_IMAGE_TAG`, `EMBEDDING_PUBLIC_PORT`
- `GUNICORN_WORKERS`, `GUNICORN_THREADS`
- `EMBEDDING_GGUF_HOST_PATH`, `EMBEDDING_GGUF_FILE`, `EMBEDDING_CONTEXT_WINDOW`, `EMBEDDING_SERVER_BATCH`, `EMBEDDING_SERVER_PARALLEL`, `EMBEDDING_UBATCH`, `EMBEDDING_THREADS_BATCH`, `EMBEDDING_MAX_INPUT_TOKENS`
- `SELF_HOSTED_EMBEDDING_MODEL`, `SELF_HOSTED_EMBEDDING_DIM`, `EMBEDDING_COLLECTION_NAME`
补充：当前 Vulkan 自托管 Embedding 默认推荐 `EMBEDDING_SERVER_BATCH=1024`、`EMBEDDING_SERVER_PARALLEL=2`、`EMBEDDING_UBATCH=1024`、`EMBEDDING_THREADS_BATCH=8`，并配合 `EMBEDDING_MAX_INPUT_TOKENS≈3500` 做入库前准入。

6. Sparse 模型缓存
- `FASTEMBED_CACHE_PATH`, `FASTEMBED_SPARSE_MODEL`

7. 日志
- `APP_LOG_LEVEL`（优先）
- `LOG_LEVEL`

8. 时区
- `APP_TIMEZONE`（应用时区，默认 `Asia/Shanghai`）
- `TZ`（容器/系统时区，建议与 `APP_TIMEZONE` 一致）

## 8. 测试现状

`pytest -q --ignore=test/test_api.py` 为 257 项 mock/隔离套件；`test/test_api.py` 需 `QDRANT_TEST_URL` 才启用。

- `test/test_features_scope.py`：scope 透传/去重、文档列表与 scoped 删除、LOD 路由。
- `test/test_embedding_service.py`、`test/test_embedding_budget.py`：embedding 前缀与兼容客户端初始化、入库 token 预算与批处理。
- `test/test_grounding.py`、`test/test_grounding_regression.py`：grounding 请求/响应与新 metadata；生产回归 fixture（6 篇文档 + 1 个缺失样本）的 tier 与 404 语义，覆盖 skip_rerank 两种模式。
- `test/test_preprocess_zoning.py`：分区启发式与入库/查询分区契约。
- `test/test_ingest_chunking.py`、`test/test_ingest_llm_parsing.py`：切分与 LLM 响应解析。
- `test/test_ingest_pipeline_version.py`：`force_update` 流水线版本快路径与 `pipeline_version` metadata。
- `test/test_ingest_dedupe.py`：同文档 in-flight 合并、串行化与锁回收。
- `test/test_ingest_replacement.py`：空产出清理、收缩尾部裁剪、入口 hash 一致、旧 hash 集合精确删除、删除失败 503。
- `test/test_chat_lod_contract.py`：`/chat` 降级不缓存、LOD 透传与真实 `rerank_degraded`、L2 `(filename, scope)` 精确过滤。
- `test/test_main_capacity.py`：main 容量/scheduler 行为。
- `test/test_llm_router.py`：模型池路由、failover 与校验失败计数。
- `test/test_infra_error_mapping.py`：基础设施故障的 503 终态映射。
- `test/test_observability_logs.py`：ingest 阶段耗时与 grounding 请求日志信号。
- `test/test_rerank_degraded.py`：rerank 降级标志与 `rerank_degraded` 字段。
- `test/test_retry_jitter.py`：各重试层退避抖动。
- `test/test_rrf_fusion.py`：RRF 融合模式。
- `test/test_payload_index.py`：payload index 失败可见、已存在索引不降级重建。
- `test/test_qdrant_isolation.py`：导入期不依赖 Qdrant、惰性 store 初始化缓存与测试环境隔离。
- `test/test_reset_qdrant.py`：集合重建。
- `test/test_audit_collection.py`：对账脚本。
- `test/test_offline_ingest.py`：离线批量入库脚本的批次结果处理。
- `test/test_ui_console.py`：UI 控制台路由与响应模型。
- `test/test_api.py`：真实链路测试（依赖外部模型服务与 Qdrant）；默认跳过，设置 `QDRANT_TEST_URL` 后启用。
- `test/conftest.py`：加载 `.env` 后强制 `QDRANT_HOST=127.0.0.1`、`QDRANT_PORT=1`、`COLLECTION_NAME=test-stupidsimplerag`；未设置 `QDRANT_TEST_URL` 时清除 `QDRANT_URL`。

## 9. 文档维护约束

修改以下内容时必须同步更新 `README.md` + 本文件：

1. API 路由签名/字段变更。
2. metadata 字段增删。
3. 环境变量新增、默认值变更、重试策略变更。
4. Docker 启动方式、端口映射、镜像名变更。
5. 脚本 CLI 参数变更。

## 10. 典型改动检查清单

1. 改检索链路：确认 `/chat` 与 `/chat/lod` 行为一致性。
2. 改入库链路：确认 `force_update`、`doc_hash` 去重、缓存清理未回归。
3. 改过滤逻辑：补 `keywords_any/all`、`scope` 相关测试，并确认文档管理接口仍按 `(filename, scope)` 安全工作。
4. 改 grounding：确认 `/grounding/query` 仍独立于 `/chat`，并覆盖 `body_grounded / relation_grounded / list_only / not_found`。
5. 改配置项：补 `.env.example` 与 README 对应说明。
