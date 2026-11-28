import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from dotenv import load_dotenv

# Ensure `pytest -q` (entrypoint script) can always import local `app` package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_CACHE_DIR = PROJECT_ROOT / "model_cache"
if MODEL_CACHE_DIR.exists():
    os.environ.setdefault("FASTEMBED_CACHE_PATH", str(MODEL_CACHE_DIR))

# 1. 加载 .env 提供模型等非 Qdrant 配置
load_dotenv(override=True)

# 2. 默认强制隔离测试与真实 Qdrant：不可达地址 + 独立集合名 + 短超时。
#    放在 load_dotenv 之后，确保 .env 中的生产地址不会泄进测试进程。
#    设置 QDRANT_TEST_URL 时改为走真实链路（仍使用测试集合名）。
os.environ["COLLECTION_NAME"] = "test-stupidsimplerag"
QDRANT_TEST_URL = os.getenv("QDRANT_TEST_URL", "").strip()
if QDRANT_TEST_URL:
    os.environ["QDRANT_URL"] = QDRANT_TEST_URL
else:
    os.environ["QDRANT_HOST"] = "127.0.0.1"
    os.environ["QDRANT_PORT"] = "1"
    os.environ["QDRANT_CLIENT_TIMEOUT"] = "1"
    os.environ.pop("QDRANT_URL", None)


@pytest.fixture
def client():
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client
