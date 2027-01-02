from fastapi import APIRouter

from mlp_api.serving.documents import routes as documents
from mlp_api.serving.endpoints import routes as endpoints
from mlp_api.serving.harnesses import routes as harnesses
from mlp_api.serving.judge import routes as judge
from mlp_api.serving.router import routes as decision_router

router = APIRouter(tags=["serving"])
for part in (endpoints, documents, harnesses, decision_router, judge):
    router.include_router(part.router)
