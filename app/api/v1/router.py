from fastapi import APIRouter

from app.modules.admin.router import invitations_router, organization_router
from app.modules.admin.router import router as admin_router
from app.modules.approaches.router import router as approaches_router
from app.modules.billing.router import router as billing_router
from app.modules.demo_requests.router import router as demo_requests_router
from app.modules.evidences.router import router as evidences_router
from app.modules.exports.router import router as exports_router
from app.modules.frameworks.router import router as frameworks_router
from app.modules.ingestion.router import jobs_router
from app.modules.ingestion.router import router as ingestion_router
from app.modules.signup.router import router as signup_router

router = APIRouter(prefix="/api/v1")
router.include_router(admin_router)
router.include_router(organization_router)
router.include_router(invitations_router)
router.include_router(approaches_router)
router.include_router(billing_router)
router.include_router(demo_requests_router)
router.include_router(evidences_router)
router.include_router(exports_router)
router.include_router(frameworks_router)
router.include_router(ingestion_router)
router.include_router(jobs_router)
router.include_router(signup_router)
