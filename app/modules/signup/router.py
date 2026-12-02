from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.infrastructure.supabase import SupabaseGateway
from app.modules.demo_requests.guard import (
    AbuseGuard,
    client_ip,
    client_key,
    too_many,
)
from app.modules.demo_requests.notifier import ResendNotifier
from app.modules.signup.repository import SignupRepository
from app.modules.signup.schemas import SignupPayload, SignupReceipt
from app.modules.signup.service import SignupService

PATH = "/api/v1/signup"

router = APIRouter(prefix="/signup", tags=["signup"])


def get_signup_service(
    request: Request, settings: Annotated[Settings, Depends(get_settings)]
) -> SignupService:
    client: httpx.AsyncClient = request.app.state.http_client
    return SignupService(
        SignupRepository(SupabaseGateway(settings, client)),
        ResendNotifier(client, settings.resend_api_key)
        if settings.resend_api_key
        else None,
        sender=settings.signup_mail_from or settings.demo_request_mail_from,
        reply_to=settings.signup_reply_to,
        dashboard_url=settings.dashboard_url,
        blocked_domains=settings.signup_extra_blocked_domains,
    )


def get_signup_guard(request: Request) -> AbuseGuard:
    return request.app.state.signup_guard


@router.post(
    "",
    response_model=SignupReceipt,
    status_code=202,
    responses={
        413: {"description": "Body larger than 16 KiB"},
        422: {"description": "Invalid field, or disposable e-mail domain"},
        429: {"description": "Too many attempts, or address blocked"},
        503: {"description": "Signup not configured, or e-mail not sent"},
    },
)
async def signup(
    payload: SignupPayload,
    request: Request,
    service: Annotated[SignupService, Depends(get_signup_service)],
    guard: Annotated[AbuseGuard, Depends(get_signup_guard)],
) -> SignupReceipt | JSONResponse:
    """Page /signup du dashboard : aucune authentification. Crée
    l'organisation et son administrateur, puis envoie l'e-mail de
    confirmation. 202 aussi pour une adresse déjà inscrite."""
    if payload.website:
        # Robot : banni, mais il reçoit un succès et n'apprend rien.
        guard.ban(client_key(client_ip(request)), reason="signup honeypot")
        return SignupReceipt()

    retry_after = guard.global_retry_after()
    if retry_after is not None:
        return too_many("SIGNUP_GLOBAL_LIMIT", retry_after)

    if await service.signup(payload):
        guard.record_stored()
    return SignupReceipt()
