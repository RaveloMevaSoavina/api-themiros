from typing import Annotated
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, Request, Response

from app.api.dependencies import CurrentUser, get_current_user, get_optional_user
from app.core.config import Settings, get_settings
from app.infrastructure.supabase import SupabaseGateway
from app.modules.admin.repository import AdminRepository
from app.modules.admin.schemas import (
    InvitationAcceptRequest,
    InvitationAcceptResult,
    InvitationPreview,
    InvitationRequest,
    InvitationResult,
    InvitationTokenRequest,
    OrganizationInvitationRequest,
    ProfileCreateRequest,
    ProfileCreateResult,
)
from app.modules.admin.service import (
    InvitationAcceptanceService,
    InvitationService,
    ProfileService,
    TeamService,
)
from app.modules.demo_requests.notifier import ResendNotifier

router = APIRouter(prefix="/admin", tags=["admin"])
# Actions de l'administrateur d'une organisation, depuis le dashboard.
organization_router = APIRouter(prefix="/organization", tags=["organization"])
# Page publique d'acceptation d'une invitation.
invitations_router = APIRouter(prefix="/invitations", tags=["invitations"])


def get_invitation_service(
    request: Request, settings: Annotated[Settings, Depends(get_settings)]
) -> InvitationService:
    client: httpx.AsyncClient = request.app.state.http_client
    return InvitationService(
        AdminRepository(SupabaseGateway(settings, client)),
        ResendNotifier(client, settings.resend_api_key)
        if settings.resend_api_key
        else None,
        sender=settings.invitation_mail_from
        or settings.signup_mail_from
        or settings.demo_request_mail_from,
        reply_to=settings.invitation_reply_to or settings.signup_reply_to,
        dashboard_url=settings.dashboard_url,
        ttl_days=settings.invitation_ttl_days,
    )


def get_team_service(
    request: Request, settings: Annotated[Settings, Depends(get_settings)]
) -> TeamService:
    client: httpx.AsyncClient = request.app.state.http_client
    return TeamService(AdminRepository(SupabaseGateway(settings, client)))


def get_acceptance_service(
    request: Request, settings: Annotated[Settings, Depends(get_settings)]
) -> InvitationAcceptanceService:
    client: httpx.AsyncClient = request.app.state.http_client
    return InvitationAcceptanceService(
        AdminRepository(SupabaseGateway(settings, client))
    )


def get_profile_service(
    request: Request, settings: Annotated[Settings, Depends(get_settings)]
) -> ProfileService:
    client: httpx.AsyncClient = request.app.state.http_client
    return ProfileService(AdminRepository(SupabaseGateway(settings, client)))


@router.post(
    "/profiles",
    response_model=ProfileCreateResult,
    status_code=201,
    responses={
        401: {"description": "Missing or invalid Supabase JWT"},
        403: {"description": "Not a platform administrator"},
        409: {"description": "An account already uses this address"},
    },
)
async def create_profile(
    payload: ProfileCreateRequest,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[ProfileService, Depends(get_profile_service)],
) -> ProfileCreateResult:
    """Crée un compte avec mot de passe, sans e-mail, dans une organisation."""
    return await service.create(payload, user)


@router.post("/profiles/{profile_id}/archive", status_code=204)
async def archive_profile(
    profile_id: UUID,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[ProfileService, Depends(get_profile_service)],
) -> Response:
    """Archive un compte : il ne peut plus se connecter, rien n'est effacé."""
    await service.archive(profile_id, user)
    return Response(status_code=204)


# POST et non DELETE : le CORS de l'API n'autorise que GET et POST.
@router.post(
    "/profiles/{profile_id}/delete",
    status_code=204,
    responses={409: {"description": "The account authored data: archive it"}},
)
async def delete_profile(
    profile_id: UUID,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[ProfileService, Depends(get_profile_service)],
) -> Response:
    """Supprime définitivement un compte qui n'a produit aucune donnée."""
    await service.delete(profile_id, user)
    return Response(status_code=204)


@router.post("/profiles/{profile_id}/restore", status_code=204)
async def restore_profile(
    profile_id: UUID,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[ProfileService, Depends(get_profile_service)],
) -> Response:
    await service.restore(profile_id, user)
    return Response(status_code=204)


@router.post(
    "/invitations",
    response_model=InvitationResult,
    status_code=201,
    responses={
        401: {"description": "Missing or invalid Supabase JWT"},
        403: {"description": "Not a platform administrator"},
        409: {"description": "Already invited or in another organization"},
    },
)
async def create_invitation(
    payload: InvitationRequest,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[InvitationService, Depends(get_invitation_service)],
) -> InvitationResult:
    """Invite une personne dans une organisation et, au choix, ses espaces."""
    return await service.invite(payload, user)


@router.post("/invitations/{invitation_id}/resend", response_model=InvitationResult)
async def resend_invitation(
    invitation_id: UUID,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[InvitationService, Depends(get_invitation_service)],
) -> InvitationResult:
    return await service.resend(invitation_id, user)


@router.post("/invitations/{invitation_id}/revoke", status_code=204)
async def revoke_invitation(
    invitation_id: UUID,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[InvitationService, Depends(get_invitation_service)],
) -> Response:
    await service.revoke(invitation_id, user)
    return Response(status_code=204)


@organization_router.post(
    "/invitations",
    response_model=InvitationResult,
    status_code=201,
    responses={
        401: {"description": "Missing or invalid Supabase JWT"},
        403: {"description": "Not an administrator of an organization"},
        409: {"description": "Already invited, member, or in another organization"},
    },
)
async def invite_collaborator(
    payload: OrganizationInvitationRequest,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[InvitationService, Depends(get_invitation_service)],
) -> InvitationResult:
    """Invite un collaborateur dans l'organisation de l'appelant, avec un
    rôle, sur tous ses espaces (présents et à venir)."""
    return await service.invite_to_organization(payload, user)


@invitations_router.post(
    "/preview",
    response_model=InvitationPreview,
    responses={404: {"description": "Unknown or replaced link"}},
)
async def preview_invitation(
    payload: InvitationTokenRequest,
    service: Annotated[InvitationAcceptanceService, Depends(get_acceptance_service)],
) -> InvitationPreview:
    """Sans authentification : ce que la page d'acceptation affiche."""
    return await service.preview(payload.token)


@invitations_router.post(
    "/accept",
    response_model=InvitationAcceptResult,
    responses={
        403: {"description": "Signed in with another address"},
        404: {"description": "Unknown or replaced link"},
        409: {"description": "Already accepted, or an account exists: sign in"},
        410: {"description": "Revoked or expired"},
    },
)
async def accept_invitation(
    payload: InvitationAcceptRequest,
    user: Annotated[CurrentUser | None, Depends(get_optional_user)],
    service: Annotated[InvitationAcceptanceService, Depends(get_acceptance_service)],
) -> InvitationAcceptResult:
    """Crée le compte (ou prend le compte connecté) puis le rattache à
    l'organisation, avec son rôle et ses espaces."""
    return await service.accept(payload, user)


@organization_router.post(
    "/invitations/{invitation_id}/resend", response_model=InvitationResult
)
async def resend_collaborator_invitation(
    invitation_id: UUID,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[InvitationService, Depends(get_invitation_service)],
) -> InvitationResult:
    """Nouveau lien par Resend ; l'ancien cesse de fonctionner."""
    return await service.resend_for_organization(invitation_id, user)


@organization_router.post("/invitations/{invitation_id}/revoke", status_code=204)
async def revoke_collaborator_invitation(
    invitation_id: UUID,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[TeamService, Depends(get_team_service)],
) -> Response:
    await service.revoke_invitation(invitation_id, user)
    return Response(status_code=204)


@organization_router.post("/members/{profile_id}/block", status_code=204)
async def block_member(
    profile_id: UUID,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[TeamService, Depends(get_team_service)],
) -> Response:
    """Plus de connexion possible ; rien n'est effacé."""
    await service.block(profile_id, user)
    return Response(status_code=204)


@organization_router.post("/members/{profile_id}/unblock", status_code=204)
async def unblock_member(
    profile_id: UUID,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[TeamService, Depends(get_team_service)],
) -> Response:
    await service.unblock(profile_id, user)
    return Response(status_code=204)


# POST et non DELETE : le CORS de l'API n'autorise que GET et POST.
@organization_router.post(
    "/members/{profile_id}/delete",
    status_code=204,
    responses={409: {"description": "The member authored data: block instead"}},
)
async def delete_member(
    profile_id: UUID,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[TeamService, Depends(get_team_service)],
) -> Response:
    """Suppression définitive d'un membre qui n'a produit aucune donnée."""
    await service.delete(profile_id, user)
    return Response(status_code=204)
