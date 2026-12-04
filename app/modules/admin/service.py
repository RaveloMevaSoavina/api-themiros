"""Invitations du backoffice.

Ordre : l'invitation est d'abord enregistrée (la base refuse une adresse
déjà invitée ou rattachée à une autre organisation), puis GoTrue envoie le
lien en créant le compte, puis le compte est rattaché à l'organisation et
aux espaces choisis. Si l'envoi échoue, l'invitation enregistrée est
retirée : le backoffice ne montre pas une invitation que personne n'a reçue.
"""

import logging
from contextlib import suppress
from uuid import UUID

from app.api.dependencies import CurrentUser
from app.core.errors import ApiError
from app.modules.admin.repository import AdminRepository
from app.modules.admin.schemas import (
    Delivery,
    InvitationRequest,
    InvitationResult,
    OrganizationInvitationRequest,
    ProfileCreateRequest,
    ProfileCreateResult,
)

logger = logging.getLogger(__name__)


class InvitationService:
    def __init__(
        self, repository: AdminRepository, *, redirect_to: str | None = None
    ) -> None:
        self._repository = repository
        self._redirect_to = redirect_to

    async def invite(
        self, request: InvitationRequest, user: CurrentUser
    ) -> InvitationResult:
        await self._require_platform_admin(user)
        created = await self._repository.create_invitation(request, token=user.token)
        return await self._send_created(created)

    async def invite_to_organization(
        self, request: OrganizationInvitationRequest, user: CurrentUser
    ) -> InvitationResult:
        """Depuis le dashboard : la base vérifie que l'appelant administre
        son organisation et ouvre à l'invité tous les espaces de celle-ci."""
        created = await self._repository.create_organization_invitation(
            request, token=user.token
        )
        return await self._send_created(created)

    async def _send_created(self, created: dict) -> InvitationResult:
        invitation_id = UUID(created["id"])
        try:
            delivery = await self._deliver(
                invitation_id,
                created["email"],
                created.get("full_name"),
                confirmed=bool(created["confirmed"]),
                existing=bool(created["existing_user"]),
            )
        except ApiError:
            with suppress(ApiError):
                await self._repository.discard_invitation(invitation_id)
            raise
        return InvitationResult(id=invitation_id, delivery=delivery)

    async def resend(self, invitation_id: UUID, user: CurrentUser) -> InvitationResult:
        await self._require_platform_admin(user)
        invitation = await self._repository.invitation(invitation_id, token=user.token)
        if invitation["status"] != "pending":
            raise ApiError(
                status_code=409,
                code="INVITATION_NOT_PENDING",
                detail="Seule une invitation en attente se renvoie",
                context={"status": invitation["status"]},
            )
        delivery = await self._deliver(
            invitation_id,
            invitation["email"],
            invitation.get("full_name"),
            confirmed=bool(invitation["confirmed"]),
            existing=invitation.get("user_id") is not None,
        )
        return InvitationResult(id=invitation_id, delivery=delivery)

    async def revoke(self, invitation_id: UUID, user: CurrentUser) -> None:
        await self._require_platform_admin(user)
        revoked = await self._repository.revoke_invitation(
            invitation_id, token=user.token
        )
        # Le compte n'existait que par l'invitation et ne s'est jamais
        # connecté : il disparaît avec elle.
        if revoked.get("delete_user") and revoked.get("user_id"):
            await self._repository.delete_user(str(revoked["user_id"]))

    async def _deliver(
        self,
        invitation_id: UUID,
        email: str,
        full_name: str | None,
        *,
        confirmed: bool,
        existing: bool,
    ) -> Delivery:
        if not confirmed:
            sent = await self._repository.send_invite(
                email, full_name=full_name, redirect_to=self._redirect_to
            )
            if sent is not None:
                await self._repository.apply_invitation(
                    invitation_id, email_sent=True, user_created=not existing
                )
                return "sent"
            logger.info("invitation %s: account confirmed meanwhile", invitation_id)
        await self._repository.apply_invitation(
            invitation_id, email_sent=False, user_created=False
        )
        return "attached"

    async def _require_platform_admin(self, user: CurrentUser) -> None:
        await require_platform_admin(self._repository, user)


class ProfileService:
    """Création manuelle et archivage d'un compte.

    Création, sans e-mail : GoTrue crée le compte
    (adresse confirmée, mot de passe choisi par l'administrateur) et
    handle_new_user son profil, puis les fonctions backoffice_* le rattachent
    à l'organisation et aux espaces. Si le rattachement échoue, le compte est
    supprimé : il n'en reste pas un sans organisation."""

    def __init__(self, repository: AdminRepository) -> None:
        self._repository = repository

    async def create(
        self, request: ProfileCreateRequest, user: CurrentUser
    ) -> ProfileCreateResult:
        await require_platform_admin(self._repository, user)
        email = request.email.strip().lower()
        full_name = (request.full_name or "").strip() or None
        profile_id = await self._repository.create_user(
            email, password=request.password, full_name=full_name
        )
        try:
            await self._repository.update_profile(
                profile_id,
                # Même repli que handle_new_user quand le nom manque.
                full_name=full_name or email.split("@", 1)[0],
                role=request.role,
                organization_id=request.organization_id,
                token=user.token,
            )
            for workspace_id in dict.fromkeys(request.workspace_ids):
                await self._repository.set_workspace_member(
                    workspace_id,
                    profile_id,
                    role=request.workspace_role,
                    token=user.token,
                )
        except ApiError:
            with suppress(ApiError):
                await self._repository.delete_user(profile_id)
            raise
        return ProfileCreateResult(id=UUID(profile_id))

    async def archive(self, profile_id: UUID, user: CurrentUser) -> None:
        """La base enregistre l'archivage (et refuse de s'archiver soi-même),
        puis GoTrue bannit le compte. Sans bannissement, l'archivage est
        annulé : le backoffice ne montre pas archivé un compte qui se
        connecte encore."""
        await require_platform_admin(self._repository, user)
        await self._repository.archive_profile(profile_id, token=user.token)
        try:
            await self._repository.set_banned(profile_id, banned=True)
        except ApiError:
            with suppress(ApiError):
                await self._repository.restore_profile(profile_id, token=user.token)
            raise

    async def delete(self, profile_id: UUID, user: CurrentUser) -> None:
        """Suppression définitive : la base vérifie que le compte n'est
        l'auteur d'aucune donnée (sinon PROFILE_HAS_RECORDS : il s'archive)
        et efface ses invitations, puis GoTrue supprime le compte ; le
        profil et ses appartenances suivent en cascade."""
        await require_platform_admin(self._repository, user)
        await self._repository.prepare_profile_deletion(profile_id, token=user.token)
        await self._repository.delete_user(str(profile_id))

    async def restore(self, profile_id: UUID, user: CurrentUser) -> None:
        # Débloquer d'abord : si GoTrue échoue, le profil reste archivé, ce
        # qui correspond à l'état réel du compte.
        await require_platform_admin(self._repository, user)
        await self._repository.set_banned(profile_id, banned=False)
        await self._repository.restore_profile(profile_id, token=user.token)


async def require_platform_admin(
    repository: AdminRepository, user: CurrentUser
) -> None:
    if not await repository.is_platform_admin(token=user.token):
        raise ApiError(
            status_code=403,
            code="PLATFORM_ADMIN_REQUIRED",
            detail="Réservé aux administrateurs de la plateforme",
        )
