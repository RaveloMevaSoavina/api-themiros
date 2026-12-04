"""Invitations (backoffice et administrateur d'une organisation).

Envoi : l'invitation est d'abord enregistrée (la base refuse une adresse
déjà invitée ou rattachée à une autre organisation), puis l'API tire un
jeton, en confie l'empreinte à la base et envoie le lien par Resend. Aucun
compte n'est créé à ce stade. Si l'e-mail ne part pas, l'invitation est
retirée : personne ne voit une invitation que personne n'a reçue.

Acceptation ({dashboard}/invitation?token=...) : sans compte, l'invité
choisit son mot de passe et le compte est créé, adresse confirmée (le lien
le prouve) ; avec un compte confirmé, il se connecte d'abord. Puis la base
écrit tout d'un coup : profil, organisation, rôle, espaces. Un compte créé
pour une acceptation qui échoue est supprimé.
"""

import hashlib
import logging
import secrets
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from urllib.parse import urlencode
from uuid import UUID

from app.api.dependencies import CurrentUser
from app.core.errors import ApiError
from app.modules.admin.mail import invitation_mail
from app.modules.admin.repository import AdminRepository
from app.modules.admin.schemas import (
    InvitationAcceptRequest,
    InvitationAcceptResult,
    InvitationPreview,
    InvitationRequest,
    InvitationResult,
    OrganizationInvitationRequest,
    ProfileCreateRequest,
    ProfileCreateResult,
)
from app.modules.demo_requests.notifier import Mail, NotificationFailed

logger = logging.getLogger(__name__)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class InvitationService:
    def __init__(
        self,
        repository: AdminRepository,
        notifier,
        *,
        sender: str | None,
        reply_to: str | None = None,
        dashboard_url: str = "http://localhost:5173",
        ttl_days: int = 7,
    ) -> None:
        self._repository = repository
        self._notifier = notifier if sender else None
        self._sender = sender or ""
        self._reply_to = reply_to
        self._dashboard_url = dashboard_url.rstrip("/")
        self._ttl_days = ttl_days

    async def invite(
        self, request: InvitationRequest, user: CurrentUser
    ) -> InvitationResult:
        await self._require_platform_admin(user)
        self._require_mailer()
        created = await self._repository.create_invitation(request, token=user.token)
        return await self._send_created(UUID(created["id"]))

    async def invite_to_organization(
        self, request: OrganizationInvitationRequest, user: CurrentUser
    ) -> InvitationResult:
        """Depuis le dashboard : la base vérifie que l'appelant administre
        son organisation ; l'invitation vaut pour tous ses espaces."""
        self._require_mailer()
        created = await self._repository.create_organization_invitation(
            request, token=user.token
        )
        return await self._send_created(UUID(created["id"]))

    async def resend(self, invitation_id: UUID, user: CurrentUser) -> InvitationResult:
        """Nouveau lien, nouvelle échéance : l'ancien lien cesse de marcher."""
        await self._require_platform_admin(user)
        self._require_mailer()
        invitation = await self._repository.invitation(invitation_id, token=user.token)
        if invitation["status"] != "pending":
            raise ApiError(
                status_code=409,
                code="INVITATION_NOT_PENDING",
                detail="Seule une invitation en attente se renvoie",
                context={"status": invitation["status"]},
            )
        await self._send(invitation_id)
        return InvitationResult(id=invitation_id, delivery="sent")

    async def resend_for_organization(
        self, invitation_id: UUID, user: CurrentUser
    ) -> InvitationResult:
        """Renvoi depuis l'écran Équipe ; une invitation expirée repart
        aussi, avec un nouveau lien et une nouvelle échéance."""
        self._require_mailer()
        invitation = await self._repository.organization_rpc(
            "organization_get_invitation",
            token=user.token,
            payload={"p_invitation_id": str(invitation_id)},
        )
        if invitation["status"] not in {"pending", "expired"}:
            raise ApiError(
                status_code=409,
                code="INVITATION_NOT_PENDING",
                detail="Seule une invitation en attente se renvoie",
                context={"status": invitation["status"]},
            )
        await self._send(invitation_id)
        return InvitationResult(id=invitation_id, delivery="sent")

    async def revoke(self, invitation_id: UUID, user: CurrentUser) -> None:
        await self._require_platform_admin(user)
        revoked = await self._repository.revoke_invitation(
            invitation_id, token=user.token
        )
        # Ancien circuit : le compte n'existait que par l'invitation et ne
        # s'est jamais connecté, il disparaît avec elle.
        if revoked.get("delete_user") and revoked.get("user_id"):
            await self._repository.delete_user(str(revoked["user_id"]))

    async def _send_created(self, invitation_id: UUID) -> InvitationResult:
        try:
            await self._send(invitation_id)
        except ApiError:
            with suppress(ApiError):
                await self._repository.discard_invitation(invitation_id)
            raise
        return InvitationResult(id=invitation_id, delivery="sent")

    async def _send(self, invitation_id: UUID) -> None:
        token = secrets.token_urlsafe(32)
        expires_at = datetime.now(UTC) + timedelta(days=self._ttl_days)
        context = await self._repository.prepare_delivery(
            invitation_id, token_hash=token_hash(token), expires_at=expires_at
        )
        subject, text, html = invitation_mail(
            str(context.get("lang") or "fr"),
            name=context.get("full_name"),
            inviter=context.get("inviter_name"),
            organization=str(context["organization_name"]),
            role=str(context["role"]),
            url=f"{self._dashboard_url}/invitation?{urlencode({'token': token})}",
            days=self._ttl_days,
        )
        try:
            await self._notifier.send(
                Mail(
                    sender=self._sender,
                    recipients=[str(context["email"])],
                    reply_to=self._reply_to,
                    subject=subject,
                    text=text,
                    html=html,
                )
            )
        except NotificationFailed as error:
            logger.warning("invitation %s: e-mail failed: %s", invitation_id, error)
            raise ApiError(
                status_code=503,
                code="INVITATION_EMAIL_FAILED",
                detail="L'e-mail d'invitation n'a pas pu être envoyé",
            ) from error
        await self._repository.mark_sent(invitation_id)

    def _require_mailer(self) -> None:
        if self._notifier is None:
            raise ApiError(
                status_code=503,
                code="INVITATION_NOT_CONFIGURED",
                detail="L'envoi des invitations (Resend) n'est pas configuré",
            )

    async def _require_platform_admin(self, user: CurrentUser) -> None:
        await require_platform_admin(self._repository, user)


class TeamService:
    """Écran Équipe du dashboard : l'administrateur d'une organisation gère
    ses membres. La base vérifie l'organisation et refuse d'agir sur soi."""

    def __init__(self, repository: AdminRepository) -> None:
        self._repository = repository

    async def block(self, profile_id: UUID, user: CurrentUser) -> None:
        """Même ordre que l'archivage du backoffice : la base d'abord, puis
        le bannissement ; sans bannissement, le blocage est annulé."""
        await self._call("organization_block_member", profile_id, user)
        try:
            await self._repository.set_banned(profile_id, banned=True)
        except ApiError:
            with suppress(ApiError):
                await self._call("organization_unblock_member", profile_id, user)
            raise

    async def unblock(self, profile_id: UUID, user: CurrentUser) -> None:
        # La base d'abord (elle contrôle l'appartenance) ; si GoTrue échoue,
        # le membre redevient bloqué : c'est l'état réel du compte.
        await self._call("organization_unblock_member", profile_id, user)
        try:
            await self._repository.set_banned(profile_id, banned=False)
        except ApiError:
            with suppress(ApiError):
                await self._call("organization_block_member", profile_id, user)
            raise

    async def delete(self, profile_id: UUID, user: CurrentUser) -> None:
        await self._call("organization_prepare_member_deletion", profile_id, user)
        await self._repository.delete_user(str(profile_id))

    async def revoke_invitation(self, invitation_id: UUID, user: CurrentUser) -> None:
        await self._repository.organization_rpc(
            "organization_revoke_invitation",
            token=user.token,
            payload={"p_invitation_id": str(invitation_id)},
        )

    async def _call(
        self, function_name: str, profile_id: UUID, user: CurrentUser
    ) -> None:
        await self._repository.organization_rpc(
            function_name, token=user.token, payload={"p_profile_id": str(profile_id)}
        )


class InvitationAcceptanceService:
    """Page publique d'acceptation : lecture et acceptation par le jeton."""

    def __init__(self, repository: AdminRepository) -> None:
        self._repository = repository

    async def preview(self, token: str) -> InvitationPreview:
        invitation = await self._invitation(token)
        return InvitationPreview(
            email=invitation["email"],
            full_name=invitation.get("full_name"),
            role=invitation["role"],
            organization_name=invitation["organization_name"],
            inviter_name=invitation.get("inviter_name"),
            status=invitation["status"],
            mode="sign_in" if invitation["account"] == "confirmed" else "password",
        )

    async def accept(
        self, request: InvitationAcceptRequest, user: CurrentUser | None
    ) -> InvitationAcceptResult:
        hashed = token_hash(request.token)
        invitation = await self._invitation(request.token)
        _require_pending(invitation)
        if invitation.get("other_organization"):
            raise ApiError(
                status_code=409,
                code="USER_IN_OTHER_ORGANIZATION",
                detail="Cette adresse est rattachée à une autre organisation",
            )
        email = str(invitation["email"])

        if user is not None:
            if (user.email or "").strip().lower() != email:
                raise ApiError(
                    status_code=403,
                    code="INVITATION_EMAIL_MISMATCH",
                    detail="Connectez-vous avec l'adresse invitée",
                )
            await self._repository.accept(hashed, str(user.id))
            return InvitationAcceptResult(email=email)

        if invitation["account"] == "confirmed":
            raise ApiError(
                status_code=409,
                code="INVITATION_SIGN_IN_REQUIRED",
                detail="Un compte existe : connectez-vous pour accepter",
            )
        if not request.password:
            raise ApiError(
                status_code=422,
                code="PASSWORD_REQUIRED",
                detail="Choisissez un mot de passe",
            )
        full_name = (request.full_name or "").strip() or invitation.get("full_name")

        if invitation["account"] == "unconfirmed":
            # Compte jamais confirmé (inscription abandonnée sans
            # organisation, ancien lien GoTrue) : le lien prouve l'adresse.
            user_id = str(invitation["user_id"])
            await self._repository.confirm_user(
                user_id, password=request.password, full_name=full_name
            )
            await self._repository.accept(hashed, user_id)
            return InvitationAcceptResult(email=email)

        user_id = await self._repository.create_user(
            email, password=request.password, full_name=full_name
        )
        try:
            await self._repository.accept(hashed, user_id)
        except ApiError:
            with suppress(ApiError):
                await self._repository.delete_user(user_id)
            raise
        return InvitationAcceptResult(email=email)

    async def _invitation(self, token: str) -> dict:
        try:
            return await self._repository.preview(token_hash(token))
        except ApiError as error:
            if error.code == "INVITATION_NOT_FOUND":
                raise ApiError(
                    status_code=404,
                    code="INVITATION_NOT_FOUND",
                    detail="Lien d'invitation inconnu ou remplacé par un plus récent",
                ) from error
            raise


def _require_pending(invitation: dict) -> None:
    status = invitation["status"]
    if status == "pending":
        return
    codes = {
        "accepted": "INVITATION_ALREADY_ACCEPTED",
        "revoked": "INVITATION_REVOKED",
        "expired": "INVITATION_EXPIRED",
    }
    raise ApiError(
        status_code=410 if status != "accepted" else 409,
        code=codes.get(status, "INVITATION_NOT_PENDING"),
        detail="Cette invitation n'est plus valable",
        context={"status": status},
    )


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
