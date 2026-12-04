"""Accès Supabase du backoffice et des invitations.

Les fonctions backoffice_* et organization_* s'appellent avec le jeton de
l'appelant : elles vérifient elles-mêmes son rôle. Passent par la clé
serveur : le jeton d'un lien d'invitation (invitation_*), l'acceptation, la
création, la mise à jour et la suppression d'un compte.
"""

from datetime import datetime
from typing import Any
from uuid import UUID

from app.infrastructure.supabase import SupabaseGateway
from app.modules.admin.schemas import (
    InvitationRequest,
    OrganizationInvitationRequest,
)


class AdminRepository:
    def __init__(self, gateway: SupabaseGateway) -> None:
        self._gateway = gateway

    async def is_platform_admin(self, *, token: str) -> bool:
        return bool(
            await self._gateway.rpc_value("is_platform_admin", token=token, payload={})
        )

    async def create_invitation(
        self, request: InvitationRequest, *, token: str
    ) -> dict[str, Any]:
        return await self._gateway.rpc_value(
            "backoffice_create_invitation",
            token=token,
            payload={
                "p_organization_id": str(request.organization_id),
                "p_email": request.email,
                "p_full_name": request.full_name,
                "p_role": request.role,
                "p_workspace_ids": [str(id_) for id_ in request.workspace_ids],
                "p_workspace_role": request.workspace_role,
            },
        )

    async def create_organization_invitation(
        self, request: OrganizationInvitationRequest, *, token: str
    ) -> dict[str, Any]:
        """Vérifiée par la base : l'appelant administre son organisation."""
        return await self._gateway.rpc_value(
            "organization_create_invitation",
            token=token,
            payload={
                "p_email": request.email,
                "p_full_name": request.full_name,
                "p_role": request.role,
            },
        )

    async def invitation(self, invitation_id: UUID, *, token: str) -> dict[str, Any]:
        return await self._gateway.rpc_value(
            "backoffice_get_invitation",
            token=token,
            payload={"p_invitation_id": str(invitation_id)},
        )

    async def revoke_invitation(
        self, invitation_id: UUID, *, token: str
    ) -> dict[str, Any]:
        return await self._gateway.rpc_value(
            "backoffice_revoke_invitation",
            token=token,
            payload={"p_invitation_id": str(invitation_id)},
        )

    async def discard_invitation(self, invitation_id: UUID) -> None:
        await self._gateway.service_rpc(
            "backoffice_discard_invitation",
            payload={"p_invitation_id": str(invitation_id)},
        )

    async def prepare_delivery(
        self, invitation_id: UUID, *, token_hash: str, expires_at: datetime
    ) -> dict[str, Any]:
        return await self._gateway.service_rpc(
            "invitation_prepare_delivery",
            payload={
                "p_invitation_id": str(invitation_id),
                "p_token_hash": token_hash,
                "p_expires_at": expires_at.isoformat(),
            },
        )

    async def mark_sent(self, invitation_id: UUID) -> None:
        await self._gateway.service_rpc(
            "invitation_mark_sent", payload={"p_invitation_id": str(invitation_id)}
        )

    async def preview(self, token_hash: str) -> dict[str, Any]:
        return await self._gateway.service_rpc(
            "invitation_preview", payload={"p_token_hash": token_hash}
        )

    async def accept(self, token_hash: str, user_id: str) -> dict[str, Any]:
        return await self._gateway.service_rpc(
            "invitation_accept",
            payload={"p_token_hash": token_hash, "p_user_id": user_id},
        )

    async def confirm_user(
        self, user_id: str, *, password: str, full_name: str | None
    ) -> None:
        data: dict[str, str] = {"full_name": full_name} if full_name else {}
        await self._gateway.auth_update_user(user_id, password=password, data=data)

    async def delete_user(self, user_id: str) -> None:
        await self._gateway.auth_delete_user(user_id)

    async def create_user(
        self, email: str, *, password: str, full_name: str | None
    ) -> str:
        data: dict[str, str] = {"lang": "fr"}
        if full_name:
            data["full_name"] = full_name
        created = await self._gateway.auth_create_user(
            email, password=password, data=data
        )
        return str(created["id"])

    async def update_profile(
        self,
        profile_id: str,
        *,
        full_name: str,
        role: str,
        organization_id: UUID,
        token: str,
    ) -> None:
        await self._gateway.rpc_value(
            "backoffice_update_profile",
            token=token,
            payload={
                "p_profile_id": profile_id,
                "p_full_name": full_name,
                "p_role": role,
                "p_organization_id": str(organization_id),
            },
        )

    async def archive_profile(self, profile_id: UUID, *, token: str) -> None:
        await self._gateway.rpc_value(
            "backoffice_archive_profile",
            token=token,
            payload={"p_profile_id": str(profile_id)},
        )

    async def restore_profile(self, profile_id: UUID, *, token: str) -> None:
        await self._gateway.rpc_value(
            "backoffice_restore_profile",
            token=token,
            payload={"p_profile_id": str(profile_id)},
        )

    async def prepare_profile_deletion(self, profile_id: UUID, *, token: str) -> None:
        await self._gateway.rpc_value(
            "backoffice_prepare_profile_deletion",
            token=token,
            payload={"p_profile_id": str(profile_id)},
        )

    async def organization_rpc(
        self, function_name: str, *, token: str, payload: dict[str, Any]
    ) -> Any:
        """Fonctions organization_* : la base vérifie que l'appelant
        administre l'organisation du membre ou de l'invitation visés."""
        return await self._gateway.rpc_value(
            function_name, token=token, payload=payload
        )

    async def set_banned(self, user_id: UUID, *, banned: bool) -> None:
        await self._gateway.auth_set_banned(str(user_id), banned=banned)

    async def set_workspace_member(
        self, workspace_id: UUID, profile_id: str, *, role: str, token: str
    ) -> None:
        await self._gateway.rpc_value(
            "backoffice_set_workspace_member",
            token=token,
            payload={
                "p_workspace_id": str(workspace_id),
                "p_profile_id": profile_id,
                "p_role": role,
            },
        )
