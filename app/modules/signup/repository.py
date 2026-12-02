from typing import Protocol

from app.infrastructure.supabase import SupabaseGateway


class SignupGateway(Protocol):
    async def auth_generate_signup_link(
        self, email: str, *, password: str, data: dict, redirect_to: str | None
    ) -> dict | None: ...

    async def auth_delete_user(self, user_id: str) -> None: ...

    async def service_rpc(self, function_name: str, *, payload: dict): ...


class SignupRepository:
    def __init__(self, gateway: SupabaseGateway | SignupGateway) -> None:
        self._gateway = gateway

    async def create_account(
        self, email: str, *, password: str, full_name: str, lang: str
    ) -> dict | None:
        """Compte non confirmé et son jeton ; None si l'adresse est déjà
        celle d'un compte confirmé."""
        return await self._gateway.auth_generate_signup_link(
            email,
            password=password,
            # full_name et lang alimentent handle_new_user (profil).
            data={"full_name": full_name, "lang": lang},
            redirect_to=None,
        )

    async def create_organization(
        self, user_id: str, *, name: str, type: str | None, country: str | None
    ) -> str:
        return await self._gateway.service_rpc(
            "signup_create_organization",
            payload={
                "p_user_id": user_id,
                "p_name": name,
                "p_type": type,
                "p_country": country,
            },
        )

    async def discard(self, user_id: str) -> None:
        """Annule une inscription inaboutie : organisation puis compte."""
        try:
            await self._gateway.service_rpc(
                "signup_discard_organization", payload={"p_user_id": user_id}
            )
        finally:
            # Le compte part même si l'organisation n'a pu l'être : il ne
            # pourrait jamais être confirmé.
            await self._gateway.auth_delete_user(user_id)
