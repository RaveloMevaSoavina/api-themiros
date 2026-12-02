"""Inscription en libre-service : une organisation et son administrateur.

Logique côté serveur, avant tout appel à Supabase :
  - honeypot et garde anti-robots (router.py / guard.py) ;
  - adresses jetables refusées (blocklist.py) ;
  - conditions d'utilisation acceptées, mot de passe d'au moins 8 caractères.

Puis :
  1. GoTrue admin/generate_link : compte non confirmé + jeton, sans e-mail
     de GoTrue (son SMTP n'intervient pas) ;
  2. signup_create_organization : organisation self_serve, compte admin ;
  3. e-mail de confirmation par Resend, lien vers {dashboard}/auth/confirm.
Un échec en 2 ou 3 annule l'inscription (organisation puis compte) : jamais
de compte qui attend un e-mail qui ne viendra pas.

Adresse déjà inscrite et confirmée : même réponse qu'une inscription, et un
e-mail « vous avez déjà un compte » à cette adresse ; la route ne révèle pas
quels comptes existent.
"""

import logging
from urllib.parse import urlencode

from app.core.errors import ApiError
from app.modules.demo_requests.notifier import Mail, NotificationFailed
from app.modules.signup.blocklist import is_blocked_domain
from app.modules.signup.mail import confirmation_mail, existing_account_mail
from app.modules.signup.schemas import SignupPayload

logger = logging.getLogger(__name__)


class SignupService:
    def __init__(
        self,
        repository,
        notifier,
        *,
        sender: str | None,
        reply_to: str | None,
        dashboard_url: str,
        blocked_domains: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        self._repository = repository
        self._notifier = notifier if sender else None
        self._sender = sender or ""
        self._reply_to = reply_to
        self._dashboard_url = dashboard_url.rstrip("/")
        self._blocked_domains = blocked_domains

    async def signup(self, payload: SignupPayload) -> bool:
        """True si un nouveau compte attend sa confirmation (compté par le
        plafond global du garde), False pour une adresse déjà inscrite."""
        if self._notifier is None:
            # Sans e-mail, le compte ne pourrait jamais être confirmé.
            raise ApiError(
                status_code=503,
                code="SIGNUP_NOT_CONFIGURED",
                detail="L'inscription en ligne n'est pas configurée",
            )

        if is_blocked_domain(payload.email, self._blocked_domains):
            raise ApiError(
                status_code=422,
                code="SIGNUP_EMAIL_DOMAIN_BLOCKED",
                detail="Les adresses e-mail jetables ne sont pas acceptées",
            )

        account = await self._repository.create_account(
            payload.email,
            password=payload.password,
            full_name=payload.full_name,
            lang=payload.lang,
        )

        if account is None:
            await self._send_existing_account_mail(payload)
            return False

        user_id = _user_id(account)
        token = _hashed_token(account)
        if not user_id or not token:
            logger.error("Signup: GoTrue generate_link returned no user or token")
            if user_id:
                await self._discard(user_id)
            raise ApiError(
                status_code=503,
                code="SIGNUP_FAILED",
                detail="Supabase n'a pas pu créer le compte",
            )

        try:
            await self._repository.create_organization(
                user_id,
                name=payload.organization.name,
                type=payload.organization.type,
                country=payload.organization.country,
            )
            subject, text, html = confirmation_mail(
                payload.lang,
                name=payload.full_name,
                organization=payload.organization.name,
                url=self._confirm_url(token, _verification_type(account)),
            )
            await self._notifier.send(
                Mail(
                    sender=self._sender,
                    recipients=[payload.email],
                    reply_to=self._reply_to,
                    subject=subject,
                    text=text,
                    html=html,
                )
            )
        except NotificationFailed as error:
            logger.warning("Signup: confirmation e-mail failed: %s", error)
            await self._discard(user_id)
            raise ApiError(
                status_code=503,
                code="SIGNUP_EMAIL_FAILED",
                detail="L'e-mail de confirmation n'a pas pu être envoyé",
            ) from error
        except ApiError:
            await self._discard(user_id)
            raise

        logger.info("Signup: organization created, confirmation sent (%s)", user_id)
        return True

    def _confirm_url(self, token: str, verification_type: str) -> str:
        query = urlencode({"token_hash": token, "type": verification_type})
        return f"{self._dashboard_url}/auth/confirm?{query}"

    async def _send_existing_account_mail(self, payload: SignupPayload) -> None:
        subject, text, html = existing_account_mail(
            payload.lang, url=f"{self._dashboard_url}/login"
        )
        try:
            await self._notifier.send(
                Mail(
                    sender=self._sender,
                    recipients=[payload.email],
                    reply_to=self._reply_to,
                    subject=subject,
                    text=text,
                    html=html,
                )
            )
        except NotificationFailed as error:
            # Rien à annuler, et la réponse doit rester celle d'un succès.
            logger.warning("Signup: existing-account e-mail failed: %s", error)

    async def _discard(self, user_id: str) -> None:
        try:
            await self._repository.discard(user_id)
        except ApiError as error:
            logger.error("Signup: rollback of user %s failed: %s", user_id, error.code)


def _user_id(account: dict) -> str | None:
    user = account.get("user") if isinstance(account.get("user"), dict) else account
    value = user.get("id")
    return str(value) if value else None


def _hashed_token(account: dict) -> str | None:
    properties = account.get("properties")
    source = properties if isinstance(properties, dict) else account
    value = source.get("hashed_token")
    return str(value) if value else None


def _verification_type(account: dict) -> str:
    properties = account.get("properties")
    source = properties if isinstance(properties, dict) else account
    return str(source.get("verification_type") or "signup")
