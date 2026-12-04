from urllib.parse import parse_qs, urlparse
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import CurrentUser, get_current_user, get_optional_user
from app.core.errors import ApiError
from app.main import app
from app.modules.admin.router import get_acceptance_service, get_invitation_service
from app.modules.admin.schemas import (
    InvitationAcceptRequest,
    InvitationRequest,
    OrganizationInvitationRequest,
)
from app.modules.admin.service import (
    InvitationAcceptanceService,
    InvitationService,
    token_hash,
)
from app.modules.demo_requests.notifier import NotificationFailed

ADMIN = CurrentUser(
    id=UUID("11111111-1111-4111-8111-111111111111"),
    email="staff@evoranq.com",
    token="admin-token",
)
INVITATION_ID = "22222222-2222-4222-8222-222222222222"
ORGANIZATION_ID = "33333333-3333-4333-8333-333333333333"
NEW_USER_ID = "44444444-4444-4444-8444-444444444444"
TOKEN = "x" * 43
DASHBOARD = "https://app.themiros.com"


def request(**overrides) -> InvitationRequest:
    return InvitationRequest.model_validate(
        {
            "organization_id": ORGANIZATION_ID,
            "email": "awa@example.org",
            "full_name": "Awa Ndiaye",
            "role": "pmu",
            **overrides,
        }
    )


class FakeNotifier:
    def __init__(self, *, fails: bool = False) -> None:
        self._fails = fails
        self.mails = []

    async def send(self, mail) -> None:
        if self._fails:
            raise NotificationFailed("Resend 500")
        self.mails.append(mail)


class FakeRepository:
    def __init__(
        self,
        *,
        admin: bool = True,
        invitation: dict | None = None,
        revoked: dict | None = None,
        preview: dict | None = None,
        accept_fails: bool = False,
    ) -> None:
        self._admin = admin
        self._invitation = invitation
        self._revoked = revoked or {"user_id": None, "delete_user": False}
        self._preview = preview
        self._accept_fails = accept_fails
        self.prepared: list[str] = []
        self.marked: list[UUID] = []
        self.discarded: list[UUID] = []
        self.deleted_users: list[str] = []
        self.created_users: list[tuple[str, str]] = []
        self.confirmed_users: list[str] = []
        self.accepted: list[tuple[str, str]] = []
        self.organization_requests: list[OrganizationInvitationRequest] = []

    async def is_platform_admin(self, *, token):
        assert token == ADMIN.token
        return self._admin

    async def create_invitation(self, invitation_request, *, token):
        return {"id": INVITATION_ID}

    async def create_organization_invitation(self, invitation_request, *, token):
        if not self._admin:
            raise ApiError(status_code=403, code="DATABASE_ACCESS_DENIED", detail="x")
        self.organization_requests.append(invitation_request)
        return {"id": INVITATION_ID}

    async def invitation(self, invitation_id, *, token):
        return self._invitation

    async def organization_rpc(self, function_name, *, token, payload):
        assert function_name == "organization_get_invitation"
        return self._invitation

    async def revoke_invitation(self, invitation_id, *, token):
        return self._revoked

    async def prepare_delivery(self, invitation_id, *, token_hash, expires_at):
        self.prepared.append(token_hash)
        return {
            "email": "awa@example.org",
            "full_name": "Awa Ndiaye",
            "role": "decideur",
            "organization_name": "Ministère du Plan",
            "inviter_name": "Moussa Diop",
            "lang": "fr",
        }

    async def mark_sent(self, invitation_id):
        self.marked.append(invitation_id)

    async def discard_invitation(self, invitation_id):
        self.discarded.append(invitation_id)

    async def preview(self, hashed):
        if self._preview is None or hashed != token_hash(TOKEN):
            raise ApiError(status_code=409, code="INVITATION_NOT_FOUND", detail="x")
        return self._preview

    async def accept(self, hashed, user_id):
        if self._accept_fails:
            raise ApiError(
                status_code=409, code="USER_IN_OTHER_ORGANIZATION", detail="x"
            )
        self.accepted.append((hashed, user_id))
        return {}

    async def create_user(self, email, *, password, full_name):
        self.created_users.append((email, password))
        return NEW_USER_ID

    async def confirm_user(self, user_id, *, password, full_name):
        self.confirmed_users.append(user_id)

    async def delete_user(self, user_id):
        self.deleted_users.append(user_id)


def service(repository, notifier=None) -> InvitationService:
    return InvitationService(
        repository,
        notifier if notifier is not None else FakeNotifier(),
        sender="Themiros <invitations@themiros.com>",
        dashboard_url=DASHBOARD,
    )


def preview(**overrides) -> dict:
    return {
        "id": INVITATION_ID,
        "email": "awa@example.org",
        "full_name": "Awa Ndiaye",
        "role": "decideur",
        "organization_name": "Ministère du Plan",
        "inviter_name": "Moussa Diop",
        "status": "pending",
        "account": "none",
        "user_id": None,
        "other_organization": False,
        **overrides,
    }


# --- Envoi ---------------------------------------------------------------


async def test_the_link_leaves_by_resend_and_nothing_else_is_created() -> None:
    repository = FakeRepository()
    notifier = FakeNotifier()

    result = await service(repository, notifier).invite(request(), ADMIN)

    assert result.delivery == "sent"
    [mail] = notifier.mails
    assert mail.recipients == ["awa@example.org"]
    assert "Ministère du Plan" in mail.subject
    assert "décideur" in mail.text
    link = next(line for line in mail.text.splitlines() if line.startswith("http"))
    parsed = urlparse(link)
    assert (
        f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == f"{DASHBOARD}/invitation"
    )
    token = parse_qs(parsed.query)["token"][0]
    # Seule l'empreinte du jeton est confiée à la base.
    assert repository.prepared == [token_hash(token)]
    assert repository.marked == [UUID(INVITATION_ID)]
    assert repository.created_users == []


async def test_an_organization_admin_invites_with_a_role() -> None:
    repository = FakeRepository()

    await service(repository).invite_to_organization(
        OrganizationInvitationRequest(email="Awa@Example.org", role="decideur"), ADMIN
    )

    assert repository.organization_requests[0].role == "decideur"
    assert repository.marked == [UUID(INVITATION_ID)]


async def test_a_failed_email_leaves_no_invitation_behind() -> None:
    repository = FakeRepository()

    with pytest.raises(ApiError) as error:
        await service(repository, FakeNotifier(fails=True)).invite_to_organization(
            OrganizationInvitationRequest(email="awa@example.org"), ADMIN
        )

    assert error.value.code == "INVITATION_EMAIL_FAILED"
    assert repository.discarded == [UUID(INVITATION_ID)]
    assert repository.marked == []


async def test_without_resend_nothing_is_recorded() -> None:
    repository = FakeRepository()
    unconfigured = InvitationService(repository, None, sender=None)

    with pytest.raises(ApiError) as error:
        await unconfigured.invite_to_organization(
            OrganizationInvitationRequest(email="awa@example.org"), ADMIN
        )

    assert error.value.code == "INVITATION_NOT_CONFIGURED"
    assert repository.organization_requests == []


async def test_resending_issues_a_new_link() -> None:
    repository = FakeRepository(invitation={"status": "pending"})
    notifier = FakeNotifier()
    invitations = service(repository, notifier)

    await invitations.resend(UUID(INVITATION_ID), ADMIN)
    await invitations.resend(UUID(INVITATION_ID), ADMIN)

    assert len(notifier.mails) == 2
    assert repository.prepared[0] != repository.prepared[1]


async def test_only_pending_invitations_are_resent() -> None:
    repository = FakeRepository(invitation={"status": "accepted"})
    notifier = FakeNotifier()

    with pytest.raises(ApiError) as error:
        await service(repository, notifier).resend(UUID(INVITATION_ID), ADMIN)

    assert error.value.code == "INVITATION_NOT_PENDING"
    assert notifier.mails == []


async def test_revoking_a_legacy_invitation_deletes_the_account_it_created() -> None:
    repository = FakeRepository(revoked={"user_id": NEW_USER_ID, "delete_user": True})

    await service(repository).revoke(UUID(INVITATION_ID), ADMIN)

    assert repository.deleted_users == [NEW_USER_ID]


# --- Acceptation -----------------------------------------------------------


async def test_preview_asks_a_password_or_a_sign_in() -> None:
    acceptance = InvitationAcceptanceService(FakeRepository(preview=preview()))
    assert (await acceptance.preview(TOKEN)).mode == "password"

    acceptance = InvitationAcceptanceService(
        FakeRepository(preview=preview(account="confirmed"))
    )
    assert (await acceptance.preview(TOKEN)).mode == "sign_in"


async def test_an_unknown_link_is_a_404() -> None:
    acceptance = InvitationAcceptanceService(FakeRepository(preview=preview()))

    with pytest.raises(ApiError) as error:
        await acceptance.preview("y" * 43)

    assert error.value.status_code == 404


async def test_accepting_creates_the_account_then_attaches_it() -> None:
    repository = FakeRepository(preview=preview())

    result = await InvitationAcceptanceService(repository).accept(
        InvitationAcceptRequest(token=TOKEN, password="p4ssword!"), None
    )

    assert result.email == "awa@example.org"
    assert repository.created_users == [("awa@example.org", "p4ssword!")]
    assert repository.accepted == [(token_hash(TOKEN), NEW_USER_ID)]


async def test_a_failed_attachment_removes_the_new_account() -> None:
    repository = FakeRepository(preview=preview(), accept_fails=True)

    with pytest.raises(ApiError):
        await InvitationAcceptanceService(repository).accept(
            InvitationAcceptRequest(token=TOKEN, password="p4ssword!"), None
        )

    assert repository.deleted_users == [NEW_USER_ID]


async def test_an_unconfirmed_account_is_confirmed_not_duplicated() -> None:
    repository = FakeRepository(
        preview=preview(account="unconfirmed", user_id=NEW_USER_ID)
    )

    await InvitationAcceptanceService(repository).accept(
        InvitationAcceptRequest(token=TOKEN, password="p4ssword!"), None
    )

    assert repository.created_users == []
    assert repository.confirmed_users == [NEW_USER_ID]
    assert repository.accepted == [(token_hash(TOKEN), NEW_USER_ID)]


async def test_an_existing_account_must_sign_in_first() -> None:
    repository = FakeRepository(preview=preview(account="confirmed"))

    with pytest.raises(ApiError) as error:
        await InvitationAcceptanceService(repository).accept(
            InvitationAcceptRequest(token=TOKEN, password="p4ssword!"), None
        )

    assert error.value.code == "INVITATION_SIGN_IN_REQUIRED"
    assert repository.accepted == []


async def test_a_signed_in_account_accepts_with_the_invited_address_only() -> None:
    repository = FakeRepository(preview=preview(account="confirmed"))
    acceptance = InvitationAcceptanceService(repository)
    other = CurrentUser(id=UUID(NEW_USER_ID), email="other@example.org", token="t")

    with pytest.raises(ApiError) as error:
        await acceptance.accept(InvitationAcceptRequest(token=TOKEN), other)
    assert error.value.code == "INVITATION_EMAIL_MISMATCH"

    invited = CurrentUser(id=UUID(NEW_USER_ID), email="Awa@example.org", token="t")
    await acceptance.accept(InvitationAcceptRequest(token=TOKEN), invited)
    assert repository.accepted == [(token_hash(TOKEN), NEW_USER_ID)]


@pytest.mark.parametrize(
    ("status", "code"),
    [
        ("expired", "INVITATION_EXPIRED"),
        ("revoked", "INVITATION_REVOKED"),
        ("accepted", "INVITATION_ALREADY_ACCEPTED"),
    ],
)
async def test_a_dead_link_creates_nothing(status, code) -> None:
    repository = FakeRepository(preview=preview(status=status))

    with pytest.raises(ApiError) as error:
        await InvitationAcceptanceService(repository).accept(
            InvitationAcceptRequest(token=TOKEN, password="p4ssword!"), None
        )

    assert error.value.code == code
    assert repository.created_users == []


async def test_an_address_of_another_organization_is_refused_before_anything() -> None:
    repository = FakeRepository(
        preview=preview(
            account="unconfirmed", user_id=NEW_USER_ID, other_organization=True
        )
    )

    with pytest.raises(ApiError) as error:
        await InvitationAcceptanceService(repository).accept(
            InvitationAcceptRequest(token=TOKEN, password="p4ssword!"), None
        )

    assert error.value.code == "USER_IN_OTHER_ORGANIZATION"
    assert repository.confirmed_users == []


# --- Routes ----------------------------------------------------------------


def test_the_backoffice_endpoint_is_reserved_to_platform_admins() -> None:
    notifier = FakeNotifier()
    app.dependency_overrides[get_current_user] = lambda: ADMIN
    app.dependency_overrides[get_invitation_service] = lambda: service(
        FakeRepository(admin=False), notifier
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/admin/invitations",
                json={"organization_id": ORGANIZATION_ID, "email": "awa@example.org"},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 403
    assert response.json()["code"] == "PLATFORM_ADMIN_REQUIRED"
    assert notifier.mails == []


def test_the_organization_endpoint_validates_the_role() -> None:
    app.dependency_overrides[get_current_user] = lambda: ADMIN
    app.dependency_overrides[get_invitation_service] = lambda: service(FakeRepository())
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/organization/invitations",
                json={"email": "awa@example.org", "role": "pmu"},
            )
            rejected = client.post(
                "/api/v1/organization/invitations",
                json={"email": "awa@example.org", "role": "owner"},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 201
    assert rejected.status_code == 422


def test_the_acceptance_routes_are_public() -> None:
    repository = FakeRepository(preview=preview())
    app.dependency_overrides[get_optional_user] = lambda: None
    app.dependency_overrides[get_acceptance_service] = lambda: (
        InvitationAcceptanceService(repository)
    )
    try:
        with TestClient(app) as client:
            shown = client.post("/api/v1/invitations/preview", json={"token": TOKEN})
            accepted = client.post(
                "/api/v1/invitations/accept",
                json={"token": TOKEN, "password": "p4ssword!", "full_name": "Awa"},
            )
    finally:
        app.dependency_overrides.clear()

    assert shown.status_code == 200
    assert shown.json()["organization_name"] == "Ministère du Plan"
    assert "user_id" not in shown.json()
    assert accepted.status_code == 200
    assert repository.accepted == [(token_hash(TOKEN), NEW_USER_ID)]


async def test_an_expired_invitation_is_resent_from_the_team_screen() -> None:
    repository = FakeRepository(invitation={"status": "expired"})
    notifier = FakeNotifier()

    await service(repository, notifier).resend_for_organization(
        UUID(INVITATION_ID), ADMIN
    )

    assert len(notifier.mails) == 1
    assert repository.marked == [UUID(INVITATION_ID)]
