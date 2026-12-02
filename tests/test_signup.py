import json
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings
from app.core.errors import ApiError
from app.infrastructure.supabase import SupabaseGateway
from app.main import app
from app.modules.demo_requests.guard import AbuseGuard
from app.modules.demo_requests.notifier import NotificationFailed
from app.modules.signup.blocklist import is_blocked_domain
from app.modules.signup.repository import SignupRepository
from app.modules.signup.router import get_signup_service
from app.modules.signup.schemas import SignupPayload
from app.modules.signup.service import SignupService

USER_ID = "8fbc6215-2150-4db6-86e2-677a5891b157"

FORM = {
    "full_name": "  Amina Diallo ",
    "email": " Amina@Plan.gouv.SN ",
    "password": " secret pass ",
    "lang": "fr",
    "organization": {
        "name": " Ministère du Plan ",
        "type": "government",
        "country": "sn",
    },
    "accepted_terms": True,
    "website": "",
}


class FakeRepository:
    def __init__(
        self,
        *,
        existing: bool = False,
        organization_fails: bool = False,
        account: dict | None = None,
    ) -> None:
        self.existing = existing
        self.organization_fails = organization_fails
        self.account = account or {
            "id": USER_ID,
            "email": "amina@plan.gouv.sn",
            "hashed_token": "abc123",
            "verification_type": "signup",
        }
        self.calls: list[tuple] = []

    async def create_account(self, email, *, password, full_name, lang):
        self.calls.append(("create_account", email, password, full_name, lang))
        return None if self.existing else self.account

    async def create_organization(self, user_id, *, name, type, country):
        self.calls.append(("create_organization", user_id, name, type, country))
        if self.organization_fails:
            raise ApiError(status_code=503, code="DATABASE_UNAVAILABLE", detail="x")
        return "org-1"

    async def discard(self, user_id):
        self.calls.append(("discard", user_id))


class FakeNotifier:
    def __init__(self, *, fails: bool = False) -> None:
        self.fails = fails
        self.mails = []

    async def send(self, mail):
        if self.fails:
            raise NotificationFailed("resend down")
        self.mails.append(mail)


def service(repository, notifier=None, **overrides) -> SignupService:
    options = {
        "sender": "Themiros <hello@themiros.com>",
        "reply_to": "support@themiros.com",
        "dashboard_url": "https://app.themiros.com/",
        **overrides,
    }
    return SignupService(
        repository, FakeNotifier() if notifier is None else notifier, **options
    )


def payload(**overrides) -> SignupPayload:
    return SignupPayload.model_validate({**FORM, **overrides})


# -- Formulaire --------------------------------------------------------------


def test_payload_is_normalised_but_keeps_the_password_as_typed():
    data = payload()
    assert data.full_name == "Amina Diallo"
    assert data.email == "amina@plan.gouv.sn"
    assert data.password == " secret pass "
    assert data.organization.name == "Ministère du Plan"
    assert data.organization.country == "SN"


@pytest.mark.parametrize(
    "override",
    [
        {"accepted_terms": False},
        {"password": "short"},
        {"email": "pas-un-mail"},
        {"organization": {"name": "X"}},
        {"organization": {"name": "Org", "type": "company"}},
        {"organization": {"name": "Org", "country": "FRA"}},
    ],
)
def test_payload_rejects_invalid_fields(override):
    with pytest.raises(ValidationError):
        payload(**override)


def test_blocklist_matches_domains_and_subdomains():
    assert is_blocked_domain("a@yopmail.com")
    assert is_blocked_domain("a@inbox.mailinator.com")
    assert is_blocked_domain("a@corp.example", {"corp.example"})
    assert not is_blocked_domain("a@plan.gouv.sn")
    assert not is_blocked_domain("a@notyopmail.com")


# -- Service -----------------------------------------------------------------


async def test_signup_creates_account_then_organization_then_sends_the_link():
    repository, notifier = FakeRepository(), FakeNotifier()
    assert await service(repository, notifier).signup(payload()) is True

    assert repository.calls == [
        ("create_account", "amina@plan.gouv.sn", " secret pass ", "Amina Diallo", "fr"),
        ("create_organization", USER_ID, "Ministère du Plan", "government", "SN"),
    ]
    [mail] = notifier.mails
    assert mail.recipients == ["amina@plan.gouv.sn"]
    assert mail.reply_to == "support@themiros.com"
    assert "Ministère du Plan" in mail.text
    url = urlparse(next(line for line in mail.text.splitlines() if "://" in line))
    assert (url.scheme, url.netloc, url.path) == (
        "https",
        "app.themiros.com",
        "/auth/confirm",
    )
    assert parse_qs(url.query) == {"token_hash": ["abc123"], "type": ["signup"]}
    assert 'href="https://app.themiros.com/auth/confirm?' in mail.html


async def test_signup_reads_the_nested_generate_link_shape():
    repository = FakeRepository(
        account={
            "user": {"id": USER_ID},
            "properties": {"hashed_token": "nested", "verification_type": "signup"},
        }
    )
    notifier = FakeNotifier()
    await service(repository, notifier).signup(payload())
    assert "token_hash=nested" in notifier.mails[0].text


async def test_existing_account_gets_a_sign_in_mail_and_nothing_is_created():
    repository, notifier = FakeRepository(existing=True), FakeNotifier()
    assert await service(repository, notifier).signup(payload(lang="en")) is False

    assert [call[0] for call in repository.calls] == ["create_account"]
    [mail] = notifier.mails
    assert mail.subject == "You already have a Themiros account"
    assert "https://app.themiros.com/login" in mail.text


async def test_existing_account_mail_failure_is_silent():
    repository = FakeRepository(existing=True)
    assert (
        await service(repository, FakeNotifier(fails=True)).signup(payload()) is False
    )


async def test_disposable_address_is_refused_before_any_call():
    repository = FakeRepository()
    with pytest.raises(ApiError) as error:
        await service(repository).signup(payload(email="bot@yopmail.com"))
    assert error.value.code == "SIGNUP_EMAIL_DOMAIN_BLOCKED"
    assert repository.calls == []


async def test_signup_without_mail_settings_is_refused_before_any_call():
    repository = FakeRepository()
    with pytest.raises(ApiError) as error:
        await service(repository, sender=None).signup(payload())
    assert error.value.code == "SIGNUP_NOT_CONFIGURED"
    assert repository.calls == []


async def test_mail_failure_rolls_back_the_signup():
    repository = FakeRepository()
    with pytest.raises(ApiError) as error:
        await service(repository, FakeNotifier(fails=True)).signup(payload())
    assert error.value.code == "SIGNUP_EMAIL_FAILED"
    assert repository.calls[-1] == ("discard", USER_ID)


async def test_organization_failure_rolls_back_without_sending():
    repository, notifier = FakeRepository(organization_fails=True), FakeNotifier()
    with pytest.raises(ApiError) as error:
        await service(repository, notifier).signup(payload())
    assert error.value.code == "DATABASE_UNAVAILABLE"
    assert repository.calls[-1] == ("discard", USER_ID)
    assert notifier.mails == []


async def test_missing_token_rolls_back():
    repository = FakeRepository(account={"id": USER_ID})
    with pytest.raises(ApiError) as error:
        await service(repository).signup(payload())
    assert error.value.code == "SIGNUP_FAILED"
    assert repository.calls[-1] == ("discard", USER_ID)


# -- Dépôt et passerelle GoTrue ----------------------------------------------


def gateway(handler) -> tuple[SupabaseGateway, httpx.AsyncClient]:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    settings = Settings(
        supabase_url="https://supabase.test", supabase_service_role_key="service"
    )
    return SupabaseGateway(settings, client), client


async def test_repository_calls_generate_link_and_the_rpcs():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/auth/v1/admin/generate_link":
            return httpx.Response(200, json={"id": USER_ID, "hashed_token": "t"})
        if request.url.path == "/rest/v1/rpc/signup_create_organization":
            return httpx.Response(200, json="org-1")
        return httpx.Response(204)

    supabase, client = gateway(handler)
    async with client:
        repository = SignupRepository(supabase)
        account = await repository.create_account(
            "a@b.org", password="p4ssword", full_name="A", lang="en"
        )
        assert account == {"id": USER_ID, "hashed_token": "t"}
        assert (
            await repository.create_organization(
                USER_ID, name="Org", type=None, country="SN"
            )
            == "org-1"
        )
        await repository.discard(USER_ID)

    link = json.loads(requests[0].content)
    assert link == {
        "type": "signup",
        "email": "a@b.org",
        "password": "p4ssword",
        "data": {"full_name": "A", "lang": "en"},
    }
    assert requests[0].headers["authorization"] == "Bearer service"
    assert json.loads(requests[1].content) == {
        "p_user_id": USER_ID,
        "p_name": "Org",
        "p_type": None,
        "p_country": "SN",
    }
    assert [request.url.path for request in requests[2:]] == [
        "/rest/v1/rpc/signup_discard_organization",
        f"/auth/v1/admin/users/{USER_ID}",
    ]


async def test_generate_link_returns_none_for_a_confirmed_address():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422, json={"error_code": "email_exists", "msg": "already registered"}
        )

    supabase, client = gateway(handler)
    async with client:
        assert (
            await supabase.auth_generate_signup_link(
                "a@b.org", password="p4ssword", data={}, redirect_to=None
            )
            is None
        )


async def test_generate_link_failure_is_a_503():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"msg": "boom"})

    supabase, client = gateway(handler)
    async with client:
        with pytest.raises(ApiError) as error:
            await supabase.auth_generate_signup_link(
                "a@b.org", password="p4ssword", data={}, redirect_to=None
            )
    assert error.value.code == "SIGNUP_FAILED"


# -- Route -------------------------------------------------------------------


def post(json_body, *, repository=None, headers=None):
    repository = repository or FakeRepository()
    app.dependency_overrides[get_signup_service] = lambda: service(repository)
    try:
        with TestClient(app) as client:
            client.app.state.signup_guard = AbuseGuard()
            response = client.post(
                "/api/v1/signup", json=json_body, headers=headers or {}
            )
    finally:
        app.dependency_overrides.clear()
    return response, repository


def test_endpoint_is_public_and_answers_202():
    response, repository = post(FORM)
    assert response.status_code == 202
    assert response.json() == {"status": "pending_confirmation"}
    assert repository.calls[0][0] == "create_account"


def test_endpoint_answers_202_for_an_existing_address():
    response, _ = post(FORM, repository=FakeRepository(existing=True))
    assert response.status_code == 202
    assert response.json() == {"status": "pending_confirmation"}


def test_endpoint_rejects_a_disposable_address():
    response, _ = post({**FORM, "email": "x@yopmail.com"})
    assert response.status_code == 422
    assert response.json()["code"] == "SIGNUP_EMAIL_DOMAIN_BLOCKED"


def test_honeypot_creates_nothing():
    response, repository = post({**FORM, "website": "http://spam"})
    assert response.status_code == 202
    assert repository.calls == []


def test_guard_blocks_a_hammering_address():
    repository = FakeRepository()
    app.dependency_overrides[get_signup_service] = lambda: service(repository)
    ip = {"X-Forwarded-For": "203.0.113.80"}
    try:
        with TestClient(app) as client:
            client.app.state.signup_guard = AbuseGuard(attempt_limit=3)
            statuses = [
                client.post("/api/v1/signup", json={}, headers=ip).status_code
                for _ in range(3)
            ]
            blocked = client.post("/api/v1/signup", json=FORM, headers=ip)
    finally:
        app.dependency_overrides.clear()
    assert statuses == [422] * 3
    assert blocked.status_code == 429
    assert blocked.json()["code"] == "SIGNUP_BLOCKED"
    assert repository.calls == []
