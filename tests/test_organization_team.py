from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import CurrentUser, get_current_user
from app.core.errors import ApiError
from app.main import app
from app.modules.admin.router import get_team_service
from app.modules.admin.service import TeamService

ADMIN = CurrentUser(
    id=UUID("11111111-1111-4111-8111-111111111111"),
    email="admin@org.test",
    token="admin-token",
)
MEMBER = UUID("55555555-5555-4555-8555-555555555555")


class FakeRepository:
    def __init__(self, *, ban_fails: bool = False, refused: str | None = None) -> None:
        self._ban_fails = ban_fails
        self._refused = refused
        self.calls: list[str] = []
        self.banned: list[tuple[UUID, bool]] = []
        self.deleted: list[str] = []

    async def organization_rpc(self, function_name, *, token, payload):
        assert token == ADMIN.token
        if self._refused:
            raise ApiError(status_code=409, code=self._refused, detail="x")
        self.calls.append(function_name)

    async def set_banned(self, user_id, *, banned):
        if self._ban_fails:
            raise ApiError(status_code=503, code="USER_BAN_FAILED", detail="x")
        self.banned.append((user_id, banned))

    async def delete_user(self, user_id):
        self.deleted.append(user_id)


async def test_blocking_records_then_bans() -> None:
    repository = FakeRepository()

    await TeamService(repository).block(MEMBER, ADMIN)

    assert repository.calls == ["organization_block_member"]
    assert repository.banned == [(MEMBER, True)]


async def test_a_failed_ban_cancels_the_block() -> None:
    repository = FakeRepository(ban_fails=True)

    with pytest.raises(ApiError):
        await TeamService(repository).block(MEMBER, ADMIN)

    assert repository.calls == [
        "organization_block_member",
        "organization_unblock_member",
    ]


async def test_a_failed_unban_keeps_the_member_blocked() -> None:
    repository = FakeRepository(ban_fails=True)

    with pytest.raises(ApiError):
        await TeamService(repository).unblock(MEMBER, ADMIN)

    assert repository.calls == [
        "organization_unblock_member",
        "organization_block_member",
    ]


async def test_the_database_refusal_stops_before_auth() -> None:
    for refused in ("CANNOT_MANAGE_SELF", "MEMBER_NOT_FOUND"):
        repository = FakeRepository(refused=refused)
        with pytest.raises(ApiError) as error:
            await TeamService(repository).block(MEMBER, ADMIN)
        assert error.value.code == refused
        assert repository.banned == []


async def test_a_member_with_records_is_not_deleted() -> None:
    repository = FakeRepository(refused="PROFILE_HAS_RECORDS")

    with pytest.raises(ApiError) as error:
        await TeamService(repository).delete(MEMBER, ADMIN)

    assert error.value.code == "PROFILE_HAS_RECORDS"
    assert repository.deleted == []


async def test_deleting_removes_the_account() -> None:
    repository = FakeRepository()

    await TeamService(repository).delete(MEMBER, ADMIN)

    assert repository.calls == ["organization_prepare_member_deletion"]
    assert repository.deleted == [str(MEMBER)]


def test_member_routes() -> None:
    repository = FakeRepository()
    app.dependency_overrides[get_current_user] = lambda: ADMIN
    app.dependency_overrides[get_team_service] = lambda: TeamService(repository)
    try:
        with TestClient(app) as client:
            responses = [
                client.post(f"/api/v1/organization/members/{MEMBER}/{action}")
                for action in ("block", "unblock", "delete")
            ]
    finally:
        app.dependency_overrides.clear()

    assert [response.status_code for response in responses] == [204, 204, 204]
