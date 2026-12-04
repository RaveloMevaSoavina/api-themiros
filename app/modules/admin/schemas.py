from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

ProfileRole = Literal["admin", "decideur", "pmu", "analyste"]
WorkspaceRole = Literal["admin", "member", "viewer"]
# Toujours « sent » : le lien part par Resend et rien n'est rattaché avant
# l'acceptation. « attached » reste pour les clients de l'ancien circuit.
Delivery = Literal["sent", "attached"]
InvitationStatus = Literal["pending", "accepted", "revoked", "expired"]
# none : aucun compte, l'invité choisit un mot de passe ; sign_in : un compte
# confirmé existe, l'invité se connecte puis accepte.
AcceptanceMode = Literal["password", "sign_in"]

EMAIL_PATTERN = r"^\s*[^@\s]+@[^@\s]+\.[^@\s]+\s*$"


class InvitationRequest(BaseModel):
    organization_id: UUID
    # Même contrôle que la base (organization_invitations_email_check).
    email: str = Field(max_length=320, pattern=EMAIL_PATTERN)
    full_name: str | None = Field(default=None, max_length=200)
    role: ProfileRole = "analyste"
    workspace_ids: list[UUID] = Field(default_factory=list)
    workspace_role: WorkspaceRole = "member"


class OrganizationInvitationRequest(BaseModel):
    """Invitation envoyée par l'administrateur d'une organisation : elle vaut
    pour tous les espaces de son organisation ; le rôle fixe l'affichage."""

    email: str = Field(max_length=320, pattern=EMAIL_PATTERN)
    full_name: str | None = Field(default=None, max_length=200)
    role: ProfileRole = "analyste"


class InvitationResult(BaseModel):
    id: UUID
    delivery: Delivery


class ProfileCreateRequest(BaseModel):
    """Compte créé à la main : l'administrateur choisit le mot de passe et le
    transmet lui-même, aucun e-mail ne part."""

    organization_id: UUID
    email: str = Field(max_length=320, pattern=EMAIL_PATTERN)
    full_name: str | None = Field(default=None, max_length=200)
    # 72 : au-delà, bcrypt (GoTrue) ignore la fin du mot de passe.
    password: str = Field(min_length=8, max_length=72)
    role: ProfileRole = "analyste"
    workspace_ids: list[UUID] = Field(default_factory=list)
    workspace_role: WorkspaceRole = "member"


class ProfileCreateResult(BaseModel):
    id: UUID


class InvitationTokenRequest(BaseModel):
    # Le jeton voyage dans le corps (POST) : il ne finit pas dans les
    # journaux d'accès.
    token: str = Field(min_length=20, max_length=200)


class InvitationPreview(BaseModel):
    email: str
    full_name: str | None
    role: ProfileRole
    organization_name: str
    inviter_name: str | None
    status: InvitationStatus
    mode: AcceptanceMode


class InvitationAcceptRequest(InvitationTokenRequest):
    """Sans session : password obligatoire (compte créé à l'acceptation).
    Avec session : le compte connecté doit porter l'adresse invitée."""

    full_name: str | None = Field(default=None, max_length=200)
    # 72 : au-delà, bcrypt (GoTrue) ignore la fin du mot de passe.
    password: str | None = Field(default=None, min_length=8, max_length=72)


class InvitationAcceptResult(BaseModel):
    email: str
