from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Même tolérance que les demandes de démo : qqch@qqch.tld.
EMAIL_PATTERN = r"^[^\s@]+@[^\s@]+\.[^\s@]{2,}$"
MIN_PASSWORD_LENGTH = 8

OrganizationType = Literal["government", "donor", "ngo", "agency", "regional"]


class SignupOrganization(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    name: str = Field(min_length=2, max_length=160)
    type: OrganizationType | None = None
    country: str | None = Field(default=None, pattern=r"^[A-Za-z]{2}$")

    @field_validator("country")
    @classmethod
    def uppercase_country(cls, value: str | None) -> str | None:
        return value.upper() if value else None


class SignupPayload(BaseModel):
    """Formulaire /signup du dashboard."""

    # Pas de str_strip_whitespace global : un espace fait partie du mot de
    # passe. Les autres champs sont nettoyés un à un.
    model_config = ConfigDict(extra="ignore")

    full_name: str = Field(min_length=2, max_length=200)
    email: str = Field(min_length=3, max_length=320, pattern=EMAIL_PATTERN)
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=72)
    lang: Literal["fr", "en"] = "fr"
    organization: SignupOrganization
    accepted_terms: bool
    # Honeypot : invisible pour un visiteur, rempli par les robots.
    website: str | None = Field(default=None, max_length=2000)

    @field_validator("full_name", "email", "website", mode="before")
    @classmethod
    def strip(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("email")
    @classmethod
    def lowercase_email(cls, value: str) -> str:
        return value.lower()

    @field_validator("accepted_terms")
    @classmethod
    def terms_required(cls, value: bool) -> bool:
        if not value:
            raise ValueError("Terms of use must be accepted")
        return value


class SignupReceipt(BaseModel):
    """Toujours la même réponse, que l'adresse soit nouvelle ou déjà
    inscrite : la route ne révèle pas quels comptes existent."""

    status: str = "pending_confirmation"
