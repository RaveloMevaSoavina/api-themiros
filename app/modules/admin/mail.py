"""E-mail d'invitation, envoyé par Resend, en français ou en anglais selon la
langue de la personne qui invite."""

# Même gabarit que les e-mails de l'inscription.
from app.modules.signup.mail import _render

_ROLES = {
    "fr": {
        "admin": "administrateur",
        "decideur": "décideur",
        "pmu": "chef de projet / PMU",
        "analyste": "analyste",
    },
    "en": {
        "admin": "administrator",
        "decideur": "decision maker",
        "pmu": "project manager / PMU",
        "analyste": "analyst",
    },
}

_TEXTS = {
    "fr": {
        "subject": "Invitation à rejoindre {organization} sur Themiros",
        "intro_named": "Bonjour {name},",
        "intro": "Bonjour,",
        "body_inviter": (
            "{inviter} vous invite à rejoindre l'équipe « {organization} » sur "
            "Themiros en tant que {role}. Vous aurez accès à tous les espaces "
            "de l'organisation."
        ),
        "body": (
            "Vous êtes invité à rejoindre l'équipe « {organization} » sur "
            "Themiros en tant que {role}. Vous aurez accès à tous les espaces "
            "de l'organisation."
        ),
        "button": "Accepter l'invitation",
        "footer": (
            "Ce lien expire dans {days} jours. Si vous ne connaissez pas "
            "l'expéditeur, ignorez ce message : aucun compte ne sera créé."
        ),
    },
    "en": {
        "subject": "Invitation to join {organization} on Themiros",
        "intro_named": "Hello {name},",
        "intro": "Hello,",
        "body_inviter": (
            "{inviter} invites you to join the “{organization}” team on "
            "Themiros as {role}. You will have access to every workspace of "
            "the organization."
        ),
        "body": (
            "You are invited to join the “{organization}” team on Themiros as "
            "{role}. You will have access to every workspace of the "
            "organization."
        ),
        "button": "Accept the invitation",
        "footer": (
            "This link expires in {days} days. If you do not know the sender, "
            "ignore this message: no account will be created."
        ),
    },
}


def invitation_mail(
    lang: str,
    *,
    name: str | None,
    inviter: str | None,
    organization: str,
    role: str,
    url: str,
    days: int,
) -> tuple[str, str, str]:
    """(sujet, texte, html) de l'e-mail d'invitation."""
    lang = lang if lang in _TEXTS else "fr"
    t = _TEXTS[lang]
    role_label = _ROLES[lang].get(role, role)
    intro = t["intro_named"].format(name=name) if name else t["intro"]
    body = (
        t["body_inviter"].format(
            inviter=inviter, organization=organization, role=role_label
        )
        if inviter
        else t["body"].format(organization=organization, role=role_label)
    )
    text, html = _render(intro, body, t["button"], url, t["footer"].format(days=days))
    return t["subject"].format(organization=organization), text, html
