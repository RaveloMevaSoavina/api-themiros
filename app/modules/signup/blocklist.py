"""Domaines d'adresses jetables refusés à l'inscription.

Liste courte des services les plus utilisés ; SIGNUP_BLOCKED_EMAIL_DOMAINS
la complète sans redéploiement. Un sous-domaine est refusé avec son domaine
(x.mailinator.com comme mailinator.com).
"""

DISPOSABLE_DOMAINS = frozenset(
    {
        "10minutemail.com",
        "discard.email",
        "dispostable.com",
        "emailondeck.com",
        "fakeinbox.com",
        "getnada.com",
        "guerrillamail.com",
        "guerrillamail.net",
        "maildrop.cc",
        "mailinator.com",
        "mailnesia.com",
        "mintemail.com",
        "mohmal.com",
        "sharklasers.com",
        "spamgourmet.com",
        "temp-mail.org",
        "tempmail.com",
        "tempmail.net",
        "throwawaymail.com",
        "trashmail.com",
        "yopmail.com",
        "yopmail.fr",
    }
)


def is_blocked_domain(
    email: str, extra: set[str] | frozenset[str] = frozenset()
) -> bool:
    domain = email.rsplit("@", 1)[-1].lower()
    blocked = DISPOSABLE_DOMAINS | extra
    parts = domain.split(".")
    return any(".".join(parts[index:]) in blocked for index in range(len(parts) - 1))
