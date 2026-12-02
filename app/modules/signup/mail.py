"""E-mails de l'inscription, en français ou en anglais selon le formulaire."""

from html import escape

_TEXTS = {
    "fr": {
        "confirm_subject": "Confirmez votre adresse — Themiros",
        "confirm_intro": "Bonjour {name},",
        "confirm_body": (
            "L'organisation « {organization} » a été créée sur Themiros, avec "
            "vous comme administrateur. Confirmez votre adresse pour activer "
            "votre compte :"
        ),
        "confirm_button": "Confirmer mon adresse",
        "confirm_footer": (
            "Ce lien expire dans 24 heures. Si vous n'êtes pas à l'origine de "
            "cette inscription, ignorez ce message : aucun compte ne sera activé."
        ),
        "exists_subject": "Vous avez déjà un compte Themiros",
        "exists_intro": "Bonjour,",
        "exists_body": (
            "Quelqu'un (vous, probablement) a tenté de créer une organisation "
            "sur Themiros avec cette adresse, qui a déjà un compte. Aucune "
            "nouvelle organisation n'a été créée. Connectez-vous ici :"
        ),
        "exists_button": "Se connecter",
        "exists_footer": (
            "Si vous n'êtes pas à l'origine de cette demande, vous pouvez "
            "ignorer ce message."
        ),
    },
    "en": {
        "confirm_subject": "Confirm your email address — Themiros",
        "confirm_intro": "Hello {name},",
        "confirm_body": (
            "The organization “{organization}” has been created on Themiros, "
            "with you as its administrator. Confirm your email address to "
            "activate your account:"
        ),
        "confirm_button": "Confirm my email",
        "confirm_footer": (
            "This link expires in 24 hours. If you did not sign up, ignore "
            "this message: no account will be activated."
        ),
        "exists_subject": "You already have a Themiros account",
        "exists_intro": "Hello,",
        "exists_body": (
            "Someone (probably you) tried to create an organization on "
            "Themiros with this address, which already has an account. No new "
            "organization was created. Sign in here:"
        ),
        "exists_button": "Sign in",
        "exists_footer": (
            "If you did not make this request, you can ignore this message."
        ),
    },
}


_BODY = (
    "margin:0;padding:32px 16px;background:#f6f6f6;color:#111;"
    "font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif"
)
_CARD = (
    "max-width:520px;margin:0 auto;background:#fff;"
    "border:1px solid #e5e5e5;border-radius:12px"
)
_TEXT = "margin:0 0 16px;font-size:14px;line-height:22px"
_BUTTON = (
    "display:inline-block;padding:12px 20px;background:#111;color:#fff;"
    "border-radius:8px;font-size:14px;font-weight:600;text-decoration:none"
)
_FOOTER = "margin:0;font-size:12px;line-height:18px;color:#666"


def _render(
    intro: str, body: str, button: str, url: str, footer: str
) -> tuple[str, str]:
    text = f"{intro}\n\n{body}\n\n{url}\n\n{footer}\n\n— Themiros\n"
    link = escape(url, quote=True)
    html = (
        "<!doctype html><html>"
        f'<body style="{_BODY}">'
        f'<table role="presentation" width="100%" style="{_CARD}"><tr>'
        '<td style="padding:32px">'
        '<p style="margin:0 0 24px;font-size:18px;font-weight:600">Themiros</p>'
        f'<p style="{_TEXT}">{escape(intro)}</p>'
        f'<p style="{_TEXT}">{escape(body)}</p>'
        f'<p style="margin:8px 0 24px"><a href="{link}" style="{_BUTTON}">'
        f"{escape(button)}</a></p>"
        f'<p style="{_FOOTER}">{escape(footer)}</p>'
        "</td></tr></table></body></html>"
    )
    return text, html


def confirmation_mail(
    lang: str, *, name: str, organization: str, url: str
) -> tuple[str, str, str]:
    """(sujet, texte, html) de l'e-mail de confirmation."""
    t = _TEXTS.get(lang, _TEXTS["fr"])
    text, html = _render(
        t["confirm_intro"].format(name=name),
        t["confirm_body"].format(organization=organization),
        t["confirm_button"],
        url,
        t["confirm_footer"],
    )
    return t["confirm_subject"], text, html


def existing_account_mail(lang: str, *, url: str) -> tuple[str, str, str]:
    """(sujet, texte, html) quand l'adresse a déjà un compte confirmé."""
    t = _TEXTS.get(lang, _TEXTS["fr"])
    text, html = _render(
        t["exists_intro"], t["exists_body"], t["exists_button"], url, t["exists_footer"]
    )
    return t["exists_subject"], text, html
