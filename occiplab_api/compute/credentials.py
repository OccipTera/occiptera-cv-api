"""Pairing codes and connector credentials.

Neither is ever stored: only a SHA-256 of each is. A pairing code is short (it is typed by a person), so it is
single-use, short-lived and rate limited; a credential is 256 bits of randomness, so a plain hash is enough.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass

# 31 characters: no 0/O, no 1/I/L (they are read aloud and copied by hand).
CODE_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
CODE_LENGTH = 8
CREDENTIAL_PREFIX = "cvfc_"


def new_pairing_code() -> str:
    """A fresh code in its stored spelling (8 characters, no dash)."""
    return "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))


def display_code(code: str) -> str:
    """``K7QM2XRT`` -> ``K7QM-2XRT``."""
    return f"{code[:4]}-{code[4:]}"


def normalize_code(text: str) -> str | None:
    """What a person typed, reduced to the stored spelling, or ``None`` when it cannot be a code.

    Case, dashes and spaces are ignored; anything outside the alphabet is refused (not guessed at), so a mistyped
    ``O`` or ``0`` is simply a wrong code.
    """
    cleaned = "".join(ch for ch in text.upper() if ch not in "- \t")
    if len(cleaned) != CODE_LENGTH or any(ch not in CODE_ALPHABET for ch in cleaned):
        return None
    return cleaned


def hash_code(code: str) -> str:
    return hashlib.sha256(("pairing:" + code).encode("ascii")).hexdigest()


def new_secret() -> str:
    """43 URL-safe characters (256 bits)."""
    return secrets.token_urlsafe(32)


def hash_secret(secret: str) -> str:
    return hashlib.sha256(("connector:" + secret).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ParsedCredential:
    pool_id: str
    connector_id: str
    secret: str


def make_credential(pool_id: str, connector_id: str, secret: str) -> str:
    """``cvfc_{poolId}.{connectorId}.{secret}``; the ids point at the row, the secret proves the caller."""
    if "." in pool_id or "." in connector_id:
        raise ValueError("ids must not contain a dot")
    return f"{CREDENTIAL_PREFIX}{pool_id}.{connector_id}.{secret}"


def parse_credential(credential: str) -> ParsedCredential | None:
    """The three parts, or ``None`` for anything that is not shaped like a credential."""
    if not credential.startswith(CREDENTIAL_PREFIX) or len(credential) > 256:
        return None
    parts = credential[len(CREDENTIAL_PREFIX):].split(".")
    if len(parts) != 3 or not all(parts):
        return None
    return ParsedCredential(parts[0], parts[1], parts[2])


def verify_secret(secret: str, stored_hash: str) -> bool:
    """Constant-time comparison of the presented secret's hash with the stored one."""
    return hmac.compare_digest(hash_secret(secret).encode("ascii"), (stored_hash or "").encode("ascii", "ignore"))


# Compared against when no row exists, so an unknown connector costs the same as a wrong secret.
_DUMMY_HASH = hash_secret("no-such-connector")


def verify_against_missing(secret: str) -> bool:
    verify_secret(secret, _DUMMY_HASH)
    return False


__all__ = [
    "CODE_ALPHABET", "CODE_LENGTH", "CREDENTIAL_PREFIX", "ParsedCredential", "display_code", "hash_code",
    "hash_secret", "make_credential", "new_pairing_code", "new_secret", "normalize_code", "parse_credential",
    "verify_against_missing", "verify_secret",
]
