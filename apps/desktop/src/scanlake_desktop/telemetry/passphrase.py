"""Keeps the Game Telemetry passphrase in the Windows Credential Manager (via keyring).

It is not in the settings file, which players share when asking for help. Without a working
keyring backend it lives in memory for this run only.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

SERVICE = "ScanLake Desktop"
ACCOUNT = "game-telemetry"


class PassphraseStore:
    def __init__(self) -> None:
        self._memory = ""

    def get(self) -> str:
        try:
            import keyring

            return keyring.get_password(SERVICE, ACCOUNT) or self._memory
        except Exception as err:
            log.warning("credential store unavailable: %s", type(err).__name__)
            return self._memory

    def set(self, passphrase: str) -> None:
        self._memory = passphrase
        try:
            import keyring

            if passphrase:
                keyring.set_password(SERVICE, ACCOUNT, passphrase)
            else:
                keyring.delete_password(SERVICE, ACCOUNT)
        except Exception as err:
            if passphrase:
                log.warning("passphrase kept in memory only (%s)", type(err).__name__)
