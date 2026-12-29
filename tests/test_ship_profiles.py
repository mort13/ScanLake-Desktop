"""Ship profiles published one at a time: the index, publishing, and the app's ship updater."""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from scanlake_desktop import ship_updates
from scanlake_desktop.assets import AssetSet
from scanlake_desktop.dev.profile_editor.model import EditableProfile
from scanlake_io import ship_publish
from scanlake_io.manifest import sha256_file
from scanlake_io.ships import (
    SHIPS_KEY,
    ShipEntry,
    ShipFile,
    ShipIndex,
    ShipIndexError,
    build_entry,
    parse_index,
    upload_commands,
)
from tests.conftest import ASSETS

GATEWAY = "https://gateway.test"
MOLE = "mole_relative_anchors_crnn.json"
ADMIN = "a" * 43  # login tokens the fake Gateway knows
MEMBER = "m" * 43


def _edited_mole(folder: Path, ref_x: float = 140.0) -> Path:
    """A copy of the installed MOLE profile with mass moved to `ref_x`."""
    profile = EditableProfile.load("mole", ASSETS / "profiles" / MOLE)
    profile.update_roi("mass", ref_x=ref_x)
    profile.save(folder)
    return folder / "profiles" / MOLE


class FakeGateway:
    """Serves a ship index and the content-addressed files out of memory (respx)."""

    def __init__(self, router: respx.Router) -> None:
        self.index: str | None = None
        self.files: dict[str, bytes] = {}
        self.downloads: list[str] = []
        router.get(f"{GATEWAY}/{SHIPS_KEY}").mock(side_effect=self._index)
        router.route(url__startswith=f"{GATEWAY}/public/desktop/files/").mock(
            side_effect=self._file
        )
        router.route(url__startswith=f"{GATEWAY}/api/ships/").mock(side_effect=self._publish)

    def _publish(self, request: httpx.Request) -> httpx.Response:
        """/api/ships/<key> as the real Gateway answers it (its own tests check the details)."""
        credential = request.headers.get("Authorization", "")
        if credential not in (f"Bearer {ADMIN}", f"Bearer {MEMBER}"):
            return httpx.Response(401, json={"error": "Your login has expired: log in again"})
        if credential != f"Bearer {ADMIN}":
            return httpx.Response(403, json={"error": "Admins only"})
        key = request.url.path.rsplit("/", 1)[-1]
        index = parse_index(json.loads(self.index)) if self.index else ShipIndex()
        if request.method == "DELETE":
            if index.get(key) is None:
                return httpx.Response(404, json={"error": f"{key} is not published"})
            self.index = index.without(key).to_json()
            return httpx.Response(200, json={"withdrawn": True})
        body = json.loads(request.content)
        named = [("profiles", body["profile"])] + [("anchors", a) for a in body["anchors"]]
        files = []
        for kind, item in named:
            data = base64.b64decode(item["data"])
            sha = hashlib.sha256(data).hexdigest()
            self.files[sha] = data
            files.append(ShipFile(f"{kind}/{item['name']}", sha, len(data)))
        entry = ShipEntry(key, body["label"], body["profile"]["name"], tuple(files), "now",
                          body["min_app_version"], "Mort (1)")  # fmt: skip
        self.index = index.with_ship(entry).to_json()
        return httpx.Response(200, json={"changed": True, "ship": entry.to_dict()})

    def _index(self, request: httpx.Request) -> httpx.Response:
        if self.index is None:
            return httpx.Response(404)
        return httpx.Response(200, content=self.index.encode())

    def _file(self, request: httpx.Request) -> httpx.Response:
        sha = request.url.path.rsplit("/", 1)[-1]
        if sha not in self.files:
            return httpx.Response(404)
        if request.method == "GET":
            self.downloads.append(sha)
        return httpx.Response(200, content=self.files[sha])

    def publish(self, index: ShipIndex, local: dict[str, Path]) -> None:
        for path in local.values():
            self.files[sha256_file(path)] = path.read_bytes()
        self.index = index.to_json()


def _updater(tmp_path: Path, version: str = "0.4.0") -> ship_updates.ShipUpdater:
    return ship_updates.ShipUpdater(GATEWAY, tmp_path / "ships", ASSETS, version)


# -- the index -------------------------------------------------------------------------------


def test_entry_lists_the_profile_and_its_anchors(tmp_path: Path) -> None:
    entry, local = build_entry(
        "prospector", "Prospector", ASSETS / "profiles" / "prospector_relative_anchors_crnn.json",
        [ASSETS / "anchors"],
    )  # fmt: skip
    paths = [f.path for f in entry.files]
    assert paths[0] == "profiles/prospector_relative_anchors_crnn.json"
    assert {p for p in paths if p.startswith("anchors/")} == {
        f"anchors/prospector2_{n}.png" for n in ("scan", "composition", "auto", "cargo")
    }
    assert all(local[f.path].stat().st_size == f.size for f in entry.files)
    again = parse_index(json.loads(ShipIndex((entry,)).to_json()))
    assert again.get("prospector") == entry


def test_entry_refuses_a_broken_ship(tmp_path: Path) -> None:
    profile = _edited_mole(tmp_path)
    with pytest.raises(ShipIndexError, match="mole2_scan.png is in none"):
        build_entry("mole", "Mole", profile, [tmp_path / "anchors"])
    (tmp_path / "anchors").mkdir()
    (tmp_path / "anchors" / "mole2_scan.png").write_bytes(b"not a png")
    with pytest.raises(ShipIndexError, match="not an image"):
        build_entry("mole", "Mole", profile, [tmp_path / "anchors", ASSETS / "anchors"])
    profile.write_text("{}", encoding="utf-8")
    with pytest.raises(ShipIndexError, match="not a usable profile"):
        build_entry("mole", "Mole", profile, [ASSETS / "anchors"])
    with pytest.raises(ShipIndexError, match="bad ship key"):
        build_entry("Mole!", "Mole", profile, [ASSETS / "anchors"])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"path": "../evil.dll"}, "unsafe"),
        ({"path": "models/x.onnx"}, "unsafe"),
        ({"path": "anchors/a/b.png"}, "unsafe"),
        ({"sha256": "zz"}, "sha256"),
    ],
)
def test_index_refuses_unsafe_entries(change: dict[str, str], message: str) -> None:
    good = {"path": f"profiles/{MOLE}", "sha256": "0" * 64, "size": 1}
    data: dict[str, Any] = {
        "schema": 1,
        "ships": [{"key": "mole", "profile": MOLE, "files": [good, {**good, **change}]}],
    }
    with pytest.raises(ShipIndexError, match=message):
        parse_index(data)
    data["ships"][0]["files"] = []
    with pytest.raises(ShipIndexError, match="not among its files"):
        parse_index(data)


def test_merge_and_upload_order(tmp_path: Path) -> None:
    mole, local = build_entry("mole", "Mole", ASSETS / "profiles" / MOLE, [ASSETS / "anchors"])
    hyun, _ = build_entry(
        "hyun",
        "Hyun",
        ASSETS / "profiles" / "hyun_relative_anchors_crnn.json",
        [ASSETS / "anchors"],
    )
    index = ShipIndex().with_ship(mole).with_ship(hyun)
    moved, moved_local = build_entry("mole", "MOLE", _edited_mole(tmp_path), [ASSETS / "anchors"])
    index = index.with_ship(moved)
    assert [s.key for s in index.ships] == ["mole", "hyun"]
    assert index.get("mole") == moved
    commands = upload_commands(moved, moved_local, tmp_path / "manifest.json",
                               skip=frozenset({moved.files[1].sha256}))  # fmt: skip
    assert len(commands) == len(moved.files)  # one skipped, plus the index
    assert commands[-1][3] == f"scanlake-data/{SHIPS_KEY}" and "application/json" in commands[-1]
    assert [s.key for s in index.without("mole").ships] == ["hyun"]


# -- the app's updater ------------------------------------------------------------------------


def test_downloaded_ship_replaces_the_installed_one_at_once(tmp_path: Path) -> None:
    entry, local = build_entry(
        "mole", "Mole", _edited_mole(tmp_path / "edit"), [ASSETS / "anchors"]
    )
    with respx.mock as router:
        gateway = FakeGateway(router)
        gateway.publish(ShipIndex((entry,)), local)
        result = _updater(tmp_path).check()
        assert result.status == "updated" and result.changed == ("mole",), result
        assert gateway.downloads == [entry.files[0].sha256]  # the anchors were installed already
        assert _updater(tmp_path).check().status == "current"

    assets = AssetSet(ASSETS, None, tmp_path / "ships")
    ships = assets.ships()
    assert ships["mole"].hud.main.roi("mass").ref_x == 140.0  # type: ignore[union-attr]
    assert list(ships) == ["mole", "golem", "prospector", "hyun"]  # same order as installed
    assert assets.profile_path(MOLE).parent == tmp_path / "ships" / "mole" / "profiles"


def test_new_ship_is_added_and_withdrawing_it_removes_it(tmp_path: Path) -> None:
    profile = tmp_path / "new" / "profiles" / "arrastra_relative_anchors_crnn.json"
    profile.parent.mkdir(parents=True)
    shutil.copyfile(ASSETS / "profiles" / MOLE, profile)
    entry, local = build_entry("arrastra", "Arrastra", profile, [ASSETS / "anchors"])
    with respx.mock as router:
        gateway = FakeGateway(router)
        gateway.publish(ShipIndex((entry,)), local)
        assert _updater(tmp_path).check().changed == ("arrastra",)
        assets = AssetSet(ASSETS, None, tmp_path / "ships")
        assert list(assets.ships())[-1] == "arrastra"
        assert assets.manifest()[-1].label == "Arrastra"

        gateway.publish(ShipIndex(), {})
        assert _updater(tmp_path).check().changed == ("arrastra",)
        assert "arrastra" not in assets.ships()
        gateway.index = None  # nothing published at all: installed ships only
        assert _updater(tmp_path).check().status == "current"


def test_a_bad_download_keeps_the_ship_as_it_was(tmp_path: Path) -> None:
    good, good_local = build_entry(
        "hyun",
        "Hyun",
        ASSETS / "profiles" / "hyun_relative_anchors_crnn.json",
        [ASSETS / "anchors"],
    )
    bad, bad_local = build_entry("mole", "Mole", _edited_mole(tmp_path / "e"), [ASSETS / "anchors"])
    with respx.mock as router:
        gateway = FakeGateway(router)
        gateway.publish(ShipIndex((bad, good)), {**bad_local, **good_local})
        gateway.files[bad.files[0].sha256] = b"{}"  # corrupt on the way
        result = _updater(tmp_path).check()
    assert result.status == "updated" and result.changed == ("hyun",)
    assert "mole" in result.message and "does not match" in result.message
    assert not (tmp_path / "ships" / "mole").exists()
    assert not list((tmp_path / "ships").glob(".staging-*"))


def test_ship_for_a_newer_app_is_skipped(tmp_path: Path) -> None:
    entry, local = build_entry(
        "mole", "Mole", _edited_mole(tmp_path / "e"), [ASSETS / "anchors"], min_app_version="9.0"
    )
    with respx.mock as router:
        FakeGateway(router).publish(ShipIndex((entry,)), local)
        assert _updater(tmp_path, "0.4.0").check().status == "current"
        assert _updater(tmp_path, "dev").check().changed == ("mole",)


def test_dev_edits_win_and_a_broken_download_falls_back(tmp_path: Path) -> None:
    entry, local = build_entry("mole", "Mole", _edited_mole(tmp_path / "e"), [ASSETS / "anchors"])
    with respx.mock as router:
        FakeGateway(router).publish(ShipIndex((entry,)), local)
        _updater(tmp_path).check()
    overrides = tmp_path / "user"
    _edited_mole(overrides, 99.0)
    assets = AssetSet(ASSETS, overrides, tmp_path / "ships")
    assert assets.ships()["mole"].hud.main.roi("mass").ref_x == 99.0  # type: ignore[union-attr]
    # Damaged on disk after the check: the installed MOLE is used instead
    (tmp_path / "ships" / "mole" / "profiles" / MOLE).write_text("{", encoding="utf-8")
    installed = AssetSet(ASSETS).ships()["mole"].hud.main.roi("mass").ref_x  # type: ignore[union-attr]
    assets = AssetSet(ASSETS, None, tmp_path / "ships")
    assert assets.ships()["mole"].hud.main.roi("mass").ref_x == installed  # type: ignore[union-attr]


# -- publishing -------------------------------------------------------------------------------


def test_publish_uploads_files_then_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profile = _edited_mole(tmp_path / "edit")
    calls: list[list[str]] = []
    with respx.mock as router:
        gateway = FakeGateway(router)
        installed, local = build_entry(
            "mole", "Mole", ASSETS / "profiles" / MOLE, [ASSETS / "anchors"]
        )
        gateway.publish(ShipIndex((installed,)), local)

        def fake_wrangler(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(args)
            key, file = args[args.index("put") + 1], Path(args[args.index("--file") + 1])
            if key.endswith(SHIPS_KEY):
                gateway.index = file.read_text(encoding="utf-8")
            else:
                gateway.files[key.rsplit("/", 1)[-1]] = file.read_bytes()
            return subprocess.CompletedProcess(args, 0, "", "")

        monkeypatch.setattr(subprocess, "run", fake_wrangler)
        monkeypatch.setattr(ship_publish, "wrangler", lambda _dir: ["wrangler"])
        plan = ship_publish.plan_publish(GATEWAY, "mole", profile, [ASSETS / "anchors"])
        assert plan.old == installed and plan.entry is not None and plan.entry.label == "Mole"
        assert plan.describe() == ["update mole", f"  ~ profiles/{MOLE}"]
        ship_publish.upload(plan, GATEWAY, None, echo=lambda _line: None)
        assert len(calls) == 2  # the changed profile (the anchors are there), then the index
        assert calls[-1][4].endswith(SHIPS_KEY)
        assert ship_publish.plan_publish(GATEWAY, "mole", profile, [ASSETS / "anchors"]).unchanged

        withdraw = ship_publish.plan_withdraw(GATEWAY, "mole")
        assert withdraw.describe()[0].startswith("withdraw mole")
        ship_publish.upload(withdraw, GATEWAY, None, echo=lambda _line: None)
        assert ship_publish.fetch_index(GATEWAY).ships == ()


def test_new_ship_needs_a_label(tmp_path: Path) -> None:
    with respx.mock as router:
        FakeGateway(router)
        with pytest.raises(ShipIndexError, match="label"):
            ship_publish.plan_publish(
                GATEWAY, "arrastra", ASSETS / "profiles" / MOLE, [ASSETS / "anchors"]
            )


# -- in the app -------------------------------------------------------------------------------


def test_app_uses_a_new_profile_at_once_or_after_the_staged_scan(  # type: ignore[no-untyped-def]
    qtbot, app_env: Path
) -> None:
    import numpy as np

    from scanlake_desktop import paths
    from scanlake_desktop.app import DesktopApp
    from scanlake_desktop.capture.source import write_image
    from scanlake_desktop.settings import Settings

    frame = app_env / "replay" / "frame.png"
    write_image(frame, np.zeros((40, 40, 3), dtype=np.uint8))
    app = DesktopApp(Settings(backend="ort-cpu", ship="mole", beep=False), dev=True, replay=[frame])
    qtbot.addWidget(app.window)
    try:
        for ref_x, staged in ((140.0, False), (150.0, True)):
            entry, local = build_entry(
                "mole", "Mole", _edited_mole(app_env / str(ref_x), ref_x), [ASSETS / "anchors"]
            )
            with respx.mock as router:
                FakeGateway(router).publish(ShipIndex((entry,)), local)
                result = ship_updates.ShipUpdater(
                    GATEWAY, paths.ships_dir(), ASSETS, app.version
                ).check()
            app.staged = staged
            before = app.layout
            app._ships_checked(result)
            assert app.ship.hud.main.roi("mass").ref_x == ref_x  # type: ignore[union-attr]
            assert (app.layout is before) == staged  # a staged scan keeps its form
            assert app.ships_pending == staged
        app.clear()
        assert not app.ships_pending and app.layout.rows
        assert app.window.session_bar.ship_key == "mole"
    finally:
        app.shutdown()


def test_app_follows_the_game_to_a_ship_from_the_bucket(  # type: ignore[no-untyped-def]
    qtbot, app_env: Path
) -> None:
    """Published, withdrawn and published again while the game says you sit in it."""
    import numpy as np

    from scanlake_desktop import paths
    from scanlake_desktop.app import DesktopApp
    from scanlake_desktop.capture.source import write_image
    from scanlake_desktop.settings import Settings
    from scanlake_desktop.telemetry.model import TelemetryFrame, Vehicle

    image = app_env / "replay" / "frame.png"
    write_image(image, np.zeros((40, 40, 3), dtype=np.uint8))
    app = DesktopApp(Settings(backend="ort-cpu", ship="mole", beep=False), dev=True, replay=[image])
    qtbot.addWidget(app.window)
    game = TelemetryFrame(vehicle=Vehicle("RSI Arrastra", "RSI_Arrastra", "RSI"))
    profile = _edited_mole(app_env / "arrastra", 140.0)
    entry, local = build_entry("arrastra", "Arrastra", profile, [ASSETS / "anchors"])
    try:
        app.on_game_frame(game)
        assert app.settings.ship == "mole"  # no profile for it yet
        for index, ship in (
            (ShipIndex((entry,)), "arrastra"),
            (ShipIndex(), next(iter(AssetSet(ASSETS, None, None).ships()))),
            (ShipIndex((entry,)), "arrastra"),
        ):
            with respx.mock as router:
                FakeGateway(router).publish(index, local)
                result = ship_updates.ShipUpdater(
                    GATEWAY, paths.ships_dir(), ASSETS, app.version
                ).check()
            assert result.status == "updated", result.message
            app._ships_checked(result)
            app.on_game_frame(game)
            assert app.settings.ship == app.window.session_bar.ship_key == ship
    finally:
        app.shutdown()


def test_publish_dialog_checks_then_publishes(  # type: ignore[no-untyped-def]
    qtbot, tmp_path: Path
) -> None:
    from scanlake_desktop.dev.publish import PublishShipDialog

    overrides = tmp_path / "user"
    _edited_mole(overrides)
    assets = AssetSet(ASSETS, overrides, tmp_path / "ships")
    with respx.mock as router:
        FakeGateway(router)
        token: list[str | None] = [MEMBER]
        dialog = PublishShipDialog(assets, GATEWAY, "mole", lambda: token[0], None)
        qtbot.addWidget(dialog)
        assert dialog.source.text() == str(overrides / "profiles" / MOLE)  # your edit
        dialog.check()
        qtbot.waitUntil(lambda: dialog.publish_button.isEnabled(), timeout=5000)
        assert dialog.output.toPlainText().startswith("new ship mole")

        dialog.publish()  # a member's login: the Gateway refuses
        qtbot.waitUntil(lambda: "Failed" in dialog.output.toPlainText(), timeout=5000)
        assert "Only ScanLake admins" in dialog.output.toPlainText()
        assert ship_publish.fetch_index(GATEWAY).get("mole") is None

        token[0] = ADMIN
        dialog.check()
        qtbot.waitUntil(lambda: dialog.publish_button.isEnabled(), timeout=5000)
        with qtbot.waitSignal(dialog.published, timeout=5000) as signal:
            dialog.publish()
        assert signal.args == ["mole"]
        published = ship_publish.fetch_index(GATEWAY).get("mole")
        assert published is not None and published.published_by == "Mort (1)"
        assert published.files[0].sha256 == sha256_file(overrides / "profiles" / MOLE)


def test_publish_via_gateway_needs_an_admin_login(tmp_path: Path) -> None:
    with respx.mock as router:
        FakeGateway(router)
        plan = ship_publish.plan_publish(
            GATEWAY, "mole", _edited_mole(tmp_path), [ASSETS / "anchors"], label="Mole"
        )
        for token, message in ((None, "Log in"), ("x" * 43, "log in again"), (MEMBER, "admins")):
            with pytest.raises(ship_publish.NotAllowed, match=message):
                ship_publish.publish_via_gateway(plan, GATEWAY, token, echo=lambda _l: None)
        ship_publish.publish_via_gateway(plan, GATEWAY, ADMIN, echo=lambda _l: None)
        live = ship_publish.fetch_index(GATEWAY)
        assert plan.entry is not None and plan.entry.same_content(live.get("mole"))
        # published_by survives a later publish of another ship with wrangler's index
        assert live.with_ship(live.ships[0]).get("mole").published_by == "Mort (1)"  # type: ignore[union-attr]

        withdraw = ship_publish.plan_withdraw(GATEWAY, "mole")
        ship_publish.publish_via_gateway(withdraw, GATEWAY, ADMIN, echo=lambda _l: None)
        assert ship_publish.fetch_index(GATEWAY).ships == ()


def test_publish_menu_is_for_admins(qtbot, app_env: Path) -> None:  # type: ignore[no-untyped-def]
    import numpy as np

    from scanlake_desktop.app import DesktopApp
    from scanlake_desktop.auth.client import Me
    from scanlake_desktop.capture.source import write_image
    from scanlake_desktop.settings import Settings

    frame = app_env / "replay" / "frame.png"
    write_image(frame, np.zeros((40, 40, 3), dtype=np.uint8))
    app = DesktopApp(Settings(backend="ort-cpu", ship="mole", beep=False), dev=True, replay=[frame])
    qtbot.addWidget(app.window)
    try:
        assert not app.publish_action.isVisible()  # not logged in
        for admin in (False, True):
            app.account.me = Me("1", "mort", "Mort", "", None, (), "", "", is_admin=admin)
            app._show_account()
            assert app.publish_action.isVisible() == admin
    finally:
        app.shutdown()
