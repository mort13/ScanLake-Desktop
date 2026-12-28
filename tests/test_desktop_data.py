"""Sessions, saving, the upload queue and the Store client, against a mocked Store."""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

import httpx
import pyarrow.parquet as pq
import pytest
import respx

from scanlake_core.domain.capture import FieldValue, Identity, Row
from scanlake_core.format import ParquetFormat, coverage
from scanlake_core.profile.model import HudProfile
from scanlake_core.schema_map import SlotLayout, slot_layout
from scanlake_desktop.db.database import Database
from scanlake_desktop.services.session_service import SessionService
from scanlake_desktop.settings import load_settings
from scanlake_desktop.upload.uploader import Uploader
from scanlake_io.store_client import StoreClient, StoreError

STORE = "https://store.test"
USER = "6f1c3c1e-6c1d-4c3a-9d6e-5b0d6a1e2f3a"


@pytest.fixture
def db(tmp_path: Path) -> Database:
    return Database(tmp_path / "scanlake.db")


@pytest.fixture
def layout(profiles: dict[str, HudProfile]) -> SlotLayout:
    return slot_layout(profiles["mole"])


def _values(
    mass: str = "11826", deposit: str = "Quartz"
) -> tuple[dict[str, FieldValue], list[Row]]:
    ocr = FieldValue.from_ocr
    scan = {"deposit": ocr(deposit, 0.97), "mass": ocr(mass, 0.99), "resistance": ocr("12", 0.95),
            "instability": ocr("4.58", 0.9), "volume": ocr("42.10", 0.93)}  # fmt: skip
    empty = {"type": FieldValue(), "amount": FieldValue(), "quality": FieldValue()}
    rows = [
        {"type": ocr("Quartz", 0.98), "amount": ocr("58.40", 0.97), "quality": ocr("512", 0.96)},
        {"type": ocr("Iron", 0.9), "amount": ocr("41.60", 0.88), "quality": ocr("3", 0.92)},
        dict(empty), dict(empty), dict(empty),
    ]  # fmt: skip
    return scan, rows


def _service(db: Database) -> SessionService:
    service = SessionService(db)
    service.start("Stanton", "Calliope", "", "mole")
    return service


def test_save_validate_and_duplicates(
    db: Database, layout: SlotLayout, fmt: ParquetFormat, profiles: dict[str, HudProfile]
) -> None:
    cov = coverage(fmt, layout)
    service = _service(db)
    scan, rows = _values()
    result = service.save(scan, rows, layout, cov, ship="mole")
    assert result.saved, result.issues

    again = service.save(*_values(), layout, cov, ship="mole")
    assert not again.saved and again.duplicate

    bad_scan, bad_rows = _values(mass="")
    bad_rows[1]["amount"] = FieldValue(text="40.00")
    issues = service.save(bad_scan, bad_rows, layout, cov, ship="mole").issues
    assert {i.column for i in issues} >= {"mass", "amount"}

    other = service.save(*_values(mass="9000", deposit="Iron"), layout, cov, ship="mole")
    assert any("Cluster deposit" in i.message for i in other.issues)

    stored = service.captures()
    assert len(stored) == 1
    assert stored[0].scan["mass"].confidence == pytest.approx(0.99)
    assert stored[0].context["ship"] == "mole"


def test_session_survives_restart(db: Database, layout: SlotLayout, fmt: ParquetFormat) -> None:
    service = _service(db)
    service.new_cluster()
    restored = SessionService(db)
    assert restored.session is not None
    assert restored.session.session_id == service.session.session_id  # type: ignore[union-attr]
    assert restored.cluster_number == 2


def test_batches_queue_only_on_upload_now_and_on_close(
    db: Database, layout: SlotLayout, fmt: ParquetFormat
) -> None:
    cov = coverage(fmt, layout)
    service = _service(db)
    for mass in range(5000, 5060):  # many scans: still nothing queued while the session runs
        assert service.save(*_values(str(mass)), layout, cov, ship="mole").saved
    assert db.due_batches() == []
    assert service.queue_upload() == 1  # Upload now
    service.save(*_values("7000"), layout, cov, ship="mole")
    assert service.close() == 2
    assert [(b.batch_number, b.is_final) for b in db.due_batches()] == [(1, False), (2, True)]


def _uploader(db: Database, fmt: ParquetFormat, tmp_path: Path) -> Uploader:
    return Uploader(
        db=db,
        store=StoreClient(STORE),
        current_format=lambda: fmt,
        identity=lambda: Identity(USER, "Mort13", "RoseCorp", "test"),
        export_dir=lambda: tmp_path / "export",
    )


def _mock_session(router: respx.Router) -> respx.Route:
    return router.post(f"{STORE}/api/session").mock(
        return_value=httpx.Response(
            200, json={"token": "tok", "sessionId": "x", "expiresAt": "2099-01-01T00:00:00.000Z"}
        )
    )


@respx.mock
def test_upload_success_and_reupload_after_edit(
    db: Database, layout: SlotLayout, fmt: ParquetFormat, tmp_path: Path
) -> None:
    cov = coverage(fmt, layout)
    service = _service(db)
    saved = service.save(*_values(), layout, cov, ship="mole")
    service.queue_upload()

    _mock_session(respx.mock)
    sent: list[httpx.Request] = []

    def upload(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"ok": True, "keys": ["k1", "k2", "k3"]})

    respx.post(f"{STORE}/api/upload").mock(side_effect=upload)
    [outcome] = _uploader(db, fmt, tmp_path).run_due()
    assert outcome.ok
    body = sent[0].content
    assert b'name="batchNumber"\r\n\r\n1' in body and b'name="isFinal"\r\n\r\nfalse' in body
    assert sent[0].headers["Authorization"] == "Bearer tok"
    exported = sorted(p.name for p in (tmp_path / "export").iterdir())
    assert exported[0] == f"{USER}_compositions_{service.session.session_id}_batch1.parquet"  # type: ignore[union-attr]
    scans = pq.read_table(io.BytesIO((tmp_path / "export" / exported[2]).read_bytes()))
    assert scans.column("mass").to_pylist() == [11826]
    assert db.upload_state(service.session.session_id) == {saved.capture_id: "uploaded"}  # type: ignore[union-attr]

    # Editing an uploaded scan queues it again
    editing = db.capture(saved.capture_id)
    scan, rows = _values(mass="11900")
    service.save(scan, rows, layout, cov, ship="mole", editing=editing)
    assert db.upload_state(service.session.session_id)[saved.capture_id] == "pending"  # type: ignore[union-attr]
    assert service.queue_upload() == 2


def _form(request: httpx.Request) -> dict[str, bytes]:
    """The fields and files of a multipart upload, by name."""
    boundary = request.headers["Content-Type"].split("boundary=")[1].encode()
    form: dict[str, bytes] = {}
    for part in request.content.split(b"--" + boundary)[1:-1]:
        head, _, body = part.partition(b"\r\n\r\n")
        name = re.search(rb'name="([^"]+)"', head)
        assert name is not None
        form[name[1].decode()] = body.removesuffix(b"\r\n")
    return form


def _mock_upload(router: respx.Router) -> list[dict[str, bytes]]:
    """Accepts every upload; returns the forms the Store received."""
    sent: list[dict[str, bytes]] = []

    def upload(request: httpx.Request) -> httpx.Response:
        sent.append(_form(request))
        return httpx.Response(200, json={"ok": True, "keys": ["k1", "k2", "k3"]})

    router.post(f"{STORE}/api/upload").mock(side_effect=upload)
    return sent


@respx.mock
def test_close_after_upload_still_sends_the_final_batch(
    db: Database, layout: SlotLayout, fmt: ParquetFormat, tmp_path: Path
) -> None:
    service = _service(db)
    service.save(*_values(), layout, coverage(fmt, layout), ship="mole")
    service.queue_upload()
    _mock_session(respx.mock)
    sent = _mock_upload(respx.mock)
    uploader = _uploader(db, fmt, tmp_path)
    uploader.run_due()

    assert service.close() == 2  # every scan is already uploaded: the final batch is empty
    [outcome] = uploader.run_due()
    assert outcome.ok and db.due_batches() == []
    assert [(f["batchNumber"], f["isFinal"]) for f in sent] == [(b"1", b"false"), (b"2", b"true")]
    # No rows, but the same columns as the session's scans, so the Store's format check passes
    first, final = (pq.read_table(io.BytesIO(f["scans"])) for f in sent)
    assert final.num_rows == 0 and final.schema == first.schema
    assert not [p for p in (tmp_path / "export").iterdir() if "batch2" in p.name]


@respx.mock
def test_session_without_scans_never_reaches_the_store(
    db: Database, layout: SlotLayout, fmt: ParquetFormat, tmp_path: Path
) -> None:
    service = _service(db)
    saved = service.save(*_values(), layout, coverage(fmt, layout), ship="mole")
    service.delete(saved.capture_id)
    service.close()  # 0 scans: the app sends FrontDesk a discard instead
    upload = respx.post(f"{STORE}/api/upload")
    [outcome] = _uploader(db, fmt, tmp_path).run_due()
    assert outcome.ok and not upload.called and db.due_batches() == []


@respx.mock
def test_rejected_batch_keeps_violations(
    db: Database, layout: SlotLayout, fmt: ParquetFormat, tmp_path: Path
) -> None:
    service = _service(db)
    service.save(*_values(), layout, coverage(fmt, layout), ship="mole")
    service.queue_upload()
    _mock_session(respx.mock)
    respx.post(f"{STORE}/api/upload").mock(
        return_value=httpx.Response(
            422, json={"error": "scans: does not match", "violations": ['missing column "x"']}
        )
    )
    [outcome] = _uploader(db, fmt, tmp_path).run_due()
    assert not outcome.ok and outcome.violations == ('missing column "x"',)
    summary = db.upload_summary()
    assert summary.failed_batches == 1 and "422" in (summary.last_error or "")
    assert db.due_batches(time.time() + 10**6) == []  # permanent: not retried automatically


@respx.mock
def test_rate_limit_and_expired_token(
    db: Database, layout: SlotLayout, fmt: ParquetFormat, tmp_path: Path
) -> None:
    service = _service(db)
    service.save(*_values(), layout, coverage(fmt, layout), ship="mole")
    service.queue_upload()
    session_route = _mock_session(respx.mock)
    respx.post(f"{STORE}/api/upload").mock(
        side_effect=[
            httpx.Response(401, json={"error": "expired"}),
            httpx.Response(429, json={"error": "slow down"}, headers={"Retry-After": "900"}),
        ]
    )  # fmt: skip
    before = time.time()
    [outcome] = _uploader(db, fmt, tmp_path).run_due()
    assert not outcome.ok
    assert session_route.call_count == 2  # the 401 fetched a fresh token
    [batch] = db.due_batches(time.time() + 10**6)
    assert batch.attempts == 1 and batch.next_attempt_at >= before + 900


@respx.mock
def test_a_batch_refused_for_want_of_a_login_waits_and_goes_out_after_it(
    db: Database, layout: SlotLayout, fmt: ParquetFormat, tmp_path: Path
) -> None:
    service = _service(db)
    service.save(*_values(), layout, coverage(fmt, layout), ship="mole")
    service.queue_upload()
    refused = {"error": "This ID belongs to a Discord account. Log in to upload."}
    session = respx.post(f"{STORE}/api/session").mock(
        return_value=httpx.Response(401, json=refused)
    )
    uploader = _uploader(db, fmt, tmp_path)
    uploader.store.id_key = "KEY"

    [outcome] = uploader.run_due()
    assert not outcome.ok and "Log in to upload" in outcome.message
    assert json.loads(session.calls.last.request.content)["idKey"] == "KEY"
    assert db.upload_summary().failed_batches == 0  # waiting, not given up
    assert db.due_batches() == []

    _mock_session(respx.mock)
    respx.post(f"{STORE}/api/upload").mock(return_value=httpx.Response(200, json={"keys": []}))
    db.retry_failed()  # what logging in does
    [outcome] = uploader.run_due()
    assert outcome.ok


def test_settings_from_before_device_keys_get_one_and_keep_it(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"user_id": USER, "user_name": "Mort"}), encoding="utf-8")

    first = load_settings(path)

    assert first.user_id == USER and re.fullmatch(r"[A-Za-z0-9_-]{43}", first.id_key)
    assert load_settings(path).id_key == first.id_key
    assert first.id_key not in repr(first)


def test_store_error_classification() -> None:
    with respx.mock:
        respx.post(f"{STORE}/api/session").mock(
            return_value=httpx.Response(400, json={"error": "bad"})
        )
        with pytest.raises(StoreError) as err:
            StoreClient(STORE).session_token("not-a-uuid", "x")
    assert err.value.permanent and err.value.status == 400
    with respx.mock:
        respx.post(f"{STORE}/api/session").mock(side_effect=httpx.ConnectError("offline"))
        with pytest.raises(StoreError) as err:
            StoreClient(STORE).session_token(USER, USER)
    assert not err.value.permanent and err.value.status is None
    assert json.dumps({"ok": 1})
