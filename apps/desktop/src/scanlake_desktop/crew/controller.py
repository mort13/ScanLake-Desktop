"""What the app knows and does about its shared session.

Without a shared session the controller still holds the clusters' done / need-help marks
(stored locally), so the Overview works the same alone. In a shared session it publishes the
own clusters, relays marks, the navigation target and (unless the player turned it off) where
the ship is, and keeps the room's state for the Overview's cards, the Crew tab and the Map.

The room does not echo a member's own changes back, so those are applied here at once.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from PySide6.QtCore import QObject, Signal

from scanlake_core.domain import crew
from scanlake_core.domain.crew import CrewSpot, Member, RoomState, SharedCluster
from scanlake_core.domain.navigation import ClusterSummary
from scanlake_core.domain.position import Position
from scanlake_desktop.crew.room_worker import GONE, ONLINE, OUTDATED, RoomWorker
from scanlake_desktop.db.database import Database, ShareRow

log = logging.getLogger(__name__)

# The ship's position goes to the room at most this often (positions are read about once a
# second), when it moved this far or changed zone, and at least this often while it is read,
# so the others can tell a parked ship from one whose position stopped coming.
POSITION_EVERY_S = 5.0
POSITION_MOVE_M = 50.0
POSITION_KEEPALIVE_S = 60.0


class CrewController(QObject):
    changed = Signal()  # cards, members or the connection changed (positions may have too)
    positions_changed = Signal()  # only where the other members' ships are
    notice = Signal(str, bool)  # text, urgent
    ended = Signal(str)  # the room is gone or too new: why (the session goes on alone)

    def __init__(
        self,
        db: Database,
        base_url: str,
        identity: Callable[[], tuple[str, str]],  # user id, display name
        profile: Callable[[], tuple[Sequence[str], str, str]],  # roles, ship, crew
        user_agent: str = "ScanLakeDesktop",
        worker_factory: Callable[..., Any] | None = None,  # RoomWorker
        share_position: bool = True,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        super().__init__()
        self.db = db
        self.base_url = base_url
        self._identity = identity
        self._profile = profile
        self._user_agent = user_agent
        self._worker_factory = worker_factory
        self._clock = clock
        self._wall_clock = wall_clock
        self.worker: Any = None
        self.share: ShareRow | None = None
        self.room: RoomState | None = None  # None: the session is not shared
        self.connection = ""  # "" (not shared) or a room_worker state
        self.synced = False  # a snapshot arrived on this connection
        self.own: list[ClusterSummary] = []
        self.target: str | None = None
        self.statuses: dict[str, tuple[str, bool]] = db.cluster_statuses()
        self._sent: dict[str, crew.Wire] = {}  # the room's copy of the own clusters
        self._hello: dict[str, Any] = {}
        self.share_position = share_position  # the others see where this ship is
        self._position: crew.Wire | None = None  # the newest own position, as the room takes it
        self._position_read = 0.0  # self._clock() when it was read
        self._position_sent: tuple[crew.Wire, float] | None = None  # the room's copy, and when
        self._clock_offset_ms = 0.0  # the room's clock minus this PC's

    # -- state ------------------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        """False when shared sessions are turned off (no Crew URL)."""
        return bool(self.base_url)

    @property
    def shared(self) -> bool:
        return self.share is not None

    @property
    def online(self) -> bool:
        return self.shared and self.connection == ONLINE and self.synced

    def cards(self) -> list[SharedCluster]:
        """The Overview's cards, in order."""
        statuses = {cluster_id: status for cluster_id, (status, _) in self.statuses.items()}
        return crew.build_cards(self.own, statuses, self.room, self.target)

    def others_clusters(self) -> list[ClusterSummary]:
        """The other members' clusters, as last heard (also while the connection is down)."""
        return [card.summary for card in self.cards() if not card.mine]

    def members(self) -> list[Member]:
        return list(self.room.members.values()) if self.room is not None else []

    def crews(self) -> list[str]:
        """The crew names in use, for the Crew tab's suggestions."""
        return sorted({m.crew for m in self.members() if m.crew}, key=str.lower)

    def spots(self) -> list[CrewSpot]:
        """Where the other members' ships are (those who share it and are online)."""
        if self.room is None or not self.synced:
            return []
        return crew.crew_spots(self.room, self._clock_offset_ms)

    def target_of(self, user_id: str) -> str:
        """ "#3 · Gold" a member is heading to, or ""."""
        if self.room is None:
            return ""
        cluster_id = self.target if user_id == self.room.you else self.room.enroute.get(user_id)
        card = next((c for c in self.cards() if c.cluster_id == cluster_id), None)
        return crew.label(card.summary) if card else ""

    # -- joining and leaving ----------------------------------------------------------------

    def open(self, share: ShareRow) -> None:
        """Connects to the room of a shared session (and reconnects for as long as it lasts)."""
        self.close()
        self.share = share
        self.room = RoomState()
        self._build_hello()
        self.worker = (self._worker_factory or RoomWorker)(
            self.base_url, share.code, lambda: self._hello, self._user_agent
        )
        self.worker.message.connect(self._on_message)
        self.worker.connection_changed.connect(self._on_connection)
        self.worker.start()
        self.changed.emit()

    def close(self) -> None:
        """Leaves the room (the session itself is untouched)."""
        if self.worker is not None:
            self.worker.message.disconnect(self._on_message)
            self.worker.connection_changed.disconnect(self._on_connection)
            self.worker.stop()
            self.worker = None
        had = self.share is not None
        self.share, self.room, self.connection, self.synced = None, None, "", False
        self._sent = {}
        self._position_sent = None
        if had:
            self.changed.emit()

    def rejoin(self) -> None:
        """The identity changed (Discord login): say hello again under the new user id."""
        if self.share is not None:
            self.open(self.share)

    # -- what this player does --------------------------------------------------------------

    def publish(self, own: Sequence[ClusterSummary]) -> None:
        """The own clusters as they are now; the room gets what changed."""
        self.own = list(own)
        if self.online:
            self._sync_clusters()

    def set_status(self, cluster_id: str, status: str) -> None:
        """Marks a cluster open, done or need help: an own one always, another member's only
        while connected."""
        if status not in crew.STATUSES:
            return
        mine = any(s.cluster_id == cluster_id for s in self.own)
        if not mine and not self.online:
            return
        if mine:
            dirty = self.shared and not self.online  # sent after the next snapshot
            self.db.set_cluster_status(cluster_id, status, dirty)
            self.statuses[cluster_id] = (status, dirty)
        if self.online and self.room is not None:
            known = self.room.clusters.get(cluster_id)
            if known is not None:
                known["status"] = status
                self._send({"t": "status", "clusterId": cluster_id, "status": status})
        self.changed.emit()

    def set_target(self, cluster_id: str | None) -> None:
        """The cluster this player navigates to (None: none), for the others to see."""
        if cluster_id == self.target:
            return
        self.target = cluster_id
        self._hello = {**self._hello, "target": cluster_id}
        if self.online:
            self._send({"t": "enroute", "clusterId": cluster_id})
        self.changed.emit()

    def publish_position(self, position: Position | None) -> None:
        """The ship's newest position (None: this read had none, the last one stays). It goes
        to the room while sharing it is on, as often as POSITION_* above allow."""
        if position is None:
            return
        wire = crew.position_to_wire(position)
        if wire is None:
            return
        self._position, self._position_read = wire, self._clock()
        self._send_position()

    def set_share_position(self, on: bool) -> None:
        """Whether the others see where this ship is; off takes it off their maps at once."""
        if on == self.share_position:
            return
        self.share_position = on
        if on:
            self._send_position(fresh_only=True)
        elif self._position_sent is not None:
            self._position_sent = None
            if self.online:
                self._send({"t": "position", "position": None})
        self.changed.emit()

    def _send_position(self, fresh_only: bool = False) -> None:
        """Sends the newest own position if it is due. `fresh_only`: a first send (sharing
        turned on, a new connection) and only if it was read lately: the room stamps it now."""
        wire = self._position
        if wire is None or not self.share_position or not self.online:
            return
        now = self._clock()
        if fresh_only:
            if now - self._position_read > POSITION_KEEPALIVE_S:
                return
        elif self._position_sent is not None:
            sent, at = self._position_sent
            if now - at < POSITION_EVERY_S:
                return
            due = now - at >= POSITION_KEEPALIVE_S
            if not due and not crew.position_moved(sent, wire, POSITION_MOVE_M):
                return
        self._send({"t": "position", "position": wire})
        self._position_sent = (wire, now)

    def set_profile(self) -> None:
        """Name, roles, ship or crew changed (the callables given at creation have them)."""
        self._build_hello()
        room = self.room
        if room is None:
            return
        hello = self._hello
        me = room.members.get(room.you)
        if me is not None:
            room.members[room.you] = replace(
                me,
                name=hello["name"],
                roles=tuple(hello["roles"]),
                ship=hello["ship"],
                crew=hello["crew"],
            )
        if self.online:
            self._send({"t": "profile", **{k: hello[k] for k in ("name", "roles", "ship", "crew")}})
        self.changed.emit()

    # -- from the room ----------------------------------------------------------------------

    def _on_connection(self, state: str) -> None:
        self.connection = state
        if state != ONLINE:
            self.synced = False
        if state in (GONE, OUTDATED):
            why = (
                "The shared session has ended; yours goes on alone."
                if state == GONE
                else "The shared session needs a newer ScanLake Desktop; yours goes on alone."
            )
            if self.share is not None:
                self.db.end_share(self.share.session_id)
            self.close()
            self.ended.emit(why)
            return
        self.changed.emit()

    def _on_message(self, message: dict[str, Any]) -> None:
        room = self.room
        if room is None:
            return
        kind = message.get("t")
        if kind == "error":
            log.info("shared session: %s", message.get("message"))
            return
        if kind == "snapshot":
            room.apply(message)
            self.synced = True
            if room.server_now_ms:
                self._clock_offset_ms = room.server_now_ms - self._wall_clock() * 1000.0
            self._reconcile()
            self.changed.emit()
            return
        if not self.synced:
            return
        if kind in ("position", "position_cleared"):  # often: only the map and the Crew tab
            room.apply(message)
            self.positions_changed.emit()
            return
        note = crew.notice_for(message, room, {s.cluster_id: s for s in self.own})
        room.apply(message)
        if kind == "status":
            cluster_id = str(message.get("clusterId"))
            status = message.get("status")
            if any(s.cluster_id == cluster_id for s in self.own) and status in crew.STATUSES:
                self.db.set_cluster_status(cluster_id, status)
                self.statuses[cluster_id] = (status, False)
        if note is not None:
            self.notice.emit(note.text, note.urgent)
        self.changed.emit()

    def _reconcile(self) -> None:
        """After a snapshot: marks made while offline go to the room, the room's marks of the
        own clusters come here, and the room gets the own clusters as they are now."""
        room = self.room
        assert room is not None
        own_ids = {s.cluster_id for s in self.own}
        self._sent = {}
        for cluster_id, wire in room.clusters.items():
            if cluster_id not in own_ids:
                continue
            self._sent[cluster_id] = crew.payload(wire)
            local, dirty = self.statuses.get(cluster_id, (crew.OPEN, False))
            theirs = wire.get("status")
            if dirty:
                if theirs != local:
                    wire["status"] = local
                    self._send({"t": "status", "clusterId": cluster_id, "status": local})
                self.db.set_cluster_status(cluster_id, local)
                self.statuses[cluster_id] = (local, False)
            elif theirs in crew.STATUSES and theirs != local:
                self.db.set_cluster_status(cluster_id, theirs)
                self.statuses[cluster_id] = (theirs, False)
        self._sync_clusters()
        if self.target is not None and room.enroute.get(room.you) != self.target:
            self._send({"t": "enroute", "clusterId": self.target})
        room.enroute.pop(room.you, None)  # the own target is `self.target`
        self._position_sent = None  # a new connection: the room has none of this client's
        self._send_position(fresh_only=True)

    def _sync_clusters(self) -> None:
        upsert, remove = crew.diff_clusters(self.own, self._sent)
        if not upsert and not remove:
            return
        room = self.room
        for wire in upsert:
            cluster_id = wire["clusterId"]
            self._sent[cluster_id] = wire
            status, dirty = self.statuses.get(cluster_id, (crew.OPEN, False))
            if dirty:  # a new cluster takes its mark along
                self.db.set_cluster_status(cluster_id, status)
                self.statuses[cluster_id] = (status, False)
            if room is not None:
                known = room.clusters.get(cluster_id, {})
                room.clusters[cluster_id] = {
                    **wire,
                    "ownerId": room.you,
                    "status": known.get("status", status),
                }
        for cluster_id in remove:
            self._sent.pop(cluster_id, None)
            if room is not None:
                room.clusters.pop(cluster_id, None)
        marked = [
            {**wire, "status": self.statuses.get(wire["clusterId"], (crew.OPEN, False))[0]}
            for wire in upsert
        ]
        for i, batch in enumerate(list(crew.cluster_batches(marked)) or [[]]):
            self._send({"t": "clusters", "upsert": batch, "remove": remove if i == 0 else []})

    # -- internals --------------------------------------------------------------------------

    def _build_hello(self) -> None:
        user_id, name = self._identity()
        roles, ship, group = self._profile()
        self._hello = {
            "t": "hello",
            "v": crew.PROTOCOL_VERSION,
            "userId": user_id,
            "clientId": self.share.client_id if self.share else "",
            "name": (name.strip() or "Player")[: crew.NAME_MAX],
            "roles": [r for r in crew.ROLES if r in roles],
            "ship": ship.strip()[: crew.NAME_MAX],
            "crew": group.strip()[: crew.NAME_MAX],
            "target": self.target,
        }

    def _send(self, message: dict[str, Any]) -> None:
        if self.worker is not None:
            self.worker.send(message)
