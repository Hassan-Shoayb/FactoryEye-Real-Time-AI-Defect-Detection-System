import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from contextlib import closing
from tempfile import NamedTemporaryFile
from typing import Optional

from api.database import DefectAuditDatabase, audit_db
from api.schemas import LedgerBlock, LedgerStatusResponse, LedgerVerifyResponse, SealBatchRequest, TamperAuditFinding


GENESIS_BATCH = "GENESIS-COIL-BATCH-000"
ZERO_HASH = "0" * 64
ALL_STATIONS = "ALL_STATIONS"


class BatchNotFoundError(ValueError):
    """The batch or station has no inspection evidence to seal."""


class LedgerIntegrityError(ValueError):
    """An existing integrity failure prevents appending a new seal."""


def _canonical_hash(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CryptographicLedgerEngine:
    """Verifies durable, signed snapshots of batch inspection evidence."""

    def __init__(self, database: DefectAuditDatabase = audit_db, secret_key: Optional[str] = None):
        self.database = database
        self.secret_key = secret_key or os.getenv("FACTORYEYE_LEDGER_SECRET") or self._local_signing_key()
        with closing(self.database.get_connection()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            existing_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'ledger_blocks'").fetchone()
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ledger_blocks (
                    block_height INTEGER PRIMARY KEY,
                    block_hash TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    merkle_root TEXT NOT NULL,
                    timestamp_utc REAL NOT NULL,
                    datetime_iso TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    station_id TEXT,
                    inspection_count INTEGER NOT NULL,
                    through_inspection_id INTEGER NOT NULL,
                    record_count INTEGER NOT NULL,
                    signature TEXT NOT NULL,
                    sealed_by TEXT NOT NULL,
                    notes TEXT NOT NULL
                )
            """)
            if existing_table is None:
                self._insert_block(conn, self._new_block(GENESIS_BATCH, None, "Ledger trust anchor", []))

    def _local_signing_key(self) -> str:
        key_path = self.database.db_path.with_suffix(self.database.db_path.suffix + ".ledger-key")
        if not key_path.exists():
            # Publish the entire private key at once when multiple workers start together.
            with NamedTemporaryFile(mode="w", dir=key_path.parent, delete=False) as key_file:
                key_file.write(secrets.token_hex(32))
                key_file.flush()
                os.fsync(key_file.fileno())
                temporary_path = key_file.name
            try:
                os.link(temporary_path, key_path)
            except FileExistsError:
                pass
            finally:
                os.unlink(temporary_path)
        key = key_path.read_text(encoding="utf-8").strip()
        if not key:
            raise ValueError(f"Ledger signing key file is empty: {key_path}")
        return key

    def _sign_hash(self, block_hash: str) -> str:
        return hmac.new(self.secret_key.encode(), block_hash.encode(), hashlib.sha256).hexdigest()

    @staticmethod
    def compute_merkle_root(inspections: list[dict]) -> str:
        if not inspections:
            return _canonical_hash([])
        level = [_canonical_hash(inspection) for inspection in inspections]
        while len(level) > 1:
            if len(level) % 2:
                level.append(level[-1])
            level = [hashlib.sha256((level[i] + level[i + 1]).encode()).hexdigest()
                     for i in range(0, len(level), 2)]
        return level[0]

    def _new_block(self, batch_id, station_id, notes, inspections, previous=None) -> dict:
        now = time.time()
        block = {
            "block_height": previous["block_height"] + 1 if previous else 0,
            "previous_hash": previous["block_hash"] if previous else ZERO_HASH,
            "merkle_root": self.compute_merkle_root(inspections),
            "timestamp_utc": now,
            "datetime_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "batch_id": batch_id,
            "station_id": station_id,
            "inspection_count": len(inspections),
            "through_inspection_id": inspections[-1]["id"] if inspections else 0,
            "record_count": sum(len(inspection["defects"]) for inspection in inspections),
            "sealed_by": "FactoryEye Audit Ledger",
            "notes": notes,
        }
        block["block_hash"] = _canonical_hash(block)
        block["signature"] = self._sign_hash(block["block_hash"])
        return block

    @staticmethod
    def _insert_block(conn: sqlite3.Connection, block: dict) -> None:
        conn.execute("""
            INSERT INTO ledger_blocks (
                block_height, block_hash, previous_hash, merkle_root, timestamp_utc, datetime_iso,
                batch_id, station_id, inspection_count, through_inspection_id, record_count, signature, sealed_by, notes
            ) VALUES (
                :block_height, :block_hash, :previous_hash, :merkle_root, :timestamp_utc, :datetime_iso,
                :batch_id, :station_id, :inspection_count, :through_inspection_id, :record_count, :signature, :sealed_by, :notes
            )
        """, block)

    @staticmethod
    def _list_blocks(conn: sqlite3.Connection) -> list[dict]:
        return [dict(row) for row in conn.execute("SELECT * FROM ledger_blocks ORDER BY block_height")]

    @staticmethod
    def _latest_scope_block(blocks, batch_id, station_id) -> Optional[dict]:
        return next((block for block in reversed(blocks)
                     if block["block_height"] > 0 and block["batch_id"] == batch_id
                     and block["station_id"] == station_id), None)

    def seal_batch(self, req: SealBatchRequest) -> LedgerBlock:
        station_id = None if req.station_id in (None, ALL_STATIONS) else req.station_id
        batch_id = req.batch_id
        with closing(self.database.get_connection()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            blocks = self._list_blocks(conn)
            if not blocks or self._verify_blocks(conn, blocks):
                raise LedgerIntegrityError("The existing ledger failed verification.")
            inspections = self.database.get_batch_evidence(conn, batch_id, station_id)
            if not inspections:
                raise BatchNotFoundError("No inspections were recorded for this batch and station.")
            previous_scope = self._latest_scope_block(blocks, batch_id, station_id)
            if previous_scope and inspections[-1]["id"] == previous_scope["through_inspection_id"]:
                return LedgerBlock(**previous_scope)
            block = self._new_block(batch_id, station_id, req.notes or "", inspections, blocks[-1])
            self._insert_block(conn, block)
            return LedgerBlock(**block)

    def _verify_blocks(self, conn, blocks, through_block=None) -> list[TamperAuditFinding]:
        findings = []
        previous_hash = ZERO_HASH
        for index, block in enumerate(blocks):
            header = {k: v for k, v in block.items() if k not in ("block_hash", "signature")}
            expected_hash = _canonical_hash(header)
            expected_signature = self._sign_hash(block["block_hash"])
            check = None
            if block["block_height"] != index or block["previous_hash"] != previous_hash:
                check = (previous_hash, block["previous_hash"], "Broken block height or previous hash link.")
            elif expected_hash != block["block_hash"]:
                check = (expected_hash, block["block_hash"], "The signed block header changed.")
            elif not hmac.compare_digest(expected_signature.encode(), str(block["signature"]).encode()):
                check = (block["block_hash"], block["block_hash"], "The block signature could not be verified.")
            elif index > 0:
                inspections = self.database.get_batch_evidence(
                    conn, block["batch_id"], block["station_id"], block["through_inspection_id"],
                )
                evidence_root = self.compute_merkle_root(inspections)
                if evidence_root != block["merkle_root"]:
                    check = (block["merkle_root"], evidence_root, "Stored inspection evidence changed.")
            if check:
                expected, actual, details = check
                findings.append(TamperAuditFinding(block_height=block["block_height"], batch_id=block["batch_id"],
                                                   expected_hash=expected, recomputed_hash=actual,
                                                   status="TAMPERED", details=details))
            previous_hash = block["block_hash"]
            if through_block is not None and index >= through_block:
                break
        return findings

    def verify_chain(self) -> LedgerVerifyResponse:
        with closing(self.database.get_connection()) as conn:
            conn.execute("BEGIN")
            blocks = self._list_blocks(conn)
            findings = self._verify_blocks(conn, blocks)
        verified = bool(blocks) and not findings
        return LedgerVerifyResponse(
            verified=verified,
            total_blocks_verified=len(blocks),
            chain_status="CHAIN_IMMUTABLE_AND_VALID" if verified else "TAMPER_DETECTED",
            audit_timestamp_utc=time.time(),
            message="Ledger signatures and stored inspection evidence verified." if verified else "Ledger verification failed.",
            findings=findings,
        )

    def get_status(self) -> LedgerStatusResponse:
        with closing(self.database.get_connection()) as conn:
            conn.execute("BEGIN")
            blocks = self._list_blocks(conn)
            verified = bool(blocks) and not self._verify_blocks(conn, blocks)
            sealed_count = conn.execute("""
                SELECT COUNT(*) FROM defect_records d JOIN inspection_events i ON i.id = d.inspection_id
                WHERE EXISTS (
                    SELECT 1 FROM ledger_blocks b WHERE b.block_height > 0 AND b.batch_id = i.batch_id
                    AND (b.station_id IS NULL OR b.station_id = i.station_id) AND i.id <= b.through_inspection_id
                )
            """).fetchone()[0]
        return LedgerStatusResponse(
            block_height=blocks[-1]["block_height"] if blocks else 0,
            genesis_hash=blocks[0]["block_hash"] if blocks else ZERO_HASH,
            latest_block_hash=blocks[-1]["block_hash"] if blocks else ZERO_HASH,
            total_sealed_records=sealed_count,
            chain_integrity="VALID" if verified else "TAMPER_DETECTED",
            last_verified_at=time.time() if verified else None,
        )

    def list_blocks(self) -> list[LedgerBlock]:
        with closing(self.database.get_connection()) as conn:
            return [LedgerBlock(**block) for block in self._list_blocks(conn)]

    def get_certificate_report(self, batch_id: str, station_id: Optional[str] = None) -> tuple[dict, dict]:
        if station_id == ALL_STATIONS:
            station_id = None
        with closing(self.database.get_connection()) as conn:
            conn.execute("BEGIN")
            stats = self.database.get_summary_stats(batch_id, station_id, connection=conn)
            blocks = self._list_blocks(conn)
            block = self._latest_scope_block(blocks, batch_id, station_id)
            if block is None:
                return stats, {"status": "unsealed"}
            if self._verify_blocks(conn, blocks, through_block=block["block_height"]):
                return stats, {"status": "verification_failed"}
            if stats["total_inspections"] != block["inspection_count"]:
                return stats, {"status": "unsealed_updates"}
            return stats, {**block, "status": "verified"}


ledger_engine = CryptographicLedgerEngine()
