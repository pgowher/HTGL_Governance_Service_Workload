#!/usr/bin/env python3
"""Serialized record sizes for governance-control-plane event classes.

Replaces the v1 byte guesses (320/256/384/128 and 512/448/768/256) with
measured sizes of standards-aligned records in three encodings:

* canonical JSON (UTF-8, sorted keys, no whitespace; binary as base64url,
  UUIDs as 36-char strings, timestamps as RFC 3339 strings);
* CBOR (RFC 8949; binary as byte strings, UUIDs as 16-byte strings,
  timestamps as integer epoch milliseconds);
* Protocol Buffers wire format (proto3 semantics; field numbers in
  declaration order; bytes as length-delimited, enums as varints,
  timestamps as fixed64 milliseconds).

The CBOR and Protobuf encoders are small, deterministic implementations of
the subsets needed here (no third-party dependency). Field lists follow the
standards named in each schema; values are deterministic synthetic examples
with realistic lengths. Signature (Ed25519, 64 B) and hash (SHA-256, 32 B)
fields are included in every record and also reported separately.

Usage:  python schemas.py   -> data/model/schema_record_sizes.csv
"""

from __future__ import annotations

import base64
import json
import struct
import uuid
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "model"
TS_MS = 1_795_000_000_000  # fixed example timestamp (2026-11), deterministic


# --------------------------------------------------------------------------- #
# Field model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Field:
    name: str
    kind: str  # uuid | bytes | str | enum | uint | float | ts | strlist
    value: object


def _u(seed: str) -> uuid.UUID:
    return uuid.uuid5(uuid.NAMESPACE_URL, f"htgl:{seed}")


def _b(n: int, seed: str) -> bytes:
    out, i = b"", 0
    while len(out) < n:
        out += uuid.uuid5(uuid.NAMESPACE_OID, f"{seed}:{i}").bytes
        i += 1
    return out[:n]


SCHEMAS: dict[str, dict] = {
    "consent_state_change": {
        "standard": "ISO/IEC TS 27560 consent record + CDR consent arrangement",
        "fields": [
            Field("record_id", "uuid", _u("c1")), Field("arrangement_id", "uuid", _u("c2")),
            Field("consumer_ref", "bytes", _b(32, "subject-pseudonym")),
            Field("data_holder_id", "uuid", _u("c3")), Field("recipient_id", "uuid", _u("c4")),
            Field("event_type", "enum", 2), Field("purpose", "str", "Energy usage insights and plan comparison"),
            Field("scopes", "strlist", ["energy:accounts.basic:read", "energy:accounts.detail:read",
                                        "energy:electricity.usage:read"]),
            Field("sharing_duration_s", "uint", 31_536_000), Field("timestamp", "ts", TS_MS),
            Field("prev_hash", "bytes", _b(32, "prev")), Field("signature", "bytes", _b(64, "sig-c")),
        ],
    },
    "authorization_decision": {
        "standard": "IEC 62351-8 RBAC / XACML-style decision record",
        "fields": [
            Field("decision_id", "uuid", _u("a1")), Field("arrangement_id", "uuid", _u("c2")),
            Field("requester_id", "uuid", _u("c4")),
            Field("resource", "str", "/energy/electricity/servicepoints/{id}/usage"),
            Field("action", "enum", 1), Field("decision", "enum", 1), Field("policy_version", "uint", 42),
            Field("timestamp", "ts", TS_MS), Field("signature", "bytes", _b(64, "sig-a")),
        ],
    },
    "failed_authorization": {
        "standard": "Decision record with error (FAPI/CDR error codes)",
        "fields": [
            Field("decision_id", "uuid", _u("f1")), Field("arrangement_id", "uuid", _u("c2")),
            Field("requester_id", "uuid", _u("c4")),
            Field("resource", "str", "/energy/electricity/servicepoints/{id}/usage"),
            Field("action", "enum", 1), Field("decision", "enum", 2),
            Field("error_code", "str", "urn:au-cds:error:cds-all:Authorisation/Unauthorized"),
            Field("timestamp", "ts", TS_MS), Field("signature", "bytes", _b(64, "sig-f")),
        ],
    },
    "revocation_notice": {
        "standard": "CDR arrangement revocation (RFC 7009-style) notification",
        "fields": [
            Field("notice_id", "uuid", _u("r1")), Field("arrangement_id", "uuid", _u("c2")),
            Field("issuer_id", "uuid", _u("c3")), Field("target_id", "uuid", _u("c4")),
            Field("reason", "enum", 1), Field("timestamp", "ts", TS_MS),
            Field("signature", "bytes", _b(64, "sig-r")),
        ],
    },
    "der_metadata_change": {
        "standard": "IEEE 2030.5 DERCapability/DERSettings subset + AEMO DER Register device fields",
        "fields": [
            Field("der_id", "uuid", _u("d1")), Field("nmi", "str", "4103123456"),
            Field("device_type", "enum", 3), Field("manufacturer", "str", "Example Inverters Pty Ltd"),
            Field("model", "str", "EX-H5K-AU"), Field("serial", "str", "EXH5K2025110042"),
            Field("firmware", "str", "3.14.2"), Field("rated_kva", "float", 5.0),
            Field("rated_kwh", "float", 13.5), Field("change_type", "enum", 4),
            Field("timestamp", "ts", TS_MS), Field("prev_hash", "bytes", _b(32, "prev-d")),
            Field("signature", "bytes", _b(64, "sig-d")),
        ],
    },
    "integrity_checkpoint": {
        "standard": "RFC 9162 signed tree head",
        "fields": [
            Field("log_id", "bytes", _b(32, "log")), Field("tree_size", "uint", 12_345_678_901),
            Field("timestamp", "ts", TS_MS), Field("root_hash", "bytes", _b(32, "root")),
            Field("signature", "bytes", _b(64, "sig-i")),
        ],
    },
    "housekeeping": {
        "standard": "Key rotation / policy distribution notice (generic signed control message)",
        "fields": [
            Field("message_id", "uuid", _u("h1")), Field("issuer_id", "uuid", _u("c3")),
            Field("message_type", "enum", 1), Field("payload_digest", "bytes", _b(32, "payload")),
            Field("effective_from", "ts", TS_MS), Field("timestamp", "ts", TS_MS),
            Field("signature", "bytes", _b(64, "sig-h")),
        ],
    },
}


# --------------------------------------------------------------------------- #
# Encoders
# --------------------------------------------------------------------------- #
def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _rfc3339(ms: int) -> str:
    import datetime as dt
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"


def encode_json(fields: list[Field]) -> bytes:
    obj = {}
    for f in fields:
        v = f.value
        if f.kind == "uuid":
            v = str(v)
        elif f.kind == "bytes":
            v = _b64(v)
        elif f.kind == "ts":
            v = _rfc3339(v)
        obj[f.name] = v
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _cbor_head(major: int, n: int) -> bytes:
    if n < 24:
        return bytes([major << 5 | n])
    for ai, fmt in ((24, ">B"), (25, ">H"), (26, ">I"), (27, ">Q")):
        if n < 1 << (8 * struct.calcsize(fmt)):
            return bytes([major << 5 | ai]) + struct.pack(fmt, n)
    raise ValueError(n)


def _cbor(value: object) -> bytes:
    if isinstance(value, bool):
        return b"\xf5" if value else b"\xf4"
    if isinstance(value, int):
        return _cbor_head(0, value) if value >= 0 else _cbor_head(1, -1 - value)
    if isinstance(value, float):
        return b"\xfb" + struct.pack(">d", value)
    if isinstance(value, bytes):
        return _cbor_head(2, len(value)) + value
    if isinstance(value, str):
        raw = value.encode()
        return _cbor_head(3, len(raw)) + raw
    if isinstance(value, list):
        return _cbor_head(4, len(value)) + b"".join(_cbor(v) for v in value)
    if isinstance(value, dict):  # RFC 8949 core deterministic encoding: sort by encoded key
        items = sorted((_cbor(k), _cbor(v)) for k, v in value.items())
        return _cbor_head(5, len(items)) + b"".join(k + v for k, v in items)
    raise TypeError(type(value))


def encode_cbor(fields: list[Field]) -> bytes:
    obj = {}
    for f in fields:
        v = f.value.bytes if f.kind == "uuid" else f.value
        obj[f.name] = v
    return _cbor(obj)


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def encode_protobuf(fields: list[Field]) -> bytes:
    out = bytearray()
    for number, f in enumerate(fields, start=1):
        if f.kind in ("enum", "uint"):
            out += _varint(number << 3 | 0) + _varint(int(f.value))
        elif f.kind == "ts":
            out += _varint(number << 3 | 1) + struct.pack("<Q", f.value)
        elif f.kind == "float":
            out += _varint(number << 3 | 1) + struct.pack("<d", f.value)
        elif f.kind in ("uuid", "bytes", "str"):
            raw = f.value.bytes if f.kind == "uuid" else (f.value if f.kind == "bytes" else f.value.encode())
            out += _varint(number << 3 | 2) + _varint(len(raw)) + raw
        elif f.kind == "strlist":
            for s in f.value:
                raw = s.encode()
                out += _varint(number << 3 | 2) + _varint(len(raw)) + raw
        else:
            raise TypeError(f.kind)
    return bytes(out)


def crypto_bytes(fields: list[Field]) -> int:
    return sum(len(f.value) for f in fields if f.kind == "bytes"
               and f.name in ("signature", "prev_hash", "root_hash", "payload_digest"))


def record_sizes() -> pd.DataFrame:
    rows = []
    for name, spec in SCHEMAS.items():
        fields = spec["fields"]
        rows.append({
            "event_class": name, "standard": spec["standard"], "n_fields": len(fields),
            "bytes_json": len(encode_json(fields)), "bytes_cbor": len(encode_cbor(fields)),
            "bytes_protobuf": len(encode_protobuf(fields)),
            "bytes_crypto_raw": crypto_bytes(fields),
        })
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    table = record_sizes()
    table.to_csv(OUT / "schema_record_sizes.csv", index=False)
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
