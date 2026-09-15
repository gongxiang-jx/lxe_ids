"""Edge-IIoTset column audit and forbidden column check."""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter

CSV_PATH = "data/raw/edge/Edge-IIoTset dataset/Selected dataset for ML and DL/ML-EdgeIIoT-dataset.csv"
OUTPUT_DIR = Path("outputs/tables")

CATEGORICAL_PATTERNS = {
    "http.request.method": "HTTP method (GET/POST...) — categorical enum",
    "http.referer": "HTTP referrer — pre-encoded categorical",
    "http.request.version": "HTTP version — categorical enum",
    "http.response": "HTTP response code — categorical (success/failure indicator)",
    "http.tls_port": "TLS port flag — categorical binary flag",
    "dns.qry.name": "DNS query name — pre-encoded categorical (check HC)",
    "dns.qry.qu": "DNS query question count — numeric count",
    "dns.qry.type": "DNS query type (A/AAAA/MX/...) — categorical enum",
    "dns.qry.name.len": "DNS query name length — numeric length",
    "dns.retransmission": "DNS retransmission flag — categorical binary",
    "dns.retransmit_request": "DNS retransmit request flag — categorical binary",
    "dns.retransmit_request_in": "DNS retransmit request in flag — categorical binary",
    "mqtt.conack.flags": "MQTT CONNACK flags — categorical enum",
    "mqtt.conflag.cleansess": "MQTT clean session flag — categorical binary",
    "mqtt.conflags": "MQTT connect flags — categorical enum",
    "mqtt.hdrflags": "MQTT header flags — categorical enum",
    "mqtt.msg_decoded_as": "MQTT message decoded type — categorical enum",
    "mqtt.msgtype": "MQTT message type — categorical enum",
    "mqtt.protoname": "MQTT protocol name — categorical enum",
    "mqtt.topic": "MQTT topic name — pre-encoded categorical",
    "mqtt.ver": "MQTT version — categorical enum",
    "mqtt.topic_len": "MQTT topic length — numeric length",
    "mqtt.len": "MQTT length — numeric field length",
    "mqtt.proto_len": "MQTT protocol length — numeric",
    "mqtt.msg": "MQTT raw message content — forbidden payload",
    "tcp.connection.fin": "TCP FIN flag — categorical binary",
    "tcp.connection.rst": "TCP RST flag — categorical binary",
    "tcp.connection.syn": "TCP SYN flag — categorical binary",
    "tcp.connection.synack": "TCP SYN-ACK flag — categorical binary",
    "tcp.flags": "TCP flags bitmask — categorical enum (pre-encoded)",
    "tcp.flags.ack": "TCP ACK flag — categorical binary",
    "tcp.checksum": "TCP checksum — numeric (wide range)",
    "tcp.len": "TCP segment length — numeric",
    "tcp.ack": "TCP ACK number — numeric (wide range)",
    "tcp.ack_raw": "TCP raw ACK number — numeric (wide range)",
    "tcp.seq": "TCP sequence number — numeric (wide range)",
    "arp.opcode": "ARP opcode (1=REQ, 2=REPLY) — categorical enum",
    "arp.hw.size": "ARP hardware size — numeric",
    "icmp.unused": "ICMP unused field — near-constant categorical",
    "icmp.checksum": "ICMP checksum — numeric",
    "icmp.seq_le": "ICMP sequence LE — numeric",
    "udp.time_delta": "UDP time delta — numeric",
    "udp.stream": "UDP stream index — numeric",
    "mbtcp.len": "Modbus TCP length — numeric",
    "mbtcp.trans_id": "Modbus TCP transaction ID — numeric",
    "mbtcp.unit_id": "Modbus TCP unit ID — categorical (pre-encoded)",
    "http.content_length": "HTTP content length — numeric",
}

FORBIDDEN_BY_NAME = {
    "frame.time", "frame.time_epoch", "frame.time_delta", "frame.time_relative",
    "frame.len", "frame.cap_len", "frame.number", "frame.protocols",
    "ip.src_host", "ip.dst_host", "ip.src", "ip.dst", "ip.addr", "ip.host",
    "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
    "arp.src.hw_mac", "arp.dst.hw_mac",
    "eth.src", "eth.dst", "eth.addr",
    "icmp.transmit_timestamp",
    "tcp.srcport", "tcp.dstport", "udp.port",
    "tcp.payload", "tcp.options",
    "http.file_data", "http.request.full_uri", "http.request.uri.query",
    "mqtt.msg",
}

REQUIRED_FORBIDDEN = [
    "frame.time", "ip.src_host", "ip.dst_host",
    "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
    "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp",
    "http.request.uri.query", "tcp.options", "tcp.payload",
    "tcp.srcport", "tcp.dstport", "udp.port", "mqtt.msg",
    "Attack_label", "Attack_type",
]

def _clean(val):
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    return str(val)

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV_PATH, low_memory=False)

    rows = []
    for col in df.columns:
        col_series = df[col]
        dtype = str(col_series.dtype)
        uniq = int(col_series.nunique())
        miss = int(col_series.isna().sum())
        miss_r = round(miss / len(df), 4)
        sample = col_series.dropna().unique()[:5].tolist()
        sample_clean = str([_clean(v) for v in sample])[:200]

        semantic = CATEGORICAL_PATTERNS.get(col, "")
        is_label = col in ("Attack_label", "attack_label")
        is_attack_type = col in ("Attack_type", "attack_type")
        is_forbidden = col in FORBIDDEN_BY_NAME
        is_hc = uniq > 1000 or (uniq / max(len(df), 1)) > 0.5

        if is_label:
            decision, final_type, type_reason = "remove", "NA", "binary label column"
        elif is_attack_type:
            decision, final_type, type_reason = "remove", "NA", "multiclass attack type column"
        elif is_forbidden:
            decision, final_type, type_reason = "remove", "NA", f"forbidden: by name match in FORBIDDEN_BY_NAME"
        elif is_hc and col not in ("dns.qry.name",):
            decision, final_type, type_reason = "remove", "NA", f"high cardinality: unique={uniq}"
        elif semantic:
            if "categorical" in semantic.lower() or "flag" in semantic.lower() or "enum" in semantic.lower():
                decision, final_type = "keep", "categorical"
            elif "numeric" in semantic.lower():
                decision, final_type = "keep", "numeric"
            elif "forbidden" in semantic.lower():
                decision, final_type, type_reason = "remove", "NA", semantic
            else:
                decision, final_type = "keep", "numeric"
            type_reason = semantic
        else:
            conv = pd.to_numeric(col_series, errors="coerce")
            conv_rate = conv.notna().sum() / max(len(col_series.dropna()), 1)
            if uniq <= 20 and conv_rate >= 0.9:
                decision, final_type = "keep", "categorical"
                type_reason = f"low unique count ({uniq}) suggests categorical enum"
            elif conv_rate >= 0.9:
                decision, final_type = "keep", "numeric"
                type_reason = f"high numeric conversion rate ({conv_rate:.4f}), unique={uniq}"
            else:
                decision, final_type = "keep", "categorical"
                type_reason = f"object dtype, unique={uniq}"

        hrr = False
        if decision == "keep" and final_type == "numeric" and uniq <= 10 and not semantic:
            hrr = True
        if decision == "keep" and col in ("dns.qry.name", "mqtt.topic") and is_hc:
            hrr = True

        rows.append({
            "raw_column_name": col,
            "normalized_column_name": str(col).strip().lower().replace(" ", "_").replace("-", "_"),
            "raw_dtype": dtype,
            "unique_count": uniq,
            "missing_count": miss,
            "missing_ratio": miss_r,
            "sample_values": sample_clean,
            "is_label_column": is_label,
            "is_attack_type_column": is_attack_type,
            "is_forbidden_column": is_forbidden,
            "forbidden_reason": "by name match" if is_forbidden else "",
            "is_high_cardinality": is_hc,
            "original_semantic_type_if_known": semantic if semantic else "pd.to_numeric conversion test needed",
            "final_decision": decision,
            "final_type_if_kept": final_type,
            "final_type_reason": type_reason,
            "human_review_required": hrr,
        })

    audit = pd.DataFrame(rows)
    audit.to_csv(OUTPUT_DIR / "edge_iiot_column_audit.csv", index=False)
    print(f"Audit: {len(audit)} rows")
    kept = audit[audit.final_decision == "keep"]
    print(f"  Keep: {len(kept)}, Remove: {(audit.final_decision=='remove').sum()}")
    print(f"  Numeric: {(kept.final_type_if_kept=='numeric').sum()}")
    print(f"  Categorical: {(kept.final_type_if_kept=='categorical').sum()}")
    print(f"  Human review: {audit.human_review_required.sum()}")

    forbidden_check = []
    for fld in REQUIRED_FORBIDDEN:
        row = audit[audit.raw_column_name == fld]
        if len(row) > 0:
            r = row.iloc[0]
            forbidden_check.append({
                "field": fld,
                "present_in_raw": True,
                "removed": r.final_decision == "remove",
                "reason": r.final_type_reason,
                "kept_why": "" if r.final_decision == "remove" else r.final_type_reason,
            })
        else:
            forbidden_check.append({
                "field": fld,
                "present_in_raw": False,
                "removed": True,
                "reason": "not present in raw CSV",
                "kept_why": "",
            })

    with open(OUTPUT_DIR / "edge_iiot_forbidden_column_check.json", "w") as f:
        json.dump(forbidden_check, f, indent=2)
    print(f"Forbidden check: {len(forbidden_check)} fields")

    kept_risky = [x for x in forbidden_check if x.get("present_in_raw") and not x.get("removed")]
    print(f"  Kept despite risk: {len(kept_risky)}")
    for k in kept_risky:
        print(f"    {k['field']}: {k['reason']}")

    cats = kept[kept.final_type_if_kept == "categorical"]
    print(f"\nCategorical features ({len(cats)}):")
    for _, r in cats.iterrows():
        print(f"  {r.raw_column_name}: unique={r.unique_count}, {r.final_type_reason}")

    removed = audit[audit.final_decision == "remove"]
    print(f"\nRemoved columns ({len(removed)}):")
    for _, r in removed.iterrows():
        print(f"  {r.raw_column_name}: {r.final_type_reason}")

    registry = []
    for _, r in kept.iterrows():
        registry.append({
            "feature": r.raw_column_name,
            "raw_dtype": r.raw_dtype,
            "unique_count": r.unique_count,
            "final_type": r.final_type_if_kept,
            "reason": r.final_type_reason,
            "human_review_required": r.human_review_required,
            "semantic_hint": r.original_semantic_type_if_known,
            "leakage_risk_note": "",
        })
    with open(OUTPUT_DIR / "edge_iiot_semantic_feature_registry.json", "w") as f:
        json.dump(registry, f, indent=2)
    print(f"\nSemantic registry: {len(registry)} entries saved")

if __name__ == "__main__":
    main()
