"""Unit tests for Edge-IIoTset forbidden column detection and high-cardinality identification."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocess import (
    is_forbidden_column,
    identify_high_cardinality_columns,
    identify_edge_feature_columns,
)


# =============================================================================
# Tests for is_forbidden_column()
# =============================================================================


class TestIsForbiddenColumn:
    """Tests for segment-based forbidden column detection."""

    def test_ip_src_host_forbidden(self):
        """ip.src_host → forbidden (ip + host segments)."""
        is_forbidden, reason = is_forbidden_column("ip.src_host", "ip.src_host")
        assert is_forbidden is True
        assert "IP address" in reason

    def test_ip_proto_not_forbidden(self):
        """ip.proto → NOT forbidden (ip but no src/dst/addr/host)."""
        is_forbidden, reason = is_forbidden_column("ip.proto", "ip.proto")
        assert is_forbidden is False
        assert reason == ""

    def test_tcp_time_delta_not_forbidden(self):
        """tcp.time_delta → NOT forbidden (time_delta whitelisted)."""
        is_forbidden, reason = is_forbidden_column("tcp.time_delta", "tcp.time_delta")
        assert is_forbidden is False
        assert reason == ""

    def test_frame_time_forbidden(self):
        """frame.time → forbidden (timestamp rule)."""
        is_forbidden, reason = is_forbidden_column("frame.time", "frame.time")
        assert is_forbidden is True
        assert "Timestamp" in reason or "time" in reason.lower()

    def test_timestamp_forbidden(self):
        """timestamp → forbidden (exact match)."""
        is_forbidden, reason = is_forbidden_column("timestamp", "timestamp")
        assert is_forbidden is True
        assert "Timestamp" in reason or "timestamp" in reason.lower()

    def test_tcp_srcport_is_forbidden(self):
        """tcp.srcport → forbidden (v3.1 port leakage policy)."""
        is_forbidden, reason = is_forbidden_column("tcp.srcport", "tcp.srcport")
        assert is_forbidden is True
        assert "port" in reason.lower() or "leakage" in reason.lower()

    def test_src_ip_forbidden(self):
        """src_ip → forbidden (ip + src segments)."""
        is_forbidden, reason = is_forbidden_column("src_ip", "src_ip")
        assert is_forbidden is True
        assert "IP address" in reason

    def test_dst_ip_forbidden(self):
        """dst_ip → forbidden (ip + dst segments)."""
        is_forbidden, reason = is_forbidden_column("dst_ip", "dst_ip")
        assert is_forbidden is True
        assert "IP address" in reason

    def test_arp_src_hw_mac_forbidden(self):
        """arp.src.hw_mac → forbidden (mac + src/hw segments)."""
        is_forbidden, reason = is_forbidden_column("arp.src.hw_mac", "arp.src.hw_mac")
        assert is_forbidden is True
        assert "MAC address" in reason

    def test_flow_id_forbidden(self):
        """flow_id → forbidden (exact match ID)."""
        is_forbidden, reason = is_forbidden_column("flow_id", "flow_id")
        assert is_forbidden is True
        assert "Identifier" in reason or "flow_id" in reason

    def test_tcp_payload_forbidden(self):
        """tcp.payload → forbidden (payload segment)."""
        is_forbidden, reason = is_forbidden_column("tcp.payload", "tcp.payload")
        assert is_forbidden is True
        assert "Payload" in reason or "payload" in reason.lower()

    def test_date_forbidden(self):
        """date → forbidden (exact match)."""
        is_forbidden, reason = is_forbidden_column("date", "date")
        assert is_forbidden is True
        assert "Date" in reason or "date" in reason.lower()

    def test_start_date_forbidden(self):
        """start_date → forbidden (ends with '_date')."""
        is_forbidden, reason = is_forbidden_column("start_date", "start_date")
        assert is_forbidden is True
        assert "Date" in reason or "date" in reason.lower()

    def test_frame_time_relative_not_forbidden(self):
        """frame.time_relative → NOT forbidden (time_relative whitelisted)."""
        is_forbidden, reason = is_forbidden_column("frame.time_relative", "frame.time_relative")
        assert is_forbidden is False
        assert reason == ""

    def test_session_id_forbidden(self):
        """session_id → forbidden (exact match ID)."""
        is_forbidden, reason = is_forbidden_column("session_id", "session_id")
        assert is_forbidden is True
        assert "Identifier" in reason or "session_id" in reason

    def test_record_id_forbidden(self):
        """record_id → forbidden (exact match ID)."""
        is_forbidden, reason = is_forbidden_column("record_id", "record_id")
        assert is_forbidden is True
        assert "Identifier" in reason or "record_id" in reason

    def test_ip_ttl_not_forbidden(self):
        """ip.ttl → NOT forbidden (ip but no src/dst/addr/host)."""
        is_forbidden, reason = is_forbidden_column("ip.ttl", "ip.ttl")
        assert is_forbidden is False
        assert reason == ""

    def test_ip_len_not_forbidden(self):
        """ip.len → NOT forbidden (ip but no src/dst/addr/host)."""
        is_forbidden, reason = is_forbidden_column("ip.len", "ip.len")
        assert is_forbidden is False
        assert reason == ""


# =============================================================================
# Tests for identify_high_cardinality_columns()
# =============================================================================


class TestIdentifyHighCardinalityColumns:
    """Tests for high-cardinality categorical column detection."""

    def test_high_cardinality_by_ratio(self):
        """Column with unique_ratio > 0.5 should be flagged."""
        # 100 rows, 60 unique values → ratio = 0.6 > 0.5
        data = {"cat_col": [f"val_{i % 60}" for i in range(100)]}
        df = pd.DataFrame(data)
        df["cat_col"] = df["cat_col"].astype("object")

        result = identify_high_cardinality_columns(df, ["cat_col"])
        assert len(result) == 1
        assert result[0]["column"] == "cat_col"
        assert result[0]["category"] == "high_cardinality"
        assert result[0]["unique_ratio"] > 0.5

    def test_high_cardinality_by_count(self):
        """Column with unique_count > 1000 should be flagged."""
        # 5000 rows, 1500 unique values → count > 1000
        values = [f"val_{i % 1500}" for i in range(5000)]
        df = pd.DataFrame({"cat_col": values})
        df["cat_col"] = df["cat_col"].astype("object")

        result = identify_high_cardinality_columns(df, ["cat_col"])
        assert len(result) == 1
        assert result[0]["column"] == "cat_col"
        assert result[0]["unique_count"] > 1000

    def test_not_high_cardinality(self):
        """Column below both thresholds should NOT be flagged."""
        # 1000 rows, 5 unique values → ratio = 0.005, count = 5
        data = {"cat_col": [f"val_{i % 5}" for i in range(1000)]}
        df = pd.DataFrame(data)
        df["cat_col"] = df["cat_col"].astype("object")

        result = identify_high_cardinality_columns(df, ["cat_col"])
        assert len(result) == 0

    def test_empty_dataframe(self):
        """Empty DataFrame should return empty list."""
        df = pd.DataFrame({"cat_col": pd.Series([], dtype="object")})
        result = identify_high_cardinality_columns(df, ["cat_col"])
        assert result == []

    def test_multiple_columns_mixed(self):
        """Only high-cardinality columns should be flagged."""
        n_rows = 2000
        df = pd.DataFrame({
            "low_card": [f"val_{i % 3}" for i in range(n_rows)],
            "high_card": [f"val_{i}" for i in range(n_rows)],  # 2000 unique in 2000 rows
        })
        df["low_card"] = df["low_card"].astype("object")
        df["high_card"] = df["high_card"].astype("object")

        result = identify_high_cardinality_columns(df, ["low_card", "high_card"])
        assert len(result) == 1
        assert result[0]["column"] == "high_card"


# =============================================================================
# Tests for identify_edge_feature_columns()
# =============================================================================


class TestIdentifyEdgeFeatureColumns:
    """Tests for the combined feature column identification."""

    def test_excludes_label_and_forbidden(self):
        """Label, attack_type, and forbidden columns should be excluded."""
        df = pd.DataFrame({
            "ip.src_host": ["192.168.1.1"] * 10,
            "tcp.srcport": [80] * 10,
            "ip.proto": [6] * 10,
            "attack_label": ["DDoS"] * 10,
            "attack_type": ["DDoS"] * 10,
        })
        mapping = {
            "ip.src_host": "ip.src_host",
            "tcp.srcport": "tcp.srcport",
            "ip.proto": "ip.proto",
            "attack_label": "attack_label",
            "attack_type": "attack_type",
        }

        features, excluded = identify_edge_feature_columns(
            df, label_col="attack_label", attack_type_col="attack_type",
            original_to_normalized=mapping,
        )

        assert "tcp.srcport" not in features  # v3.1: ports removed
        assert "ip.proto" in features
        assert "ip.src_host" not in features
        assert "attack_label" not in features
        assert "attack_type" not in features

        excluded_cols = [e["column"] for e in excluded]
        assert "ip.src_host" in excluded_cols
        assert "attack_label" in excluded_cols
        assert "attack_type" in excluded_cols


# =============================================================================
# Regression tests: eth.src / eth.dst as MAC address fields
# =============================================================================


class TestEthernetMacDetection:
    """Tests for Ethernet MAC address field detection (eth.src, eth.dst)."""

    def test_eth_src_forbidden(self):
        """eth.src → forbidden (Ethernet MAC address)."""
        is_forb, reason = is_forbidden_column("eth.src", "eth.src")
        assert is_forb is True
        assert "MAC" in reason or "Ethernet" in reason or "mac" in reason.lower()

    def test_eth_dst_forbidden(self):
        """eth.dst → forbidden (Ethernet MAC address)."""
        is_forb, reason = is_forbidden_column("eth.dst", "eth.dst")
        assert is_forb is True
        assert "MAC" in reason or "Ethernet" in reason or "mac" in reason.lower()

    def test_tcp_srcport_is_forbidden_v3_1(self):
        """tcp.srcport → forbidden (v3.1 leakage-aware port policy)."""
        is_forb, reason = is_forbidden_column("tcp.srcport", "tcp.srcport")
        assert is_forb is True

    def test_ip_proto_still_not_forbidden(self):
        """ip.proto → still NOT forbidden after eth rule addition."""
        is_forb, reason = is_forbidden_column("ip.proto", "ip.proto")
        assert is_forb is False
        assert reason == ""

    def test_tcp_time_delta_still_not_forbidden(self):
        """tcp.time_delta → still NOT forbidden after eth rule addition."""
        is_forb, reason = is_forbidden_column("tcp.time_delta", "tcp.time_delta")
        assert is_forb is False
        assert reason == ""
