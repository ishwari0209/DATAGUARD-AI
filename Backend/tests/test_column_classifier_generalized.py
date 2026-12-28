import os
import pandas as pd
import numpy as np

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.agents.anomaly_agent import run_anomaly_agent
from app.agents.column_classifier import classify_all_columns, classify_column, is_structured_identifier_value
from app.agents.data_correction_agent import run_data_correction_agent
from app.agents.duplicate_agent import run_duplicate_agent
from app.agents.invalid_value_agent import run_invalid_value_agent
from app.agents.missing_value_agent import run_missing_value_agent
from app.agents.supervisor_agent import run_analysis_workflow
from app.evaluation.benchmark_manager import normalize_scalar_str, values_equivalent, derive_annotations_from_clean_and_corrupted


def test_structured_identifier_recognizer_and_domain_independence():
    assert is_structured_identifier_value("PC 17599") is True
    assert is_structured_identifier_value("A/5 21171") is True
    assert is_structured_identifier_value("STON/O 2. 3101282") is True
    assert is_structured_identifier_value("SKU-0094-B") is True
    assert is_structured_identifier_value("INV/2025/0042") is True
    assert is_structured_identifier_value("1Z999AA10123456784") is True
    assert is_structured_identifier_value("C85") is True
    assert is_structured_identifier_value("B96 B98") is True
    assert is_structured_identifier_value("SW1A 1AA") is True

    # Non-code values must NOT match structured identifier recognizer
    assert is_structured_identifier_value("twenty") is False
    assert is_structured_identifier_value("unknown") is False
    assert is_structured_identifier_value("2025-03-15") is False
    assert is_structured_identifier_value("user@example.com") is False
    assert is_structured_identifier_value("$450.00") is False
    assert is_structured_identifier_value("15 kg") is False
    assert is_structured_identifier_value("Customer requested priority shipping tomorrow") is False


def test_multidomain_all_seven_types_mixed_codes_and_leading_zeros():
    # Logistics / E-commerce / Finance / Healthcare mix with arbitrary & generic names
    df = pd.DataFrame(
        {
            "col_ref_mix": ["113803", "PC 17599", "A/5 21171", "347082", "3101282", "SC/Paris 2123", "113804", "CA 2144"],
            "badge_str": ["00421", "01067", "07420", "00089", "09123", "00312", "04501", "00777"],
            "zip_code": ["02138", "10001", "10001", "94105", "411001", "02138", "10001-1234", "94105"],
            "uk_postal": ["SW1A 1AA", "EC1A 1BB", "W1A 0AX", "M1 1AE", "B33 8TH", "CR2 6XH", "DN55 1PT", "SW1A 1AA"],
            "warehouse_bin": ["B2", "B2", "A1", "A1", "B2", "A1", "C3", "C3"],  # low-cardinality discrete code -> Categorical
            "unit_price": [19.5, 42.0, 15.25, 88.0, 29.99, 64.0, 31.5, 49.0],
            "event_dt": ["2025-01-10", "2025-02-14", "2025-03-01", "2025-04-12", "2025-05-09", "2025-06-18", "2025-07-04", "2025-08-22"],
            "contact_mail": [f"person{i}@acme.org" for i in range(8)],
            "support_tel": ["+1-202-555-0141", "+1-202-555-0182", "+44 20 7946 0921", "(415) 555-0199", "+91-9876543210", "+1-312-555-0111", "+1-646-555-0174", "+1-512-555-0133"],
            "is_verified": ["True", "False", "True", "True", "False", "True", "False", "True"],
            "operator_remarks": [
                "Scheduled overnight air freight inspection at hub alpha.",
                "Customer confirmed signature release on rear dock door.",
                "Fragile optical equipment packed with dual foam inserts.",
                "Priority customs pre-clearance documentation verified online.",
                "Requires temperature controlled bay between two and eight degrees.",
                "Standard consolidated pallet dispatched on morning carrier.",
                "Secondary quality audit completed with zero physical defects.",
                "Insurance rider attached for high value medical components.",
            ],
        }
    )

    cls = classify_all_columns(df)

    # Even with generic name 'col_ref_mix' and 50%+ digit strings, mixed alphanumeric codes must be Identifier (ID), NEVER Numerical!
    assert cls["col_ref_mix"]["semantic_type"] == "Identifier (ID)"
    assert cls["col_ref_mix"]["identifier_subtype"] == "alphanumeric_code"
    assert cls["badge_str"]["semantic_type"] == "Identifier (ID)"
    assert cls["badge_str"]["identifier_subtype"] == "leading_zero_code"
    assert cls["zip_code"]["semantic_type"] == "Identifier (ID)"
    assert cls["zip_code"]["identifier_subtype"] == "postal_code"
    assert cls["uk_postal"]["semantic_type"] == "Identifier (ID)"
    assert cls["warehouse_bin"]["semantic_type"] == "Categorical"
    assert cls["unit_price"]["semantic_type"] == "Numerical"
    assert cls["event_dt"]["semantic_type"] == "Date / DateTime"
    assert cls["contact_mail"]["semantic_type"] == "Email / Phone"
    assert cls["support_tel"]["semantic_type"] == "Email / Phone"
    assert cls["is_verified"]["semantic_type"] == "Boolean"
    assert cls["operator_remarks"]["semantic_type"] == "Free-text"

    for meta in cls.values():
        assert 0.0 <= meta["confidence"] <= 1.0
        assert "classification_signals" in meta
        assert "candidate_types" in meta


def test_full_pipeline_preserves_identifiers_and_detects_real_numeric_errors():
    # Generalized cross-agent workflow test:
    # - Identifiers with spaces, slashes, leading zeros, repeated postal codes & shared booking_ref must NOT trigger false errors/anomalies/duplicates
    # - True numeric errors (age='twenty', negative salary=-12000, extreme numeric outlier) MUST still be detected!
    df = pd.DataFrame(
        {
            "tx_uid": ["TX-1001", "TX-1002", "TX-1003", "TX-1004", "TX-1005", "TX-1006", "TX-1007", "TX-1008"],
            "booking_code": ["BK 881", "BK 881", "990124", "A/4 551", "990125", "990126", "BK 882", "990127"],
            "acct_ref": ["00421", "00422", "00423", "00424", "00425", "00426", "00427", "00428"],
            "postal_code": ["02138", "02138", "10001", "10001", "94105", "94105", "411001", "411001"],
            "person_name": ["Liam Chen", "Maya Patel", "Noah Kim", "Emma Diaz", "Lucas Reed", "Chloe Park", "Owen Shah", "Aria Nair"],
            "age": [25, 31, "twenty", 29, 34, 28, 27, 30],
            "salary": [50000, 52000, 54000, -12000, 51000, 53000, 49000, 950000],
            "zone_code": ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"],
        }
    )

    res = run_analysis_workflow(df, run_id=1, dataset_id=1, filename="generalized_ops.csv", file_type="csv")

    inv = res["invalid_report"]
    anom = res["anomaly_report"]
    dup = res["duplicate_report"]
    suggs = res["correction_suggestions"]

    # 1. Zero false invalid_value findings on identifiers, postal codes, leading zeros, or bin/zone codes (typo guard)
    inv_cols = {f["column_name"] for f in inv["invalid_findings"]}
    assert "booking_code" not in inv_cols
    assert "acct_ref" not in inv_cols
    assert "postal_code" not in inv_cols
    assert "tx_uid" not in inv_cols
    assert "zone_code" not in inv_cols

    # Genuine numeric violations STILL detected: age='twenty' and salary=-12000
    assert any(f["column_name"] == "age" and f["original_value"] == "twenty" and f["validation_category"] == "data_type" for f in inv["invalid_findings"])
    assert any(f["column_name"] == "salary" and f["original_value"] == "-12000" and f["validation_category"] == "business_rule" for f in inv["invalid_findings"])

    # 2. Zero numerical anomalies on identifiers or postal codes; real positive outlier salary=950000 IS detected!
    excl_cols = {e["column"] for e in anom["excluded_columns"]}
    assert {"tx_uid", "booking_code", "acct_ref", "postal_code"}.issubset(excl_cols)
    assert all(a["column_name"] not in {"tx_uid", "booking_code", "acct_ref", "postal_code"} for a in anom["anomalies"])
    assert any(a["column_name"] == "salary" and float(a["suspicious_value"]) == 950000 for a in anom["anomalies"])

    # 3. Repeated postal_code and shared booking_code across distinct tx_uid + distinct people are NOT flagged as duplicates
    assert dup["total_duplicate_groups"] == 0

    # 4. Data Correction must NOT propose standardizing whitespace/casing on identifiers/codes
    assert not any(
        s.get("issue_category") == "formatting_inconsistency"
        and s.get("target_column") in {"tx_uid", "booking_code", "acct_ref", "postal_code"}
        for s in suggs
    )

    # 5. Unified report exposes column_classifications cleanly
    assert "column_classifications" in res["unified_report"]
    assert res["unified_report"]["column_classifications"]["booking_code"]["semantic_type"] == "Identifier (ID)"


def test_ambiguous_columns_never_force_unsafe_numerical_classification():
    # Generic column names with contradictory / borderline numeric signals
    df = pd.DataFrame(
        {
            "attr_a": ["10", "north", "20", "south", "30", None],
            "val_x": ["12", "18", "approx", "high", "25", "30"],
            "metric_y": [100, 110, 105, 115, 120, 108],
        }
    )

    cls = classify_all_columns(df)
    assert cls["metric_y"]["semantic_type"] == "Numerical"
    assert cls["metric_y"]["is_ambiguous"] is False

    # attr_a has 50% numeric strings under generic name -> MUST NOT force Numerical!
    assert cls["attr_a"]["semantic_type"] != "Numerical"
    assert cls["attr_a"]["is_ambiguous"] is True
    assert cls["attr_a"]["confidence"] < 0.70
    assert cls["attr_a"]["ambiguity_reason"]

    # Missing value agent must preserve missing on ambiguous column rather than guessing mean/median/mode
    mv = run_missing_value_agent(df)
    attr_stat = next(c for c in mv["column_stats"] if c["column"] == "attr_a")
    assert attr_stat["is_ambiguous"] is True
    assert attr_stat["recommended_method"] == "preserve_missing"
    assert attr_stat["requires_manual_review"] is True

    # Invalid value & Anomaly agents must NOT auto-flag attr_a strings as non-numeric errors or outliers
    inv = run_invalid_value_agent(df)
    assert not any(f["column_name"] == "attr_a" and f["validation_category"] == "data_type" for f in inv["invalid_findings"])

    anom = run_anomaly_agent(df)
    assert "attr_a" not in anom["analyzed_columns"]


def test_evaluation_benchmark_preserves_leading_zeros_and_identifiers():
    assert normalize_scalar_str("00421") == "00421"
    assert values_equivalent("00421", "00421") is True
    assert values_equivalent("00421", "421") is False

    clean_df = pd.DataFrame(
        {
            "order_id": ["ORD-1", "ORD-2", "ORD-3", "ORD-4"],
            "postal_code": ["02138", "02138", "10001", "94105"],
            "amount": [100.0, 200.0, 150.0, 175.0],
        }
    )
    corr_df = pd.DataFrame(
        {
            "order_id": ["ORD-1", "ORD-2", "ORD-3", "ORD-4"],
            "postal_code": ["02138", "2138", "10001", "94105"],
            "amount": [100.0, 200.0, -150.0, 175.0],
        }
    )
    anns = derive_annotations_from_clean_and_corrupted(clean_df, corr_df)
    # Leading-zero loss ("02138" -> "2138") is preserved as a difference, and negative amount is detected cleanly
    assert any(a["column_name"] == "postal_code" and a["expected_value"] == "02138" for a in anns)
    assert any(a["column_name"] == "amount" and a["error_type"] == "invalid_value" for a in anns)
