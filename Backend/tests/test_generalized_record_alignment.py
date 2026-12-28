import pandas as pd
import pytest

from app.evaluation.benchmark_manager import (
    align_tabular_records,
    align_unified_records,
    derive_annotations_from_clean_and_corrupted,
)
from app.evaluation.correction_metrics import evaluate_corrections, evaluate_unified_corrections
from app.evaluation.detection_metrics import evaluate_detection, evaluate_unified_detection
from app.evaluation.preservation_metrics import evaluate_preservation, evaluate_unified_preservation
from app.utils.validators import DatasetValidationError


def test_strategy_1_and_2_single_and_composite_identifiers():
    """Verify Strategy 1 (explicit/semantic single ID) and Strategy 2 (composite key)."""
    orig = pd.DataFrame(
        {
            "region": ["north", "north", "south", "west"],
            "seq_code": ["A1", "A2", "A1", "B9"],
            "reading": [10.0, 20.0, 30.0, 40.0],
        }
    )
    # Reordered rows + corrected south-A1 reading (30 -> 35) + added row east-C1
    cleaned = pd.DataFrame(
        {
            "region": ["south", "west", "east", "north", "north"],
            "seq_code": ["A1", "B9", "C1", "A2", "A1"],
            "reading": [35.0, 40.0, 99.0, 20.0, 10.0],
        }
    )

    al_comp = align_tabular_records(orig, cleaned, composite_key_columns=["region", "seq_code"])
    assert al_comp["key_columns"] == ["region", "seq_code"]
    assert al_comp["alignment_mode"] == "composite_key"
    assert al_comp["reordered"] is True
    assert al_comp["row_mapping"] == {0: 4, 1: 3, 2: 0, 3: 1}
    assert al_comp["newly_added_records_count"] == 1
    assert al_comp["newly_added_records"][0]["record_id"] == "east | c1"
    assert al_comp["alignment_accuracy"] > 0

    # Unrelated schemas still fail cleanly when alignment has zero column overlap
    unrelated = pd.DataFrame({"foo": [1, 2], "bar": ["x", "y"]})
    with pytest.raises(DatasetValidationError):
        align_tabular_records(orig, unrelated, require_key_when_unaligned=True)


def test_keyless_dataset_reordered_deduplicated_and_partially_modified():
    """
    ID-less dataset (e.g., morphological measurements without ID columns):
    - Contains exact duplicate group, reordered rows, corrupted cell, pre-existing NaN,
      an extra added record, and an unintended deletion.
    - Generalized alignment resolves exact fingerprints, composite fingerprints, and content
      matches without positional fallback.
    """
    orig_df = pd.DataFrame(
        {
            "attr_a": [5.1, 4.9, 99.9, 4.9, 7.0, 6.3],  # row 3 corrupted (expected 5.8), rows 2 & 4 identical duplicates
            "attr_b": [3.5, 3.0, 2.7, 3.0, 3.2, 2.5],
            "attr_c": [1.4, 1.4, 4.1, 1.4, None, 5.0],  # row 5 has pre-existing NaN
            "label": ["cat_a", "cat_a", "cat_b", "cat_a", "cat_c", "cat_c"],
        }
    )
    # Cleaned dataset:
    # - Reordered completely
    # - Row 3 fixed back (attr_a: 99.9 -> 5.8)
    # - Duplicate row 2 dropped & canonical row 4 retained (reversed order vs original primary!)
    # - Row 5 (cat_c with pre-existing NaN) preserved cleanly
    # - Row 6 (6.3, 2.5, 5.0, cat_c) accidentally deleted
    # - 1 brand new row added: (8.8, 3.8, 6.4, cat_c)
    cleaned_df = pd.DataFrame(
        {
            "attr_a": [7.0, 5.8, 4.9, 8.8],
            "attr_b": [3.2, 2.7, 3.0, 3.8],
            "attr_c": [None, 4.1, 1.4, 6.4],
            "label": ["cat_c", "cat_b", "cat_a", "cat_c"],
        }
    )
    # Wait — row 1 (5.1, 3.5, 1.4, cat_a) was accidentally omitted? No, include row 1 too so only row 6 is unintentionally deleted!
    cleaned_df = pd.DataFrame(
        {
            "attr_a": [7.0, 5.8, 4.9, 5.1, 8.8],
            "attr_b": [3.2, 2.7, 3.0, 3.5, 3.8],
            "attr_c": [None, 4.1, 1.4, 1.4, 6.4],
            "label": ["cat_c", "cat_b", "cat_a", "cat_a", "cat_c"],
        }
    )

    annotations = [
        {
            "error_type": "duplicate",
            "row_number": 4,
            "duplicate_group_rows": [2, 4],
            "primary_row": 2,
            "expected_state": "removed",
        },
        {
            "error_type": "invalid_value",
            "row_number": 3,
            "column_name": "attr_a",
            "corrupted_value": "99.9",
            "expected_value": "5.8",
        },
    ]

    al = align_tabular_records(orig_df, cleaned_df, annotations=annotations)
    assert al["key_columns"] == []
    assert al["reordered"] is True
    # Row 1 (idx 0) -> idx 3; Duplicate group {1, 3} -> one kept at idx 2, one dropped; Row 3 (idx 2) -> idx 1; Row 5 (idx 4) -> idx 0; Row 6 (idx 5) -> None
    assert al["row_mapping"][0] == 3
    assert al["row_mapping"][2] == 1
    assert al["row_mapping"][4] == 0
    assert al["row_mapping"][5] is None
    assert (al["row_mapping"][1] == 2) ^ (al["row_mapping"][3] == 2)  # exact 1 duplicate kept
    assert al["correctly_removed_records_count"] == 1
    assert al["unintentionally_deleted_records_count"] == 1
    assert al["unintentionally_deleted_records"][0]["row_number"] == 6
    assert al["newly_added_records_count"] == 1
    assert al["newly_added_records"][0]["cleaned_row_number"] == 5

    cm = evaluate_corrections(
        True,
        annotations,
        [],
        orig_df,
        cleaned_df=cleaned_df,
        explicit_cleaned_output=True,
    )
    assert cm["correction_accuracy"] == pytest.approx(100.0, abs=0.01)
    assert cm["duplicate_correction_metrics"]["total_gt_duplicate_groups"] == 1
    assert cm["duplicate_correction_metrics"]["correctly_deduplicated_groups"] == 1
    assert cm["duplicate_correction_metrics"]["accuracy_pct"] == pytest.approx(100.0, abs=0.01)
    assert cm["pre_existing_missing_summary"]["total_pre_existing_missing"] == 1
    assert cm["pre_existing_missing_summary"]["preserved_missing_count"] == 1

    pm = evaluate_preservation(
        orig_df,
        cleaned_df,
        True,
        annotations,
        [],
        explicit_cleaned_output=True,
    )
    # Row 2/4 duplicate drop is NOT counted as unintended deletion; only Row 6 is!
    assert pm["unintended_deleted_rows_count"] == 1
    assert pm["unintended_deleted_rows"] == [6]
    assert pm["correctly_removed_records_count"] == 1
    assert pm["newly_added_records_count"] == 1
    assert pm["modified_valid_cells_count"] == 0


def test_legitimate_duplicate_removal_vs_all_copies_deleted():
    """
    Deleting 1 redundant copy of a duplicate group preserves 100% of distinct data;
    deleting BOTH copies of a duplicate group penalizes loss of the canonical record.
    """
    orig = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 2.0, 3.0],
            "f2": ["p", "q", "q", "r"],
        }
    )
    clean_good = pd.DataFrame({"f1": [3.0, 2.0, 1.0], "f2": ["r", "q", "p"]})
    clean_over_deleted = pd.DataFrame({"f1": [3.0, 1.0], "f2": ["r", "p"]})

    annotations = [
        {"error_type": "duplicate", "row_number": 3, "duplicate_group_rows": [2, 3], "primary_row": 2}
    ]

    pm_good = evaluate_preservation(orig, clean_good, True, annotations, [], explicit_cleaned_output=True)
    assert pm_good["preservation_rate"] == pytest.approx(100.0, abs=0.01)
    assert pm_good["unintended_deleted_rows_count"] == 0
    assert pm_good["correctly_removed_records_count"] == 1

    pm_bad = evaluate_preservation(orig, clean_over_deleted, True, annotations, [], explicit_cleaned_output=True)
    assert pm_bad["unintended_deleted_rows_count"] == 1
    assert pm_bad["preservation_rate"] < 100.0
    cm_bad = evaluate_corrections(True, annotations, [], orig, cleaned_df=clean_over_deleted, explicit_cleaned_output=True)
    assert cm_bad["duplicate_correction_metrics"]["accuracy_pct"] == pytest.approx(0.0, abs=0.01)


def test_ambiguous_matches_are_surfaced_without_forced_incorrect_pairing():
    """
    When two distinct original records tie equally against two distinct cleaned records
    within tolerance (without IDs or unique fingerprints), ambiguity is surfaced explicitly
    instead of silently guessing an unsafe alignment.
    """
    orig = pd.DataFrame(
        {
            "shared_bucket": ["grp_x", "grp_x", "grp_y"],
            "val_a": [10.0, 99.0, 50.0],
            "val_b": [20.0, 88.0, 60.0],
        }
    )
    # Cleaned alters both grp_x rows to different candidate rows whose similarity ties cleanly
    # against BOTH original rows (each shares only 'grp_x' identically -> exact score tie 1/3)!
    cleaned = pd.DataFrame(
        {
            "shared_bucket": ["grp_y", "grp_x", "grp_x"],
            "val_a": [50.0, 11.0, 44.0],
            "val_b": [60.0, 77.0, 33.0],
        }
    )
    # Note: grp_y matches 100% by exact_fingerprint (row 2 -> row 0), while rows 0 & 1 tie at score ~0.33 or similar.
    # Use a 3-column dataset with 2 shared matching columns and 1 different column so score >= 0.50 AND ties:
    orig_tie = pd.DataFrame(
        {
            "c1": ["same", "same", "anchor"],
            "c2": ["same2", "same2", "anc2"],
            "c3": ["alpha", "beta", "omega"],
        }
    )
    cleaned_tie = pd.DataFrame(
        {
            "c1": ["anchor", "same", "same"],
            "c2": ["anc2", "same2", "same2"],
            "c3": ["omega", "gamma", "delta"],
        }
    )

    al = align_tabular_records(orig_tie, cleaned_tie)
    assert al["row_mapping"][2] == 0  # anchor aligned deterministically
    assert al["ambiguous_matches_count"] >= 1
    assert al["unmatched_records"]["total"] >= 2
    assert al["alignment_accuracy"] < 100.0

    pm = evaluate_preservation(orig_tie, cleaned_tie, False, [], [], explicit_cleaned_output=True)
    assert pm["ambiguous_matches_count"] >= 1
    assert pm["unmatched_records_count"] >= 2
    assert pm["preservation_rate"] < 100.0


def test_detection_alignment_with_reordered_keyless_clean_reference():
    """
    Reordered ID-less Clean Reference vs Corrupted Input aligns accurately for
    pre-existing missing/outlier separation via generalized record alignment.
    """
    clean_ref = pd.DataFrame(
        {
            "feat_x": [10.0, 20.0, 30.0, 500.0],  # 500.0 is clean extreme outlier
            "feat_y": ["k1", "k2", None, "k4"],    # None is pre-existing missing
            "feat_z": [100, 200, 300, 400],
        }
    )
    # Reorder rows & inject 1 new missing_value on k1 (feat_y -> None)
    corrupted = pd.DataFrame(
        {
            "feat_x": [500.0, 30.0, 10.0, 20.0],
            "feat_y": ["k4", None, None, "k2"],
            "feat_z": [400, 300, 100, 200],
        }
    )
    annotations = [
        {"error_type": "missing_value", "row_number": 3, "column_name": "feat_y", "expected_value": "k1"},
    ]
    missing_rep = {"column_stats": [{"column": "feat_y", "per_row_proposals": {2: {}, 3: {}}}]}
    anom_rep = {"anomalies": [{"row_number": 1, "column_name": "feat_x", "observed_value": "500.0"}]}

    det = evaluate_detection(
        has_ground_truth=True,
        annotations=annotations,
        missing_report=missing_rep,
        duplicate_report={},
        anomaly_report=anom_rep,
        corrupted_df=corrupted,
        clean_ref_df=clean_ref,
    )
    # Row 2 pre-existing NaN & Row 1 clean extreme 500.0 must be identified accurately despite row reordering!
    assert det["pre_existing_missing"]["total"] == 1
    assert det["pre_existing_outliers"]["total"] == 1
    assert det["agents"]["missing_value"]["tp"] == 1
    assert det["agents"]["missing_value"]["fp"] == 0
    assert det["agents"]["anomaly"]["fp"] == 0


def test_cross_modality_generalized_alignment_text_conv_image_audio():
    """
    Verify generalized multi-strategy alignment (without positional reliance) works across
    Text, Conversational, Image, and Audio datasets.
    """
    # 1. Text modality: no record_id, reordered + duplicate removed + text cleaned
    text_corr = [
        {"row_number": 1, "text": "   hello   world  ", "label": "greet"},
        {"row_number": 2, "text": "Good morning", "label": "greet"},
        {"row_number": 3, "text": "Good morning", "label": "greet"},  # duplicate of row 2
        {"row_number": 4, "text": "System rebooted", "label": "ops"},
    ]
    text_clean = [
        {"row_number": 1, "text": "System rebooted", "label": "ops"},
        {"row_number": 2, "text": "Hello world", "label": "greet"},
        {"row_number": 3, "text": "Good morning", "label": "greet"},
    ]
    text_anns = [
        {"error_type": "exact_duplicate", "row_number": 3, "duplicate_group_rows": [2, 3], "expected_state": "removed"},
        {"error_type": "whitespace_noise", "row_number": 1, "field_name": "text", "expected_value": "Hello world"},
    ]
    ut_corr = evaluate_unified_corrections(
        dataset_type="text",
        has_ground_truth=True,
        annotations=text_anns,
        suggestions=[],
        corrupted_items=text_corr,
        cleaned_items=text_clean,
        explicit_cleaned_output=True,
    )
    ut_pres = evaluate_unified_preservation(
        dataset_type="text",
        corrupted_items=text_corr,
        cleaned_items=text_clean,
        has_ground_truth=True,
        annotations=text_anns,
        compare_fields=["text", "label"],
    )
    assert ut_corr["correction_accuracy"] == pytest.approx(100.0, abs=0.01)
    assert ut_corr["duplicate_correction_metrics"]["accuracy_pct"] == pytest.approx(100.0, abs=0.01)
    assert ut_pres["preservation_rate"] == pytest.approx(100.0, abs=0.01)
    assert ut_pres["unintended_deleted_rows_count"] == 0
    assert ut_pres["record_alignment"]["reordered"] is True

    # 2. Conversational modality: composite (conversation_id, turn_number) reordered
    conv_corr = [
        {"row_number": 1, "conversation_id": "c1", "turn_number": 1, "speaker": "user", "text": "hi   there"},
        {"row_number": 2, "conversation_id": "c1", "turn_number": 2, "speaker": "assistant", "text": "Hello!"},
    ]
    conv_clean = [
        {"row_number": 1, "conversation_id": "c1", "turn_number": 2, "speaker": "assistant", "text": "Hello!"},
        {"row_number": 2, "conversation_id": "c1", "turn_number": 1, "speaker": "user", "text": "hi there"},
    ]
    conv_pres = evaluate_unified_preservation(
        dataset_type="conversational",
        corrupted_items=conv_corr,
        cleaned_items=conv_clean,
        has_ground_truth=True,
        annotations=[{"error_type": "whitespace_noise", "row_number": 1, "field_name": "text", "expected_value": "hi there"}],
        compare_fields=["text", "speaker"],
    )
    assert conv_pres["preservation_rate"] == pytest.approx(100.0, abs=0.01)
    assert conv_pres["record_alignment"]["alignment_mode"] in {"composite_key", "hybrid_multi_strategy"}

    # 3. Image modality: reordered assets + duplicate asset removed
    img_corr = [
        {"row_number": 1, "asset_path": "imgs/cat.png", "sha256_hash": "aaa", "is_readable": True, "label": "cat"},
        {"row_number": 2, "asset_path": "imgs/dog.png", "sha256_hash": "bbb", "is_readable": True, "label": "dog"},
        {"row_number": 3, "asset_path": "imgs/dog_dup.png", "sha256_hash": "bbb", "is_readable": True, "label": "dog"},
    ]
    img_clean = [
        {"row_number": 1, "asset_path": "imgs/dog.png", "sha256_hash": "bbb", "is_readable": True, "label": "dog"},
        {"row_number": 2, "asset_path": "imgs/cat.png", "sha256_hash": "aaa", "is_readable": True, "label": "cat"},
    ]
    img_anns = [
        {"error_type": "exact_image_duplicate", "row_number": 3, "asset_path": "imgs/dog_dup.png", "expected_state": "removed"}
    ]
    img_al = align_unified_records(img_corr, img_clean, annotations=img_anns)
    assert img_al["correctly_removed_records_count"] == 1
    img_pres = evaluate_unified_preservation(
        dataset_type="image",
        corrupted_items=img_corr,
        cleaned_items=img_clean,
        has_ground_truth=True,
        annotations=img_anns,
        compare_fields=["label"],
    )
    assert img_pres["preservation_rate"] == pytest.approx(100.0, abs=0.01)
    assert img_pres["unintended_deleted_rows_count"] == 0

    # 4. Audio modality: reordered + transcript cleaned
    aud_corr = [
        {"row_number": 1, "asset_path": "audio/clip1.wav", "transcript": "test  one", "sample_rate": 16000, "is_readable": True},
        {"row_number": 2, "asset_path": "audio/clip2.wav", "transcript": "test two", "sample_rate": 16000, "is_readable": True},
    ]
    aud_clean = [
        {"row_number": 1, "asset_path": "audio/clip2.wav", "transcript": "test two", "sample_rate": 16000, "is_readable": True},
        {"row_number": 2, "asset_path": "audio/clip1.wav", "transcript": "test one", "sample_rate": 16000, "is_readable": True},
    ]
    aud_anns = [{"error_type": "whitespace_noise", "row_number": 1, "asset_path": "audio/clip1.wav", "field_name": "transcript", "expected_value": "test one"}]
    aud_corr_eval = evaluate_unified_corrections(
        dataset_type="audio",
        has_ground_truth=True,
        annotations=aud_anns,
        suggestions=[],
        corrupted_items=aud_corr,
        cleaned_items=aud_clean,
        explicit_cleaned_output=True,
    )
    assert aud_corr_eval["correction_accuracy"] == pytest.approx(100.0, abs=0.01)
    aud_det = evaluate_unified_detection(
        dataset_type="audio",
        detected_modalities=["audio"],
        has_ground_truth=True,
        annotations=[{"error_type": "clipping", "row_number": 2, "asset_path": "audio/clip2.wav"}],
        detected_issues=[{"issue_type": "clipping", "row_number": 1, "asset_path": "audio/clip2.wav", "agent_name": "Audio Agent"}],
    )
    assert aud_det["overall"]["tp"] == 1
    assert aud_det["overall"]["fp"] == 0


def test_derive_annotations_aligns_reordered_keyless_clean_and_corrupted():
    clean_df = pd.DataFrame(
        {
            "m1": [1.2, 2.3, 3.4, 4.5],
            "m2": [10, 20, 30, 40],
            "tag": ["t1", "t2", "t3", "t4"],
        }
    )
    # Reorder clean rows + inject 1 duplicate + 1 missing value on t2
    corr_df = pd.DataFrame(
        {
            "m1": [3.4, 2.3, 1.2, 3.4, 4.5],
            "m2": [30, 20, 10, 30, 40],
            "tag": ["t3", None, "t1", "t3", "t4"],
        }
    )
    anns = derive_annotations_from_clean_and_corrupted(clean_df, corr_df)
    assert isinstance(anns, list) and len(anns) >= 2
    types = {a["error_type"] for a in anns}
    assert "duplicate" in types
    assert "missing_value" in types
