"""Teacher package: one dataset, minimal staging and immutable retained evidence."""
import json
from pathlib import Path
import pytest
from reproduction.layout import stage,verify_inputs

ROOT=Path(__file__).resolve().parents[1]


def test_teacher_package_has_one_dataset_and_no_handoff_archives():
    assert not (ROOT/'analysis_support').exists()
    assert not (ROOT/'provenance/workspace').exists()
    assert not (ROOT/'results/runs').exists()
    assert not (ROOT/'results/eval').exists()
    assert not (ROOT/'results_pilot').exists()
    assert (ROOT/'features/original_features.csv').is_file()


def test_minimal_staging_builds_shared_feature_input_view(tmp_path):
    work=stage(ROOT,tmp_path/'workspace','e4')
    assert (work/'Qingyu/src/model.py').read_bytes()==(ROOT/'src/model.py').read_bytes()
    assert (work/'Yishan/data/manifest.csv').read_bytes()==(ROOT/'data/manifest.csv').read_bytes()
    assert (work/'Yishan/results/analysis_v2/original_features.csv').read_bytes()==(ROOT/'features/original_features.csv').read_bytes()
    assert not (work/'tools/windows_stage_controller.log').exists()
    references=json.loads((work/'Qingyu/results_e4/provenance/PRE_E4_IMMUTABLE_FILES.json').read_text())
    assert references and not any('LOG.md' in name or 'old_new_summary' in name for name in references)
