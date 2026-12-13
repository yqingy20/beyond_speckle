"""Portable layout and immutable source safeguards."""
import hashlib,json
from pathlib import Path
import pytest
from reproduction.layout import resolve_member,verify_inputs,stage
from reproduction.verify import check_binary_metrics


def sample(root):
    (root/'src').mkdir(parents=True)
    (root/'protocol').mkdir(parents=True)
    (root/'src/model.py').write_bytes(b'E4 source')
    (root/'protocol/main_model.py').write_bytes(b'main source')
    entries={'src/model.py':hashlib.sha256(b'E4 source').hexdigest(),
             'protocol/main_model.py':hashlib.sha256(b'main source').hexdigest()}
    (root/'MANIFEST_SHA256.json').write_text(json.dumps(entries))


def test_stage_restores_original_layout_and_uses_requested_source(tmp_path):
    root=tmp_path/'package';root.mkdir();sample(root)
    e4=stage(root,tmp_path/'e4','e4')
    main=stage(root,tmp_path/'main','main')
    assert json.loads((e4/'EXTENDED_EXPERIMENTS_STAGING.json').read_text())['variant']=='e4'
    assert (e4/'Qingyu/src/model.py').read_bytes()==b'E4 source'
    assert (main/'Qingyu/src/model.py').read_bytes()==b'main source'
    assert (root/'src/model.py').read_bytes()==b'E4 source'
    with pytest.raises(FileExistsError):stage(root,tmp_path/'e4','e4')


def test_tampered_input_cannot_be_verified_or_staged(tmp_path):
    sample(tmp_path)
    (tmp_path/'src/model.py').write_bytes(b'changed')
    with pytest.raises(ValueError,match='SHA256'):verify_inputs(tmp_path)
    with pytest.raises(ValueError,match='SHA256'):stage(tmp_path,tmp_path/'replication/x','e4')


@pytest.mark.parametrize('path',['../outside','/tmp/outside'])
def test_manifest_paths_cannot_escape_package(tmp_path,path):
    with pytest.raises(ValueError):resolve_member(tmp_path,path)


def test_metrics_use_binary_confusion_counts_and_reject_nonbinary_masks():
    import numpy as np
    truth=np.array([[True,True],[False,False]])
    prediction=np.array([[255,0],[255,0]],dtype=np.uint8)
    assert check_binary_metrics(prediction,truth)=={'dice':.5,'iou':1/3,'precision':.5,'recall':.5}
    prediction[1,1]=1
    with pytest.raises(ValueError,match='binary'):check_binary_metrics(prediction,truth)


def test_main_snapshot_tamper_is_rejected_before_staging(tmp_path):
    sample(tmp_path)
    (tmp_path/'protocol/main_model.py').write_bytes(b'altered main source')
    with pytest.raises(ValueError,match='SHA256'):stage(tmp_path,tmp_path/'replication/main','main')
