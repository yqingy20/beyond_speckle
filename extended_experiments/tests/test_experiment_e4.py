"""Guarded E4 entrypoint tests; no project training or test inference."""
import importlib.util
import hashlib
import json

import pytest


def entry():
    assert importlib.util.find_spec('src.experiment_e4') is not None, 'A guarded E4-only entrypoint is required'
    from src import experiment_e4
    return experiment_e4


def test_registered_file_is_exclusive_and_detects_tampering(tmp_path):
    e4 = entry()
    value = dict(seeds=[0,1,2,3,4], recipe=dict(lr=.0003))
    digest = e4.write_registered(tmp_path/'E4_PLAN.json',value)
    assert e4.read_registered(tmp_path/'E4_PLAN.json') == (value,digest)
    with pytest.raises(FileExistsError):
        e4.write_registered(tmp_path/'E4_PLAN.json',value)
    with (tmp_path/'E4_PLAN.json').open('a') as stream:
        stream.write(' ')
    with pytest.raises(ValueError,match='hash'):
        e4.read_registered(tmp_path/'E4_PLAN.json')


def test_test_gate_requires_all_five_completed_planned_checkpoints(tmp_path):
    e4 = entry()
    with pytest.raises((ValueError,FileNotFoundError)):
        e4.require_evaluation_lock(tmp_path)
    digest = e4.write_registered(tmp_path/'E4_PLAN.json',dict(seeds=[0,1,2,3,4]))
    e4.write_registered(tmp_path/'E4_LOCK.json',dict(plan_sha256=digest,runs=[]))
    with pytest.raises(ValueError,match='five|5'):
        e4.require_evaluation_lock(tmp_path)


def test_repro_check_rejects_divergence_without_dropping_rows():
    e4 = entry()
    rows = [dict(epoch=i,val_dice=.1*i,loss=1.,seconds=1.) for i in range(1,6)]
    assert e4.compare_reproduction(rows,rows)['passed']
    modified = [dict(row) for row in rows]
    modified[1]['val_dice'] += .02
    report = e4.compare_reproduction(rows,modified)
    assert not report['passed']
    assert report['max_abs_val_dice_difference'] == pytest.approx(.02)
    assert len(report['differences']) == 5


def locked_fixture(root, alteration=None):
    e4 = entry()
    plan = dict(seeds=list(range(5)), recipe=dict(code='original',lr=.0003,width=16,stem=1),current_code_sha256='new-code')
    digest = e4.write_registered(root/'E4_PLAN.json',plan)
    records = []
    for seed in range(5):
        cfg = e4.config(plan,digest,'E4',seed)
        ident = f'E4_s{seed}'
        if seed == 0 and alteration:
            if alteration == 'run_id': ident = 'E4_unplanned'
            else: cfg[alteration] = {'arm':'E0','lr':.001,'width':8}[alteration]
        folder = root/'runs'/ident
        folder.mkdir(parents=True)
        payload = b'synthetic checkpoint bytes'
        (folder/'best.pt').write_bytes(payload)
        record = dict(run_id=ident,config=cfg,checkpoint_sha256=hashlib.sha256(payload).hexdigest())
        (folder/'complete.json').write_text(json.dumps(record))
        records.append(record)
    e4.write_registered(root/'E4_LOCK.json',dict(plan_sha256=digest,seeds=list(range(5)),runs=records))


def test_evaluation_gate_accepts_the_five_exact_planned_run_records(tmp_path):
    locked_fixture(tmp_path)
    lock,_ = entry().require_evaluation_lock(tmp_path)
    assert len(lock['runs']) == 5


@pytest.mark.parametrize('alteration',['arm','lr','width','run_id'])
def test_evaluation_gate_rejects_wrong_config_even_with_valid_all_file_hashes(tmp_path,alteration):
    locked_fixture(tmp_path,alteration)
    with pytest.raises(ValueError,match='config|run ID'):
        entry().require_evaluation_lock(tmp_path)


def test_approved_reproduction_deviation_is_bound_to_original_failed_evidence(tmp_path):
    e4 = entry()
    assert hasattr(e4,'reproduction_allows_training')
    (tmp_path/'repro_check').mkdir()
    (tmp_path/'provenance').mkdir()
    comparison=tmp_path/'repro_check/comparison.json'
    comparison.write_text(json.dumps(dict(passed=False,max_abs_val_dice_difference=.0192)))
    stop=tmp_path/'STOP.json'
    stop.write_text(json.dumps(dict(reason='E0 five-epoch GPU reproduction exceeded preregistered0.001')))
    assert not e4.reproduction_allows_training(tmp_path,{})
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    approval=tmp_path/'provenance/reproduction_deviation_approval.json'
    approval.write_text(json.dumps(dict(user_approved=True,previous_plan_sha256='old-plan',original_stop_sha256=sha(stop),reproduction_comparison_sha256=sha(comparison))))
    plan=dict(reproduction_deviation=dict(user_approved=True,approval_sha256=sha(approval),previous_plan_sha256='old-plan'))
    assert e4.reproduction_allows_training(tmp_path,plan)
    stop.write_text(json.dumps(dict(reason='At least two collapsed runs')))
    assert not e4.reproduction_allows_training(tmp_path,plan)
