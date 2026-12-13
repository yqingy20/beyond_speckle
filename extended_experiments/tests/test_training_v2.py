"""Selection, test isolation and legacy architecture regressions."""
import importlib.util
import os
from pathlib import Path
import pytest
import torch
from src.model import UNet, count_parameters
from src.experiment import learning_rate, write_lock, read_lock, choose_candidates, should_stop


def test_default_model_keeps_legacy_weights_and_pixels():
    spec = importlib.util.spec_from_file_location('legacy_model', Path(__file__).parents[1]/'protocol/main_model.py')
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    torch.manual_seed(7)
    old = legacy.UNet().eval()
    new = UNet().eval()
    new.load_state_dict(old.state_dict(), strict=True)
    x = torch.linspace(0, 1, 96*96).reshape(1,1,96,96)
    with torch.no_grad():
        assert torch.equal(old(x), new(x))
    assert count_parameters(new) == 30777


@pytest.mark.parametrize('stem', [1,2,4])
def test_selectable_stem_restores_full_prediction_shape(stem):
    net = UNet(width=8, stem=stem)
    assert net(torch.rand(2,1,64,96)).shape == (2,1,64,96)


def test_learning_rate_warmup_and_endpoint():
    assert learning_rate(9, dict(lr=.003, schedule='none', warmup=0, epochs=10)) == .003
    cfg = dict(lr=.001, schedule='cosine', warmup=3, epochs=100)
    assert learning_rate(1, cfg) == pytest.approx(.001/3)
    assert learning_rate(3, cfg) == .001
    assert learning_rate(100, cfg) == pytest.approx(0)


def test_lock_rejects_mutated_whole_file_even_when_json_valid(tmp_path):
    payload = dict(protocol_version=2, recipe={}, selection_seeds=[0,1,2], final_seeds=[0,1,2,3,4], candidates=[], candidate_summary=[], selected_configs=[])
    digest = write_lock(tmp_path, payload)
    assert read_lock(tmp_path)[1] == digest
    path = tmp_path/'selection_locked.json'
    path.write_text(path.read_text()+'\n')
    with pytest.raises(ValueError, match='SHA256'):
        read_lock(tmp_path)


def test_existing_lock_cannot_be_overwritten(tmp_path):
    write_lock(tmp_path, {'recipe': {'lr': .001}})
    with pytest.raises(FileExistsError):
        write_lock(tmp_path, {'recipe': {'lr': .01}})


def test_grid_selects_mean_across_seeds_and_stable_tie_order():
    records = []
    for kernel, values in [(3,[.8,.2,.2]), (5,[.5,.5,.5])]:
        for seed, score in enumerate(values):
            records.append(dict(config=dict(arm='E1',kernel=kernel,clip=2.,seed=seed),best_val=score))
    winners, table = choose_candidates(records, [0,1,2])
    assert winners == [dict(arm='E1',kernel=5,clip=2.)]
    assert table[0]['mean_best_val'] == pytest.approx(.4)
    with pytest.raises(ValueError, match='seed'):
        choose_candidates(records[:-1], [0,1,2])


def test_early_stopping_respects_minimum_training_budget():
    cfg = dict(min_epochs=30, patience=20)
    assert not should_stop(25, 1, cfg)
    assert should_stop(30, 1, cfg)
    assert not should_stop(31, 20, cfg)


def test_fit_never_loads_or_predicts_on_test_rows(tmp_path):
    import cv2
    import numpy as np
    from src.experiment import fit
    torch.set_num_threads(2)
    image = np.arange(64*64, dtype=np.uint8).reshape(64,64)
    mask = np.zeros((64,64),np.uint8)
    mask[20:40,20:40] = 255
    cv2.imwrite(str(tmp_path/'image.png'),image)
    cv2.imwrite(str(tmp_path/'mask.png'),mask)
    rows = [dict(image_path=str(tmp_path/'image.png'),mask_path=str(tmp_path/'mask.png'),split=split,image_id=split) for split in ('train','val')]
    rows.append(dict(image_path='NONEXISTENT_TEST_INPUT.png',mask_path='NONEXISTENT_TEST_MASK.png',split='test',image_id='test'))
    cfg = dict(arm='E0',kernel=3,clip=2.,seed=0,width=2,stem=4,lr=.001,batch=1,epochs=1,patience=1)
    saved = fit(rows,cfg,tmp_path/'run','cpu')
    assert saved['epochs_run'] == 1
    assert (tmp_path/'run/complete.json').exists()
    assert not list(tmp_path.rglob('predictions'))


def test_final_stage_cannot_erase_existing_evaluation(tmp_path,monkeypatch):
    from src.experiment import parser,study
    monkeypatch.chdir(tmp_path)
    path=tmp_path/'results_v2/eval/per_image_metrics.csv'
    path.parent.mkdir(parents=True)
    path.write_text('immutable results')
    args=parser().parse_args(['--stage','final'])
    with pytest.raises(FileExistsError,match='evaluation'):
        study(args)
    assert path.read_text()=='immutable results'


@pytest.mark.parametrize('mutation', ['missing', 'substituted'])
@pytest.mark.parametrize('stage', ['final', 'eval'])
def test_locked_grid_checkpoint_is_immutable_before_final_or_eval(tmp_path, monkeypatch, mutation, stage):
    import json
    from src import experiment as exp
    from src.data.audit import file_sha256
    monkeypatch.chdir(tmp_path)
    root = tmp_path/'results_v2'
    folder = root/'runs/E0_k3_c2_s0'
    folder.mkdir(parents=True)
    checkpoint = folder/'best.pt'
    checkpoint.write_bytes(b'locked model')
    recipe = dict(stem=1, width=16)
    config = dict(recipe, arm='E0', kernel=3, clip=2., seed=0)
    record = dict(config=config, run_id=folder.name, checkpoint_sha256=file_sha256(checkpoint))
    exp.save_json(folder/'complete.json', record)
    digest = exp.write_lock(root, dict(protocol_version=2, recipe=recipe, selection_seeds=[0],
                                     final_seeds=[0], candidates=[record],
                                     selected_configs=[dict(arm='E0', kernel=3, clip=2.)]))
    exp.save_json(root/'selection.json', dict(selected=[record], candidates=[record],
                                             evaluated=[], selection_locked_sha256=digest))
    if mutation == 'missing':
        checkpoint.unlink()
        (folder/'complete.json').unlink()
    else:
        checkpoint.write_bytes(b'substituted model')
        exp.save_json(folder/'complete.json', dict(record, checkpoint_sha256=file_sha256(checkpoint)))
    monkeypatch.setattr(exp, 'runtime', lambda args: ('cpu', recipe))
    monkeypatch.setattr(exp, 'read_csv', lambda path: [])
    args = exp.parser().parse_args(['--stage', stage, '--arms', 'E0', '--seeds', '0'])
    with pytest.raises(ValueError, match='[Ll]ocked|[Pp]rovenance'):
        exp.study(args)
    assert not (root/'eval').exists()


def test_modern_replay_requires_recorded_cuda_device(monkeypatch):
    from src.verify_results import replay_runtime
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(ValueError, match='recorded.*cuda|CUDA'):
        replay_runtime(dict(device='cuda', threads=2), modern=True)


def test_replay_sets_recorded_threads_and_export_cudnn_flags():
    from src.verify_results import replay_runtime
    old_threads = torch.get_num_threads()
    try:
        device = replay_runtime(dict(device='cpu', threads=1), modern=True)
        assert device == 'cpu' and torch.get_num_threads() == 1
        assert torch.backends.cudnn.deterministic
        assert not torch.backends.cudnn.benchmark
    finally:
        torch.set_num_threads(old_threads)


def test_fit_preserves_interruption_before_first_history_row(tmp_path):
    from src.experiment import fit
    folder = tmp_path/'run'
    folder.mkdir()
    (folder/'config.json').write_text('original interrupted configuration')
    with pytest.raises(FileExistsError, match='Interrupted'):
        fit([], dict(seed=0), folder, 'cpu')
    assert (folder/'config.json').read_text() == 'original interrupted configuration'


@pytest.mark.skipif(os.name != 'nt', reason='Windows file sharing contract')
def test_atomic_history_write_survives_transient_windows_reader(tmp_path):
    import threading
    import time
    from src.experiment import write_table
    path=tmp_path/'history.csv'
    path.write_text('epoch,value\n1,0.5\n')
    reader=path.open('rb')
    def release():
        time.sleep(.15)
        reader.close()
    worker=threading.Thread(target=release)
    worker.start()
    try:
        write_table(path,[dict(epoch=1,value=.5),dict(epoch=2,value=.6)])
        assert path.read_text().splitlines()[-1] == '2,0.6'
        assert not path.with_suffix('.tmp').exists()
    finally:
        worker.join()
        reader.close()


def verifier_fixture(tmp_path):
    from src.experiment import write_lock
    recipe=dict(stem=1,width=16)
    configs=[dict(arm=a,kernel=3,clip=2.) for a in ('E0','E1','E2','E3')]
    runs=[dict(run_id=f'{a}_s{s}',config=dict(recipe,arm=a,kernel=3,clip=2.,seed=s),checkpoint_sha256='abc') for a in ('E0','E1','E2','E3') for s in (0,1)]
    digest=write_lock(tmp_path,dict(protocol_version=2,recipe=recipe,final_seeds=[0,1],selection_seeds=[0,1],candidates=runs,selected_configs=configs))
    return dict(candidates=runs,selected=runs.copy(),evaluated=runs.copy(),selection_locked_sha256=digest)


def test_v2_verification_never_downgrades_missing_lock_to_legacy(tmp_path):
    from src.verify_results import validate_selection
    selection=dict(selected=[],selection_locked_sha256='abc')
    with pytest.raises(ValueError,match='lock'):
        validate_selection(tmp_path,selection)


@pytest.mark.parametrize('mutation',['missing_arm','wrong_kernel','missing_evaluated','evaluated_config'])
def test_verification_rejects_selection_outside_locked_design(tmp_path,mutation):
    import copy
    from src.verify_results import validate_selection
    selection=verifier_fixture(tmp_path)
    validate_selection(tmp_path,selection)
    selection=copy.deepcopy(selection)
    if mutation=='missing_arm':selection['selected']=selection['selected'][2:]
    if mutation=='wrong_kernel':selection['selected'][0]['config']['kernel']=5
    if mutation=='missing_evaluated':selection['evaluated']=selection['evaluated'][1:]
    if mutation=='evaluated_config':selection['evaluated'][0]['config']['stem']=4
    with pytest.raises(ValueError):validate_selection(tmp_path,selection)
