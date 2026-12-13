"""Locked pipeline preprocessing and seed/configuration validation."""
from src.data.preprocess import preprocess
from src.analysis.model_source import locked_configs

def selected_preprocess(image, arm, selection_lock=None):
    """Explicit E3 override; the shared preprocess implementation/defaults stay fixed."""
    if selection_lock is not None:
        setting = locked_configs(selection_lock)[arm]
        return preprocess(image, arm, median_ksize=setting['kernel'], clip_limit=setting['clip'], tile_grid_size=(8, 8))
    if arm == 'E3':
        return preprocess(image, arm, median_ksize=5, clip_limit=2., tile_grid_size=(8, 8))
    return preprocess(image, arm)


def validate_selected_configs(runs, selection_lock=None):
    if selection_lock is not None:
        selected = [r for r in runs if r['config']['arm'] == 'E3']
        setting = locked_configs(selection_lock)['E3']
        seeds = [r['config']['seed'] for r in selected]
        if len(seeds) != len(selection_lock['final_seeds']) or set(seeds) != set(selection_lock['final_seeds']):
            raise ValueError('Expected one selected E3 run for each locked final seed')
        if any(any(r['config'][key] != setting[key] for key in ('kernel', 'clip')) for r in selected):
            raise ValueError('Selected E3 setting disagrees with validation lock')
        ids = [r['run_id'] for r in selected]
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate selected E3 run IDs')
        return sorted(ids)
    selected = [r for r in runs if r['config']['arm'] == 'E3']
    seeds = [r['config']['seed'] for r in selected]
    if len(selected) != 3 or sorted(seeds) != [0, 1, 2]:
        raise ValueError('Expected exactly three selected E3 runs, seeds 0/1/2')
    if any(r['config']['kernel'] != 5 or r['config']['clip'] != 2. for r in selected):
        raise ValueError('Selected E3 must use median 5 and CLAHE clip 2')
    run_ids = [r['run_id'] for r in selected]
    if len(set(run_ids)) != 3:
        raise ValueError('Duplicate selected run IDs')
    return sorted(run_ids)
