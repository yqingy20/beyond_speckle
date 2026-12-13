import importlib.util
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t


def module():
    assert importlib.util.find_spec('src.analysis_e4') is not None
    from src import analysis_e4
    return analysis_e4


def test_two_way_preserves_paired_axes_and_adds_seed_uncertainty():
    matrix=np.array([-.2,.2])[:,None]+np.array([-.3,.3])[None,:]
    result=module().intervals(matrix)
    assert result['mean']==pytest.approx(0)
    assert result['two_way_lower']==pytest.approx(-.5)
    assert result['two_way_upper']==pytest.approx(.5)
    assert result['image_lower']==pytest.approx(-.2)
    assert result['image_upper']==pytest.approx(.2)
    half=t.ppf(.975,1)*.3
    assert result['seed_lower']==pytest.approx(-half)
    assert result['seed_upper']==pytest.approx(half)


def test_constant_pair_has_zero_uncertainty_and_reproducible_seed():
    first=module().intervals(np.full((92,5),.0123))
    second=module().intervals(np.full((92,5),.0123))
    assert first==second
    for key in ['mean','two_way_lower','two_way_upper','image_lower','image_upper','seed_lower','seed_upper']:
        assert first[key]==pytest.approx(.0123)


def test_paired_matrix_rejects_missing_seed_image_cell():
    records=[dict(image_id=f'i{i}',seed=s,arm=a,dice=.5) for i in range(3) for s in range(5) for a in ('E0','E4')]
    frame=pd.DataFrame(records)
    assert module().paired_matrix(frame,'E4','E0')[0].shape==(3,5)
    with pytest.raises(ValueError,match='pair|complete|missing'):
        module().paired_matrix(frame.iloc[1:],'E4','E0')
