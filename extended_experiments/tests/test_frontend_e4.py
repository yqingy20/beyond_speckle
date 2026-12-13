import importlib.util
import numpy as np
import pytest


def module():
    assert importlib.util.find_spec('src.frontend_e4') is not None
    from src import frontend_e4
    return frontend_e4


def test_residual_ratio_excludes_letterbox_padding():
    x=np.zeros((4,4));x[1:3,1:3]=1
    residual=np.full((4,4),100.);residual[1:3,1:3]=2
    assert module().residual_ratio(x,residual,(2,2,1,1))==pytest.approx(2)


def test_frozen_feature_requantization_is_explicit_and_nearest_even():
    x=np.array([[-.5,0.,.5,1.2]])
    np.testing.assert_array_equal(module().requantize(x),[[0,0,128,255]])
