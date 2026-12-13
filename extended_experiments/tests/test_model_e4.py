"""CPU checks against the actual byte-preserved model used for v2 training."""
import importlib.util
from pathlib import Path

import pytest
import torch

from src.model import UNet, count_parameters


def previous_model():
    source = Path(__file__).parents[1] / 'protocol/main_model.py'
    spec = importlib.util.spec_from_file_location('pre_e4_frozen_model', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('seed', [0, 1, 2, 3, 4, 37])
def test_e0_state_and_output_are_bitwise_unchanged(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    old = previous_model().UNet(width=16, stem=1, learned_input=False).eval()
    old_rng = torch.get_rng_state().clone()
    torch.manual_seed(seed)
    new = UNet(width=16, stem=1, learned_input=False).eval()
    assert torch.equal(old_rng, torch.get_rng_state())
    assert old.state_dict().keys() == new.state_dict().keys()
    assert all(torch.equal(value, new.state_dict()[name]) for name, value in old.state_dict().items())
    image = torch.randn(2, 1, 48, 64)
    with torch.inference_mode():
        assert torch.equal(old(image), new(image))


@pytest.mark.parametrize('seed', [0, 1, 2, 3, 4, 37])
def test_e4_backbone_and_initial_forward_equal_e0(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    baseline = UNet(width=16, stem=1, learned_input=False).eval()
    torch.manual_seed(seed)
    learned = UNet(width=16, stem=1, learned_input=True).eval()
    trunk = {name:value for name,value in learned.state_dict().items() if not name.startswith('front.')}
    assert trunk.keys() == baseline.state_dict().keys()
    assert all(torch.equal(value, trunk[name]) for name, value in baseline.state_dict().items())
    assert torch.count_nonzero(learned.front[-1].weight) == 0
    assert torch.count_nonzero(learned.front[-1].bias) == 0
    image = torch.randn(2, 1, 48, 64)
    with torch.inference_mode():
        assert torch.equal(learned(image), baseline(image))
    assert count_parameters(baseline) == 487713
    assert count_parameters(learned) - count_parameters(baseline) == 77
