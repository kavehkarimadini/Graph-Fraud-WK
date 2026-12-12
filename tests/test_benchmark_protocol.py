"""Search-space and launch-path consistency checks for the five native-protocol models."""
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from utils.hparam_spaces import search_space  # noqa: E402
from utils.hparams import DATASETS  # noqa: E402


@pytest.mark.parametrize('ds', DATASETS)
def test_graphconsis_search_never_ablates_defining_components(ds):
    space = search_space('GraphConsis', ds)
    assert 0 not in space['context_dim']              # context embedding (Eq. 2)
    assert min(space['consis_threshold']) > 0         # consistency filtering (Eq. 3)


MODULES = {
    'GraphConsis': ('algorithms.GraphConsis.supervised_train', '_graphconsis_defaults'),
    'GLHAD': ('algorithms.GLHAD.GLHAD_main', '_glhad_defaults'),
    'IGSL': ('algorithms.IGSL.IGSL_main', '_igsl_defaults'),
    'COFRAUD': ('algorithms.COFRAUD.COFRAUD_main', '_cofraud_defaults'),
    'GGCN': ('algorithms.GGCN.GGCN_main', '_ggcn_defaults'),
}


@pytest.mark.parametrize('model', sorted(MODULES))
@pytest.mark.parametrize('ds', DATASETS)
def test_notebook_tuner_and_cli_share_one_training_budget(model, ds, monkeypatch):
    """The tuner builds its trials from the notebook defaults and the CLI fills ``None``
    arguments from the runner's DATASET_DEFAULTS: all three must give the same budget."""
    pytest.importorskip('torch_geometric')
    import importlib
    from utils import notebook_runner as nr
    monkeypatch.setenv('HPARAM_MODE', 'tuning')
    module = importlib.import_module(MODULES[model][0])
    notebook = getattr(nr, MODULES[model][1])(ds, ROOT)
    cli = module.DATASET_DEFAULTS.get(ds, getattr(module, 'FALLBACK_DEFAULTS', None)
                                      or module.DATASET_DEFAULTS['yelpchi'])
    for key in ('epochs', 'early_stop'):
        assert notebook[key] == cli[key], (model, ds, key)
