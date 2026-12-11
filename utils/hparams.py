"""Hyperparameter policy: paper settings where the paper evaluated the dataset, tuned otherwise.

For every (model, dataset) pair of the benchmark:

* If the model's original paper (``paper/papers-to-read``) reports results on that
  dataset, the model runs with the paper's hyperparameters (the per-dataset
  ``DATASET_DEFAULTS`` / argparse defaults in each ``*_main.py``). Values the paper
  does not state fall back to the authors' official code.
* Otherwise the hyperparameters are selected by ``tune_hparams.py``: a
  validation-only random search (train_ratio 0.4, the five benchmark seeds, mean
  validation AUPRC; the test split is never used for selection). The selected
  values are stored in ``configs/tuned/<Model>/<dataset>.json`` and picked up
  automatically by the CLI entry points and ``utils.notebook_runner``.

Explicit command-line flags always take precedence over tuned values.

Every model uses the Adam optimizer. Its learning rate and weight decay follow the
same rule as everything else: paper values on paper datasets, tuned otherwise
(both are part of every search space in ``utils/hparam_spaces.py``).

PMP and SEC-GFD (``algorithms/PMP/PMP_main.py``, ``algorithms/SEC_GFD/SEC_GFD_main.py``)
follow the same policy as every other model.
"""
from __future__ import print_function

import json
import os
import sys
import warnings

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TUNED_DIR = os.path.join(REPO_ROOT, 'configs', 'tuned')

DATASETS = ('yelpchi', 'amazon', 'tfinance', 'tsocial', 'elliptic', 'comp')

_DATASET_ALIASES = {
    'yelp': 'yelpchi', 'yelpchi': 'yelpchi',
    'amazon': 'amazon',
    'tfinance': 'tfinance', 't-finance': 'tfinance', 't_finance': 'tfinance',
    'tsocial': 'tsocial', 't-social': 'tsocial', 't_social': 'tsocial',
    'elliptic': 'elliptic', 'elliptic_bitcoin': 'elliptic', 'elliptic_bitcoin_dataset': 'elliptic',
    'comp': 'comp', 'fdcompcn': 'comp',
}

# Datasets on which each model's original paper (in paper/papers-to-read) reports
# results, with the section that gives the hyperparameters. Every other benchmark
# dataset is tuned. Keys are the algorithms/<folder> names.
PAPER_EVALUATED = {
    'AMNet': dict(
        datasets={'yelpchi', 'elliptic'},
        source='AMNet (IJCAI 2022) Sec. 4.1: Yelp (R-U-R) and Elliptic; K = 2 filters, '
               'remaining values from the official code.'),
    'APF': dict(
        datasets={'yelpchi', 'amazon', 'tfinance', 'tsocial', 'elliptic'},
        source='APF (ICLR 2026) App. H.4 + official train.conf.yaml: pre-training Adam with '
               'patience 20, per-dataset filter order / lr / activation / norm; fine-tuning '
               'Adam lr 0.01, 500 epochs, per-dataset weight decay and p_a / p_n.'),
    'BSL': dict(
        datasets={'yelpchi', 'amazon', 'elliptic', 'tfinance', 'tsocial'},
        source='BSL (AAAI 2024) Experiment Settings: Adam lr 0.01, weight decay 1e-5, '
               'embedding 96, batch 256, alpha 0.4, beta 0.8.'),
    'BWGNN': dict(
        datasets={'yelpchi', 'amazon', 'tfinance', 'tsocial'},
        source='BWGNN (ICML 2022) Sec. 4.1: 100 epochs, Adam lr 0.01, h = 64, C = 2 '
               '(T-Social: h = 64, C = 5).'),
    'CAREGNN': dict(
        datasets={'yelpchi', 'amazon'},
        source='CARE-GNN (CIKM 2020) Sec. 4.1.4: embedding 64, batch 1024 / 256, 1 layer, '
               'lr 0.01, L2 1e-3, step 0.02, lambda_1 2.'),
    'CGNN': dict(
        datasets={'yelpchi', 'amazon', 'tfinance', 'elliptic'},
        source='CGNN (AAAI 2025) Implementation Details: lr 0.01, weight decay 1e-4, '
               'embedding 64, batch 16, lambda = beta = 1, tau 0.8 (T-Finance) / 0.01.'),
    'COFRAUD': dict(
        datasets={'yelpchi', 'amazon'},
        source='COFRAUD (IJCAI 2023) Sec. 4.4-4.5: hidden 32, 2 layers, batch 1024; '
               'remaining values from the official train script.'),
    'DGAGNN': dict(
        datasets={'yelpchi', 'amazon', 'tfinance', 'tsocial', 'elliptic'},
        source='DGA-GNN (AAAI 2024) Hyperparameters: Adam lr 1e-3, weight decay 1e-3, '
               'up to 1000 iterations; k / z from the official per-dataset configs.'),
    'FRAUDRE': dict(
        datasets={'yelpchi', 'amazon'},
        source='FRAUDRE (ICDM 2021) Sec. V-A3: embedding 64, 2 layers, batch 256 / 1024, '
               'lr 0.1 (Amazon) / 0.001 (YelpChi).'),
    'GAGA': dict(
        datasets={'yelpchi', 'amazon'},
        source='GAGA (WWW 2023) Sec. 5.4 / App. A.4 Table 8 + official configs/*_paper.json: '
               'Adam lr 1e-3, weight decay 1e-4, 2 hops, 4 heads, 500 epochs, patience 100; '
               'YelpChi emb 32 / ff 128 / 3 layers / dropout 0.1 / batch 512, Amazon emb 16 / '
               'ff 64 / 2 layers / dropout 0 / batch 256.'),
    'GFGAD': dict(
        datasets={'amazon'},
        source='GFGAD (TPAMI 2026) Sec. VI-D: 2-layer GCNs with 128 hidden units, alpha 1, '
               'lambda 0.5, eta 1/n_ab, Adam lr 1e-3, 50 epochs, 50 D-steps (Amazon homo, '
               '40% training data).'),
    # Paper not in paper/papers-to-read: tuned on every dataset.
    'GDN': dict(datasets=set(), source='GDN paper not in paper/papers-to-read.'),
    'GGCN': dict(
        datasets=set(),
        source='GGCN (ICDM 2022) evaluates only Cora/Citeseer/Pubmed/WebKB/Chameleon/'
               'Squirrel/Actor.'),
    # Paper not in paper/papers-to-read: tuned on every dataset.
    'GHRN': dict(datasets=set(), source='GHRN paper not in paper/papers-to-read.'),
    'GLHAD': dict(
        datasets={'yelpchi', 'amazon', 'tfinance', 'tsocial'},
        source='GLHAD (CIKM 2024) Sec. 4.1.4: hidden 32, 2 layers, tau 0.1, Adam lr 0.01, '
               'weight decay 1e-5; gamma1/gamma2 from the sensitivity study.'),
    'GraphConsis': dict(
        datasets={'yelpchi'},
        source='GraphConsis (SIGIR 2020) Sec. 4.1.3: 2 layers, 10 / 5 samples, hidden 200 / 100.'),
    'H2FDetector': dict(
        datasets={'yelpchi', 'amazon'},
        source='H2-FDetector (WWW 2022) Sec. 4.1.3: lr 0.1, weight decay 5e-5, embedding 8, '
               '4 heads, 2 layers, 1000 epochs, dropout 0.1; gamma1/gamma2 1.2/1.2 (YelpChi), '
               '0.4/1.4 (Amazon).'),
    'H2IDE': dict(
        datasets={'yelpchi', 'amazon', 'tfinance', 'tsocial'},
        source='H2IDE (TKDE) Sec. V-A4: lr 0.005, weight decay 5e-5, 1 layer, 500 epochs, '
               'factor dim 8, dropout 0.1; per-dataset alpha1/alpha2/batch/K.'),
    'IGSL': dict(
        datasets={'yelpchi', 'amazon'},
        source='IGSL (Machine Learning 2024) Sec. 5.3: lr 0.01, weight decay 1e-3, 150 epochs, '
               'batch 256 / 1024, beta 0.5, epsilon 0.5 / 0, tau- 0.2, alpha 2.'),
    'PMP': dict(
        datasets={'yelpchi', 'amazon', 'tfinance', 'tsocial'},
        source='PMP (ICLR 2024) App. D.4 Table 5: Adam, 1 layer; lr / wd / dropout / batch / '
               'hidden = Yelp 0.01/0/0/512/256, Amazon 0.01/0/0.6/128/128, T-Finance '
               '0.01/0/0.4/256/64, T-Social 0.001/0/0/2^17/128.'),
    'SEC_GFD': dict(
        datasets={'yelpchi', 'amazon', 'tfinance', 'tsocial'},
        source='SEC-GFD (AAAI 2024) released code (reference/SEC-GFD-main.zip; the paper '
               'evaluates YelpChi, Amazon, T-Finance, T-Social): Adam lr 0.01, hidden 64, '
               'C = 2, high-order 2, lambda 0.2; T-Social hidden 16, C = 5.'),
    'PCGNN': dict(
        datasets={'yelpchi', 'amazon'},
        source='PC-GNN (WWW 2021) Sec. 4.1.3: Adam lr 0.01, 100 epochs, L = 1, d = 64, '
               'alpha 2, batch 1024; weight decay / threshold from the official configs.'),
    'SparseGAD': dict(
        datasets={'yelpchi', 'amazon'},
        source='SparseGAD (IJCAI 2023) Experiment Settings: 2000 epochs; per-dataset values '
               'from the official training scripts.'),
    'SplitGNN': dict(
        datasets={'yelpchi', 'amazon', 'comp'},
        source='SplitGNN (CIKM 2023) Sec. 4.1.3: lr 0.01 (YelpChi) / 0.1 (Amazon) / 0.001 '
               '(FDCompCN), weight decay 5e-5, embedding 8, 1000 epochs, dropout 0.1.'),
    'TAM': dict(
        datasets={'yelpchi', 'amazon', 'tfinance'},
        source='TAM (NeurIPS 2023) Sec. 4.1 / 4.3: 2-layer GCN, Adam lr 1e-5, 500 epochs, '
               'T = 3, lambda 0; K = 7 on Amazon-all / YelpChi-all / T-Finance.'),
}


def canonical_dataset(name):
    """Map any dataset spelling used in the repo (incl. file names) to a canonical key."""
    if name is None:
        return None
    key = os.path.basename(str(name)).strip().lower()
    for suffix in ('.mat', '.dgl'):
        if key.endswith(suffix):
            key = key[:-len(suffix)]
    return _DATASET_ALIASES.get(key, key)


def uses_paper_hparams(model, dataset):
    entry = PAPER_EVALUATED.get(model)
    if entry is None:
        raise KeyError('Unknown model {!r}; add it to utils.hparams.PAPER_EVALUATED.'.format(model))
    return canonical_dataset(dataset) in entry['datasets']


def needs_tuning(model, dataset):
    return not uses_paper_hparams(model, dataset)


def tuned_path(model, dataset):
    return os.path.join(TUNED_DIR, model, '{}.json'.format(canonical_dataset(dataset)))


# ---------------------------------------------------------------------------------------
# Tuning-record contract
# ---------------------------------------------------------------------------------------
BENCHMARK_SEEDS = [123, 1234, 12345, 123456, 1234567]
TUNING_SCHEMA = 2            # bump when the record layout or its meaning changes
TUNING_N_TRIALS = 20         # candidates per pair, including the default (trial 0)
TUNING_TRAIN_RATIO = 0.4     # tuned at the largest ratio, reused at 0.1 / 0.2 / 0.3 / 0.4
SELECTION_METRIC = 'auprc'
PRUNED_ERROR = 'pruned after first seed'
_TOL = 1e-9

# Per-model implementation version. Bump an entry whenever a change alters what a given
# hyperparameter setting trains (model code, loss, sampling, preprocessing, split protocol);
# every tuned record made under the older version is then rejected. Absent models are 1.
IMPL_VERSION = {}

# Selection modes (environment variable HPARAM_MODE):
#   final       (default) a valid tuned record is mandatory for every non-paper pair
#   diagnostic  a missing/invalid record falls back to untuned defaults (warned, labelled)
#   tuning      tuned records are ignored; used by tune_hparams.py to build the defaults
MODE_ENV = 'HPARAM_MODE'
DIAGNOSTIC_RUN_TAGS = ('tune', 'diagnostic')


class TunedConfigError(RuntimeError):
    """No usable tuned configuration for a final run (missing, stale or incompatible record)."""


def impl_version(model):
    return int(IMPL_VERSION.get(model, 1))


def hparam_mode():
    mode = os.environ.get(MODE_ENV, 'final').strip().lower() or 'final'
    if mode not in ('final', 'diagnostic', 'tuning'):
        raise ValueError('{}={!r}: expected final, diagnostic or tuning'.format(MODE_ENV, mode))
    return mode


def _norm(value):
    """JSON round-trip, so tuples/lists and int/float spellings compare like stored JSON."""
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float('inf')


def mean_std(values):
    """Mean and population standard deviation (the tuner's tie-breaker statistic)."""
    m = sum(values) / len(values)
    return m, (sum((v - m) ** 2 for v in values) / len(values)) ** 0.5


def static_meta(model, dataset):
    """Record fields that the current code can reproduce without running a search."""
    from utils.hparam_spaces import search_space
    from utils.split import TEST_RATIO, VALID_RATIO
    ds = canonical_dataset(dataset)
    return dict(
        schema_version=TUNING_SCHEMA,
        model=model, dataset=ds,
        selection_metric=SELECTION_METRIC,
        seeds=list(BENCHMARK_SEEDS),
        train_ratio=TUNING_TRAIN_RATIO,
        n_trials=TUNING_N_TRIALS,
        max_epochs=None,
        impl_version=impl_version(model),
        search_space=search_space(model, ds),
        split_protocol=dict(protocol='fixed_valid_test', valid_ratio=VALID_RATIO,
                            test_ratio=TEST_RATIO, nested_train_subsets=True),
    )


def validate_trial(rec, index, candidate, seeds):
    """Problems with one stored trial; ``[]`` when it is a complete, consistent trial or a
    recorded failure. A usable score needs a finite validation AUPRC for every seed."""
    out = []
    if not isinstance(rec, dict):
        return ['trial {} is not an object'.format(index)]
    if rec.get('trial') != index:
        out.append('trial index {!r} != {}'.format(rec.get('trial'), index))
    if _norm(rec.get('params')) != _norm(candidate):
        out.append('trial {} parameters differ from the candidate list'.format(index))
    if rec.get('error') is not None:
        if rec.get('mean') is not None or rec.get('std') is not None:
            out.append('trial {} has an error but also a score'.format(index))
        return out
    scores = rec.get('valid_auprc')
    if rec.get('seeds') != list(seeds):
        out.append('trial {} ran seeds {!r}, expected {}'.format(index, rec.get('seeds'), list(seeds)))
    if (not isinstance(scores, list) or len(scores) != len(seeds)
            or not all(_finite(v) and 0.0 <= v <= 1.0 for v in scores)):
        out.append('trial {} lacks {} finite validation AUPRC scores'.format(index, len(seeds)))
        return out
    m, sd = mean_std(scores)
    if not (_finite(rec.get('mean')) and _finite(rec.get('std'))
            and abs(rec['mean'] - m) <= _TOL and abs(rec['std'] - sd) <= _TOL):
        out.append('trial {} stored mean/std do not match its scores'.format(index))
    return out


def best_trial_index(trials):
    """Index of the best complete trial: higher mean, then lower std, earliest wins ties.
    Statistics are recomputed from the per-seed scores, never read from the stored fields."""
    best, best_key = None, None
    for i, rec in enumerate(trials):
        if rec.get('error') is not None or not rec.get('valid_auprc'):
            continue
        m, sd = mean_std(rec['valid_auprc'])
        if best_key is None or (m, -sd) > best_key:
            best, best_key = i, (m, -sd)
    return best


def validate_tuned_record(record, model, dataset, expected=None):
    """Return the reasons ``record`` cannot be used (empty list = compatible).

    ``expected`` adds fields to compare, e.g. the running tuner's sampler seed, candidate
    list, effective defaults and dataset fingerprint. Without it the record is checked
    against everything the current code can reproduce (see ``static_meta``)."""
    if not isinstance(record, dict):
        return ['record is not a JSON object']
    ds = canonical_dataset(dataset)
    problems = []
    want = static_meta(model, ds)
    want.update(expected or {})
    for key, value in want.items():
        if key not in record:
            problems.append('missing field {!r}'.format(key))
        elif _norm(record[key]) != _norm(value):
            problems.append('{} is {!r}, expected {!r}'.format(key, record[key], value))
    trials = record.get('trials')
    cands = record.get('candidates')
    if (not isinstance(trials, list) or not isinstance(cands, list)
            or len(trials) != TUNING_N_TRIALS or len(cands) != TUNING_N_TRIALS):
        problems.append('expected {} trials and {} candidates'.format(TUNING_N_TRIALS, TUNING_N_TRIALS))
        return problems
    seeds = list(BENCHMARK_SEEDS)
    for i, rec in enumerate(trials):
        problems.extend(validate_trial(rec, i, cands[i], seeds))
    if problems:
        return problems
    best = best_trial_index(trials)
    if best is None:
        return ['no trial has five finite validation AUPRC scores']
    m, sd = mean_std(trials[best]['valid_auprc'])
    stored = record.get('best_trial')
    if stored != best:
        # an exact (mean, std) tie is legitimate; the earliest trial is the canonical winner
        ok = (isinstance(stored, int) and 0 <= stored < len(trials)
              and trials[stored].get('error') is None and trials[stored].get('valid_auprc')
              and mean_std(trials[stored]['valid_auprc']) == (m, sd))
        if not ok:
            problems.append('best_trial {!r} is not the best complete trial ({})'.format(stored, best))
            return problems
    sel = trials[stored]
    if _norm(record.get('params')) != _norm(sel.get('params')):
        problems.append('selected params differ from the best trial')
    if not (_finite(record.get('mean_valid_auprc')) and _finite(record.get('std_valid_auprc'))
            and abs(record['mean_valid_auprc'] - m) <= _TOL
            and abs(record['std_valid_auprc'] - sd) <= _TOL):
        problems.append('stored mean/std of the selected trial do not match its scores')
    return problems


def load_tuned(model, dataset):
    """Return the raw stored tuning record for (model, dataset), or ``None`` if absent."""
    path = tuned_path(model, dataset)
    if not os.path.isfile(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def tuning_status(model, dataset):
    """'missing', 'valid' or 'invalid' for the stored record of a pair (used by --list)."""
    try:
        record = load_tuned(model, dataset)
        if record is None:
            return 'missing'
        return 'valid' if not validate_tuned_record(record, model, dataset) else 'invalid'
    except (OSError, ValueError):
        return 'invalid'


def tuned_params(model, dataset, allow_untuned=False):
    """Hyperparameters to apply for (model, dataset) plus provenance keys.

    Paper datasets return only the provenance keys, so callers keep their defaults.
    For every other pair a *validated* tuned record is required: a missing, stale or
    incompatible record raises ``TunedConfigError`` (final runs). Defaults are used only in
    ``HPARAM_MODE=diagnostic`` / ``allow_untuned=True`` (labelled ``untuned_default``) and
    ``HPARAM_MODE=tuning`` (the tuner's own starting point). ``None`` values in a record
    mean "use the model's own default" and are skipped.
    """
    ds = canonical_dataset(dataset)
    if uses_paper_hparams(model, ds):
        return {'hparam_source': 'paper'}
    mode = hparam_mode()
    if mode == 'tuning':
        return {'hparam_source': 'tuning_defaults'}
    allow_untuned = allow_untuned or mode == 'diagnostic'
    rel = os.path.relpath(tuned_path(model, ds), REPO_ROOT)
    record = None
    try:
        record = load_tuned(model, ds)
        problems = ['no record at ' + rel] if record is None else validate_tuned_record(record, model, ds)
    except (OSError, ValueError) as exc:
        problems = ['unreadable record {}: {}'.format(rel, exc)]
    if problems:
        message = ('{} on {}: no usable tuned configuration ({}). Run: python tune_hparams.py '
                   '--model {} --dataset {}'.format(model, ds, '; '.join(problems[:4]), model, ds))
        if not allow_untuned:
            raise TunedConfigError(message)
        warnings.warn(message + ' -- using untuned defaults (diagnostic run).', stacklevel=2)
        return {'hparam_source': 'untuned_default'}
    params = {k: v for k, v in record['params'].items() if v is not None}
    params['hparam_source'] = 'tuned'
    params['hparam_file'] = rel.replace(os.sep, '/')
    return params


def explicit_cli_dests(parser, argv=None):
    """``dest`` names of options the user actually typed on the command line."""
    argv = sys.argv[1:] if argv is None else argv
    dests = set()
    for action in parser._actions:  # pylint: disable=protected-access
        for opt in action.option_strings:
            if any(a == opt or a.startswith(opt + '=') for a in argv):
                dests.add(action.dest)
    return dests


def apply_tuned_hparams(args, model, parser=None, dataset=None, argv=None):
    """Overlay tuned values onto parsed CLI ``args``.

    Call right after ``parser.parse_args()`` and before the model's
    ``apply_dataset_defaults`` so tuned values are not overwritten.

    An explicit flag that changes a tuned value invalidates the selected configuration:
    final runs reject it; diagnostic runs (``--run_tag diagnostic|tune`` or
    ``HPARAM_MODE=diagnostic``) apply it and are labelled ``tuned_overridden``.
    """
    explicit = explicit_cli_dests(parser, argv) if parser is not None else set()
    if dataset is None:
        dataset = getattr(args, 'dataset', None) or getattr(args, 'file_name', None)
    diagnostic = (getattr(args, 'run_tag', None) in DIAGNOSTIC_RUN_TAGS) or hparam_mode() != 'final'
    params = tuned_params(model, dataset, allow_untuned=diagnostic)
    overridden = {}
    for key, value in params.items():
        if key in explicit:
            if params['hparam_source'] == 'tuned' and getattr(args, key, None) != value:
                overridden[key] = getattr(args, key, None)
            continue
        setattr(args, key, value)
    if overridden:
        message = '{} on {}: explicit flag(s) {} differ from the tuned configuration {}'.format(
            model, canonical_dataset(dataset), overridden, {k: params[k] for k in overridden})
        if not diagnostic:
            raise TunedConfigError(message + '. Remove the flag(s) or run as a diagnostic.')
        warnings.warn(message + ' -- run labelled tuned_overridden.', stacklevel=2)
        params['hparam_source'] = 'tuned_overridden'
        args.hparam_source = 'tuned_overridden'
        args.hparam_overrides = overridden
    ds = canonical_dataset(dataset)
    print('Hyperparameters for {} on {}: {}{}'.format(
        model, ds, params['hparam_source'],
        ' ({})'.format(params['hparam_file']) if 'hparam_file' in params else ''))
    return args


def policy_table():
    """Rows of (model, dataset, 'paper' | 'tune', tuning status 'valid'|'invalid'|'missing')."""
    rows = []
    for model in sorted(PAPER_EVALUATED):
        for ds in DATASETS:
            paper = uses_paper_hparams(model, ds)
            rows.append((model, ds, 'paper' if paper else 'tune',
                         None if paper else tuning_status(model, ds)))
    return rows
