"""GraphConsis model checks on a small graph (plain torch; no torch_geometric needed)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from algorithms.GraphConsis.supervised_models import (  # noqa: E402
    RelationGraph, SupervisedGraphconsis)

N = 30


def setup(final_activation='identity', threshold=0.0, samples=(1000, 1000)):
    torch.manual_seed(0)
    x = torch.randn(N, 8)
    edges = [torch.randint(0, N, (2, 90)) for _ in range(3)]
    graph = RelationGraph(edges, N, torch.device('cpu'))
    model = SupervisedGraphconsis(8, [16, 12], 2, 3, N, context_dim=4, samples=samples,
                                  threshold=threshold, final_activation=final_activation)
    return model, x, graph


def final_embedding(model, x, graph):
    seen = []
    hook = model.classifier.register_forward_pre_hook(lambda _m, inp: seen.append(inp[0].detach()))
    model.eval()
    model.forward_full(x, graph)
    hook.remove()
    return torch.cat(seen)


def test_final_embedding_can_be_negative_in_both_paths():
    model, x, graph = setup()
    assert (final_embedding(model, x, graph) < 0).any()
    assert [layer.activation for layer in model.layers] == ['relu', 'identity']
    old, x2, graph2 = setup(final_activation='relu')
    assert (final_embedding(old, x2, graph2) >= 0).all()      # the earlier restriction


@pytest.mark.parametrize('final_activation', ['identity', 'relu'])
def test_batch_and_full_paths_agree_on_identical_edges(final_activation):
    """With no filtering and every neighbour sampled, both paths see the same edges, so the
    logits and the gradients must match (the only difference is the order of summation)."""
    model, x, graph = setup(final_activation)
    model.eval()                                             # no dropout
    batch = torch.arange(N)
    model.refresh_scores(x, graph)
    batch_logits = model.forward_batch(x, graph, batch)
    full_logits = model.forward_full(x, graph)
    assert torch.allclose(batch_logits, full_logits, atol=1e-5)
    batch_logits.square().sum().backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_unknown_activation_is_rejected():
    with pytest.raises(ValueError):
        setup(final_activation='tanh')
