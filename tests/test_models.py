import torch
import torch.nn.functional as F

from src.models.backprop_mlp import BackpropMLP
from src.models.ff_layer import FFLayer
from src.models.forward_forward_mlp import ForwardForwardMLP


def test_goodness_and_local_loss():
    layer = FFLayer(4, 3, threshold=0.5, learning_rate=0.001)
    positive = torch.tensor([[1.0, 2.0, 3.0]])
    negative = torch.zeros_like(positive)
    assert torch.allclose(layer.goodness(positive), torch.tensor([14 / 3]))
    expected = F.softplus(torch.tensor(0.5 - 14 / 3)) + F.softplus(torch.tensor(-0.5))
    assert torch.allclose(layer.local_loss(positive, negative), expected)


def test_shapes_and_prediction():
    images = torch.randn(3, 1, 28, 28)
    bp = BackpropMLP(hidden_dims=[16, 8])
    ff = ForwardForwardMLP(hidden_dims=[16, 8])
    assert bp(images).shape == (3, 10)
    assert ff.class_scores(images).shape == (3, 10)
    assert ff.predict(images).shape == (3,)


def test_ff_updates_each_layer_without_cross_layer_gradients():
    torch.manual_seed(3)
    model = ForwardForwardMLP(hidden_dims=[16, 8], learning_rate=0.01)
    positive = torch.randn(5, 794)
    negative = torch.randn(5, 794)
    before = [[p.detach().clone() for p in layer.parameters()] for layer in model.layers]
    loss = model.train_step(positive, negative)
    assert loss > 0
    for layer, previous in zip(model.layers, before):
        assert any(not torch.equal(p, old) for p, old in zip(layer.parameters(), previous))
    model.layers[0].optimizer.zero_grad(set_to_none=True)
    detached = model.layers[0](positive).detach()
    model.layers[1].train_step(detached, detached + 0.1)
    assert all(p.grad is None for p in model.layers[0].parameters())

