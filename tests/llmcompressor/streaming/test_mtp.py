from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch import nn

from llmcompressor.streaming import mtp
from llmcompressor.streaming.mtp import StreamingMTPWrapper


def test_passthrough_mtp_is_not_constructed_or_materialized(monkeypatch):
    model = nn.Module()
    model.config = SimpleNamespace(
        get_text_config=lambda: SimpleNamespace(mtp_num_hidden_layers=1)
    )
    model.streaming_mtp_passthrough = True
    build = Mock()
    monkeypatch.setattr(mtp, "build_mtp_model", build)

    wrapper = StreamingMTPWrapper.attach(model)

    assert wrapper.attached is False
    assert wrapper.weight_conversions == ()
    assert not hasattr(model, "mtp")
    build.assert_not_called()


def test_mtp_attachment_remains_available_without_passthrough(monkeypatch):
    model = nn.Module()
    model.config = SimpleNamespace(
        get_text_config=lambda: SimpleNamespace(mtp_num_hidden_layers=1)
    )
    model.embed_tokens = nn.Embedding(4, 3)
    prediction = nn.Module()
    prediction.embed_tokens = model.embed_tokens
    prediction.projection = nn.Linear(3, 3)
    with torch.device("meta"):
        prediction.projection = nn.Linear(3, 3)
    build = Mock(return_value=prediction)
    monkeypatch.setattr(mtp, "get_mtp_config", Mock(return_value=model.config))
    monkeypatch.setattr(mtp, "build_mtp_model", build)
    monkeypatch.setattr(mtp, "_prepare_mtp_forward_namespace", Mock())
    monkeypatch.setattr(
        mtp, "get_streaming_mtp_weight_conversions", Mock(return_value=[])
    )

    wrapper = StreamingMTPWrapper.attach(model)

    assert wrapper.attached is True
    assert model.mtp is prediction
    assert prediction.projection.weight.is_meta
    assert prediction.embed_tokens is model.embed_tokens
    assert "embed_tokens" not in prediction._modules
