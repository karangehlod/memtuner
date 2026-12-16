import pytest


@pytest.mark.unit
def test_embed_batch_size_decreases_for_longer_model_sequences(monkeypatch: pytest.MonkeyPatch):
    from benchmark.resources import hw_probe

    gib = 1024**3
    monkeypatch.setattr(hw_probe, "DEVICE", "cuda")
    monkeypatch.setattr(hw_probe, "CUDA_AVAILABLE", True)
    monkeypatch.setattr(hw_probe, "GPU_VRAM_MB", 16 * 1024)
    monkeypatch.setattr(hw_probe._torch.cuda, "mem_get_info", lambda: (8 * gib, 16 * gib))

    default_sequence_batch = hw_probe.embed_batch_size(768)
    long_sequence_batch = hw_probe.embed_batch_size(768, seq_len=2048)

    assert default_sequence_batch == 256
    assert long_sequence_batch == 64
