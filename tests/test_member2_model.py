"""
Fast offline unit tests for Member 2 (`ArTSTASRModel` and `train.py`).

Uses a tiny `SpeechT5Config` + tiny SentencePiece tokenizer saved to a temp folder
so we test the real Hugging Face `from_pretrained` / `save_pretrained` / `generate`
paths in seconds without downloading the 600 MB `MBZUAI/artst_asr` weights.

Run via:
    pytest tests/test_member2_model.py -v
"""

import copy
import sys
from pathlib import Path

import pytest
import sentencepiece as spm
import torch
from torch.optim import AdamW
from transformers import (
    SpeechT5Config,
    SpeechT5FeatureExtractor,
    SpeechT5ForSpeechToText,
    SpeechT5Processor,
    SpeechT5Tokenizer,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contracts import make_dummy_batch, validate_batch, validate_model_output
from src.model import train
from src.model.artst_asr import ArTSTASRModel
from src.model.train import (
    autocast_context,
    evaluate_epoch,
    make_grad_scaler,
    parse_args,
    save_training_curves,
    set_seed,
    train_one_epoch,
)


@pytest.fixture(scope="module")
def tiny_checkpoint_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a tiny valid SpeechT5 ASR checkpoint (model + tokenizer + processor)."""
    base_dir = tmp_path_factory.mktemp("tiny_artst")
    corpus_path = base_dir / "corpus.txt"
    corpus_path.write_text(
        "\n".join(
            [
                "مرحبا بكم في اختبار النظام",
                "السلام عليكم ورحمة الله وبركاته",
                "اللغة العربية جميلة جدا",
                "التعرف التلقائي على الكلام",
            ]
            * 10
        ),
        encoding="utf-8",
    )

    spm_prefix = base_dir / "spm"
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(spm_prefix),
        vocab_size=40,
        model_type="char",
        pad_id=1,
        bos_id=0,
        eos_id=2,
        unk_id=3,
    )

    tokenizer = SpeechT5Tokenizer(vocab_file=str(base_dir / "spm.model"))
    feature_extractor = SpeechT5FeatureExtractor()
    processor = SpeechT5Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)

    cfg = SpeechT5Config(
        vocab_size=len(tokenizer),
        encoder_layers=2,
        decoder_layers=2,
        hidden_size=64,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        conv_dim=(16, 16, 16, 16, 16, 16, 16),
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        decoder_start_token_id=tokenizer.bos_token_id,
    )
    model = SpeechT5ForSpeechToText(cfg)

    ckpt_dir = base_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    processor.save_pretrained(ckpt_dir)
    return ckpt_dir


def test_forward_matches_contract(tiny_checkpoint_dir: Path) -> None:
    """ArTSTASRModel.forward() must satisfy Decision #9A and flow gradients."""
    artst = ArTSTASRModel(tiny_checkpoint_dir)
    vocab_size = artst.model.config.vocab_size

    batch = make_dummy_batch(batch_size=2, t_wav=16000, tgt_len=12, vocab_size=vocab_size)
    validate_batch(batch)

    output = artst(batch)
    validate_model_output(output, batch_size=2, tgt_len=12)
    assert output["loss"] is not None
    assert output["ctc_logits"] is None

    output["loss"].backward()
    has_grad = any(p.grad is not None for p in artst.parameters())
    assert has_grad, "Expected gradients to flow through ArTSTASRModel"


def test_freeze_and_unfreeze_feature_encoder(tiny_checkpoint_dir: Path) -> None:
    """freeze_feature_encoder() freezes only the 7-layer CNN; unfreeze_all() restores all."""
    artst = ArTSTASRModel(tiny_checkpoint_dir)

    artst.freeze_feature_encoder()
    cnn_params = list(artst.model.speecht5.encoder.prenet.feature_encoder.parameters())
    assert len(cnn_params) > 0
    assert all(not p.requires_grad for p in cnn_params)

    # Transformer encoder layers should still remain trainable
    transformer_params = list(artst.model.speecht5.encoder.wrapped_encoder.parameters())
    assert any(p.requires_grad for p in transformer_params)

    artst.unfreeze_all()
    assert all(p.requires_grad for p in artst.parameters())


def test_save_and_reload_pretrained(tiny_checkpoint_dir: Path, tmp_path: Path) -> None:
    """save_pretrained() must write model + tokenizer + processor loadable by Member 3."""
    artst = ArTSTASRModel(tiny_checkpoint_dir)
    export_dir = tmp_path / "exported_best"
    artst.save_pretrained(export_dir)

    # Member 3's exact handoff contract: load all three HF classes from `checkpoints/best`
    reloaded_model = SpeechT5ForSpeechToText.from_pretrained(export_dir)
    reloaded_tokenizer = SpeechT5Tokenizer.from_pretrained(export_dir)
    reloaded_processor = SpeechT5Processor.from_pretrained(export_dir)

    assert reloaded_model.config.vocab_size == artst.model.config.vocab_size
    assert reloaded_tokenizer.pad_token_id == artst.tokenizer.pad_token_id
    assert reloaded_processor.tokenizer.pad_token_id == artst.tokenizer.pad_token_id


def test_train_and_eval_epoch_reduce_loss(tiny_checkpoint_dir: Path, tmp_path: Path) -> None:
    """train_one_epoch() reduces loss on a fixed batch; evaluate_epoch() and curves work."""
    torch.manual_seed(42)
    device = torch.device("cpu")
    artst = ArTSTASRModel(tiny_checkpoint_dir).to(device)
    vocab_size = artst.model.config.vocab_size

    fixed_batch = make_dummy_batch(batch_size=2, t_wav=8000, tgt_len=10, vocab_size=vocab_size)
    # A simple list of batches acts as a DataLoader for unit testing
    fake_loader = [fixed_batch, fixed_batch]

    optimizer = AdamW(artst.parameters(), lr=5e-3)
    scaler = make_grad_scaler(use_fp16=False)

    losses = []
    for _ in range(4):
        loss = train_one_epoch(
            artst=artst,
            dataloader=fake_loader,
            optimizer=optimizer,
            scheduler=None,
            scaler=scaler,
            device=device,
            grad_accum_steps=2,
            max_grad_norm=1.0,
            use_fp16=False,
        )
        losses.append(loss)

    assert losses[-1] < losses[0], f"Expected loss to drop, got {losses}"

    val_loss, val_wer = evaluate_epoch(
        artst=artst,
        dataloader=[fixed_batch],
        device=device,
        use_fp16=False,
        compute_wer=True,
    )
    assert val_loss > 0.0
    assert val_wer is not None and val_wer >= 0.0

    results_dir = tmp_path / "results"
    save_training_curves(
        {"train_loss": losses, "val_loss": [val_loss] * len(losses), "val_wer": [val_wer] * len(losses)},
        results_dir,
    )
    assert (results_dir / "training_curves.png").exists()
    assert (results_dir / "train_history.json").exists()


def test_cli_save_dir_protects_best_checkpoint() -> None:
    """Dummy smoke tests must default to checkpoints/smoke, not checkpoints/best."""
    smoke_args = parse_args(["--dummy_smoke_test"])
    assert smoke_args.save_dir == Path("checkpoints/smoke")

    train_args = parse_args(["--train_csv", "data/train.csv"])
    assert train_args.save_dir == Path("checkpoints/best")

    # Running with neither --train_csv nor --dummy_smoke_test must fail cleanly
    with pytest.raises(SystemExit):
        parse_args([])


def test_partial_accumulation_group_scaled_correctly(tiny_checkpoint_dir: Path) -> None:
    """A 1-batch partial window with grad_accum_steps=2 must match grad_accum_steps=1."""
    device = torch.device("cpu")
    base_model = ArTSTASRModel(tiny_checkpoint_dir).to(device)
    model_a = copy.deepcopy(base_model)
    model_b = copy.deepcopy(base_model)

    torch.manual_seed(0)
    batch = make_dummy_batch(batch_size=2, t_wav=8000, tgt_len=10, vocab_size=base_model.model.config.vocab_size)

    for model, accum in ((model_a, 1), (model_b, 2)):
        set_seed(123)
        opt = AdamW(model.parameters(), lr=1e-3)
        train_one_epoch(
            artst=model,
            dataloader=[batch],
            optimizer=opt,
            scheduler=None,
            scaler=make_grad_scaler(use_fp16=False),
            device=device,
            grad_accum_steps=accum,
            max_grad_norm=1.0,
            use_fp16=False,
        )

    for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
        assert torch.allclose(p_a, p_b, atol=1e-6)


def test_scheduler_skips_when_fp16_scaler_drops(tiny_checkpoint_dir: Path) -> None:
    """LR scheduler must not advance if GradScaler skips an FP16 step (scale drops)."""
    device = torch.device("cpu")
    artst = ArTSTASRModel(tiny_checkpoint_dir).to(device)
    batch = make_dummy_batch(batch_size=2, t_wav=8000, tgt_len=10, vocab_size=artst.model.config.vocab_size)

    class _FakeScaler:
        def __init__(self, drop_scale: bool):
            self._scale = 1024.0
            self._drop_scale = drop_scale

        def is_enabled(self) -> bool:
            return True

        def get_scale(self) -> float:
            return self._scale

        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            return loss

        def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
            pass

        def step(self, optimizer: torch.optim.Optimizer) -> None:
            if not self._drop_scale:
                optimizer.step()

        def update(self) -> None:
            if self._drop_scale:
                self._scale /= 2.0

    class _CountingScheduler:
        def __init__(self):
            self.steps = 0

        def step(self) -> None:
            self.steps += 1

    opt = AdamW(artst.parameters(), lr=1e-3)

    skipped_sched = _CountingScheduler()
    train_one_epoch(
        artst=artst,
        dataloader=[batch],
        optimizer=opt,
        scheduler=skipped_sched,
        scaler=_FakeScaler(drop_scale=True),
        device=device,
        grad_accum_steps=1,
        use_fp16=False,
    )
    assert skipped_sched.steps == 0

    normal_sched = _CountingScheduler()
    train_one_epoch(
        artst=artst,
        dataloader=[batch],
        optimizer=opt,
        scheduler=normal_sched,
        scaler=_FakeScaler(drop_scale=False),
        device=device,
        grad_accum_steps=1,
        use_fp16=False,
    )
    assert normal_sched.steps == 1


def test_empty_validation_dataset_stops_before_model_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train", "--train_csv", "train.csv", "--val_csv", "empty.csv"])

    def dataset(path, is_train, apply_augmentation):
        return [1] if is_train else []

    monkeypatch.setattr(train, "ArabicASRDataset", dataset)
    monkeypatch.setattr(train, "ArTSTASRModel", lambda _: pytest.fail("Model loaded before validation"))
    with pytest.raises(ValueError, match=r"Validation dataset is empty.*empty[.]csv"):
        train.main()


def test_empty_validation_loader_raises(tiny_checkpoint_dir: Path) -> None:
    artst = ArTSTASRModel(tiny_checkpoint_dir)
    with pytest.raises(ValueError, match="Validation loader contains no batches"):
        evaluate_epoch(artst, [], torch.device("cpu"), use_fp16=False)


def test_amp_compatibility_helpers() -> None:
    """make_grad_scaler and autocast_context must work cleanly when disabled."""
    scaler = make_grad_scaler(use_fp16=False)
    assert not scaler.is_enabled()
    with autocast_context(use_fp16=False):
        x = torch.ones(2, 2)
        assert x.dtype == torch.float32
