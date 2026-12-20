"""
Fast offline unit tests for Member 2 (`ArTSTASRModel` and `train.py`).

Uses a tiny `SpeechT5Config` + tiny SentencePiece tokenizer saved to a temp folder
so we test the real Hugging Face `from_pretrained` / `save_pretrained` / `generate`
paths in seconds without downloading the 600 MB `MBZUAI/artst_asr` weights.

Run via:
    pytest tests/test_member2_model.py -v
"""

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
from src.model.artst_asr import ArTSTASRModel
from src.model.train import evaluate_epoch, save_training_curves, train_one_epoch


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
    scaler = torch.amp.GradScaler("cuda", enabled=False)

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
