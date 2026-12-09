import pytest
import torch

from trainite.cli.init import Init, init_project
from trainite.config.base import (
    DataConfigBase,
    DataLoaderConfig,
    OptimizerConfig,
    OutputConfig,
    ProjectConfig,
    SplitConfig,
    TrainerConfig,
)
from trainite.config.datasets import ArithmeticAdditionDatasetConfig, PromptCompletionTransformConfig
from trainite.config.loss import AbacusTransformerLoss
from trainite.config.models import AbacusTransformerModelConfig
from trainite.config.preprocessors import CharTokenizerConfig
from trainite.models.abacus_transformer import (
    AbacusEmbedding,
    AbacusTransformerModel,
    compute_abacus_positions,
    resolve_digit_token_ids,
)
from trainite.preprocessors.char_tokenizer import CharTokenizer
from trainite.trainers.decoder_trainer import Trainer


def test_compute_abacus_positions_and_doc_boundaries() -> None:
    tokenizer = CharTokenizer("0123456789+")
    # "123+45" -> [BOS=1, 6, 7, 8, 15('+'), 9, 10, SEP=2, 11, 12]
    ids = torch.tensor([[1, 6, 7, 8, 15, 9, 10, 2, 11, 12]])
    digit_ids = torch.tensor(resolve_digit_token_ids(tokenizer), dtype=torch.long)
    mask = torch.isin(ids, digit_ids)
    pos = compute_abacus_positions(ids, mask)
    assert pos.tolist() == [[0, 1, 2, 3, 0, 1, 2, 0, 1, 2]]

    # Packed digits across document boundary must reset to 1
    packed = torch.tensor([[6, 7, 8, 9, 10]])
    doc_ids = torch.tensor([[0, 0, 1, 1, 1]])
    pos_packed = compute_abacus_positions(packed, torch.ones_like(packed, dtype=torch.bool), doc_ids=doc_ids)
    assert pos_packed.tolist() == [[1, 2, 1, 2, 3]]


@pytest.mark.parametrize("charset", ["@universal", "0123456789+"])
def test_resolve_digit_token_ids_from_char_tokenizer(charset: str) -> None:
    tok = CharTokenizer(charset)
    ids = resolve_digit_token_ids(tok)
    assert len(ids) == 10
    assert [tok.id_to_char[i] for i in ids] == list("0123456789")


def test_abacus_embedding_random_offset_train_vs_eval() -> None:
    emb = AbacusEmbedding(embedding_dim=8, max_seq_len=64, max_offset=20, digit_token_ids=tuple(range(5, 15)))
    ids = torch.tensor([[1, 5, 6, 7, 15, 8, 9]])

    emb.eval()
    out_eval_1 = emb(ids)
    out_eval_2 = emb(ids)
    assert torch.equal(out_eval_1, out_eval_2)

    emb.train()
    torch.manual_seed(0)
    out_train_1 = emb(ids)
    torch.manual_seed(0)
    out_train_2 = emb(ids)
    # Same torch seed produces identical random offset
    assert torch.equal(out_train_1, out_train_2)
    # Non-digit positions stay at index 0 regardless of random offset
    assert torch.equal(out_train_1[:, 0], out_eval_1[:, 0])
    assert torch.equal(out_train_1[:, 4], out_eval_1[:, 4])
    # Digit positions are shifted during training
    assert not torch.equal(out_train_1[:, 1], out_eval_1[:, 1])


@pytest.mark.parametrize("input_injection", [True, False])
@pytest.mark.parametrize("use_rope", [False, True])
@pytest.mark.parametrize("norm_scheme", ["post", "pre"])
@pytest.mark.parametrize("use_glu", [True, False])
def test_abacus_model_variants_forward(
    input_injection: bool,
    use_rope: bool,
    norm_scheme: str,
    use_glu: bool,
) -> None:
    tok = CharTokenizer("0123456789+")
    model = AbacusTransformerModel(
        vocab_size=tok.vocab_size,
        hidden_size=16,
        num_layers=2,
        num_heads=2,
        feedforward_dim=32,
        max_seq_len=64,
        max_offset=10,
        input_injection=input_injection,
        use_rope=use_rope,
        norm_scheme=norm_scheme,  # type: ignore[arg-type]
        use_glu=use_glu,
        pad_token_id=tok.pad_token_id,
        tokenizer=tok,
    )
    ids = torch.randint(0, tok.vocab_size, (2, 12))
    out = model(ids)
    assert out.shape == (2, 12, tok.vocab_size)


def test_abacus_model_trains_with_decoder_trainer_and_grad_accum(tmp_path) -> None:
    cfg = ProjectConfig(
        project_name="abacus-test",
        preprocessor=CharTokenizerConfig(charset="0123456789+"),
        model=AbacusTransformerModelConfig(
            collate_fn_target="trainite.shared.utils.CausalLMCollateFn",
            hidden_size=16,
            num_layers=2,
            num_heads=2,
            feedforward_dim=32,
            max_seq_len=64,
            max_offset=10,
        ),
        optimizer=OptimizerConfig(lr=1e-3),
        loss=AbacusTransformerLoss(),
        data=DataConfigBase(
            train=SplitConfig(
                dataset=ArithmeticAdditionDatasetConfig(size=16, min_digits=2, max_digits=3, reverse_digits=True),
                transform=PromptCompletionTransformConfig(
                    _target_="trainite.datasets.arithmetic_addition.PromptCompletionTransform"
                ),
                dataloader=DataLoaderConfig(batch_size=4, shuffle=True, num_workers=0),
            ),
            val=SplitConfig(
                dataset=ArithmeticAdditionDatasetConfig(
                    size=8, min_digits=2, max_digits=3, seed=99, reverse_digits=True
                ),
                transform=PromptCompletionTransformConfig(
                    _target_="trainite.datasets.arithmetic_addition.PromptCompletionTransform"
                ),
                dataloader=DataLoaderConfig(batch_size=4, shuffle=False, num_workers=0),
            ),
        ),
        trainer=TrainerConfig(
            epochs=1,
            log_every_steps=2,
            early_stopping_patience=None,
            grad_clip_norm=1.0,
            gradient_accumulation_steps=2,
        ),
        output=OutputConfig(root=str(tmp_path), run_name="abacus_grad_accum"),
        device="cpu",
    )
    trainer = Trainer(cfg)
    assert trainer.model.abacus_emb.digit_ids_tensor.tolist() == list(range(5, 15))
    trainer.run()


def test_init_project_with_abacus_and_arithmetic_addition(tmp_path) -> None:
    project_dir = tmp_path / "abacus-arith"
    init_project(
        Init(
            project_dir=str(project_dir),
            model=("abacus-transformer",),
            dataset="arithmetic-addition",
            trainer="decoder-trainer",
        )
    )
    assert (project_dir / "models" / "abacus_transformer.py").exists()
    assert (project_dir / "dataset_impl" / "arithmetic_addition.py").exists()
    assert (project_dir / "config.yaml").exists()
    assert (project_dir / "main.py").exists()


def test_abacus_deepnorm_straight_initialization() -> None:
    torch.manual_seed(0)
    hidden_size = 64
    model = AbacusTransformerModel(
        vocab_size=32,
        hidden_size=hidden_size,
        num_layers=4,
        num_heads=4,
        feedforward_dim=128,
        max_seq_len=128,
        pad_token_id=0,
    )
    expected_std = hidden_size**-0.5
    assert torch.all(model.embedding.weight[0] == 0)
    assert abs(model.embedding.weight[1:].std().item() - expected_std) < 0.03
    assert abs(model.abacus_emb.embedding.weight.std().item() - expected_std) < 0.03
