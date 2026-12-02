from contextlib import ExitStack

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from depthbridge import DCAQwen3Config, DCAQwen3ForCausalLM


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original_threads)


@pytest.fixture(scope="module")
def base_checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen3")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        config = Qwen3Config(
            vocab_size=97,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            tie_word_embeddings=True,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        Qwen3ForCausalLM(config).save_pretrained(path)
    return path


@pytest.fixture
def batch():
    input_ids = torch.tensor([[0, 0, 5, 11, 3, 42, 54], [6, 4, 31, 6, 73, 9, 10]])
    attention_mask = input_ids.ne(0).long()
    labels = input_ids.masked_fill(attention_mask == 0, -100)
    labels[0, 2] = -100  # The first real token has no unmasked preceding token.
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def load_dca(base_checkpoint, dtype=torch.float32, attn_implementation="sdpa"):
    return DCAQwen3ForCausalLM.from_base_pretrained(
        base_checkpoint,
        dca_window=2,
        dtype=dtype,
        attn_implementation=attn_implementation,
    )


def trace_forward(model, batch):
    trace = {}

    def capture_residual(name):
        def hook(_module, args, kwargs):
            residual = args[0] if args else kwargs["hidden_states"]
            trace[name] = residual.detach().clone()

        return hook

    def capture_projection(name):
        def hook(_module, _args, output):
            trace[name] = output.detach().clone()

        return hook

    with ExitStack() as hooks, torch.inference_mode():
        for index, layer in enumerate(model.model.layers):
            handle = layer.register_forward_pre_hook(
                capture_residual(f"{index}.residual"), with_kwargs=True
            )
            hooks.callback(handle.remove)
            for projection in ("q_proj", "k_proj", "v_proj"):
                handle = getattr(layer.self_attn, projection).register_forward_hook(
                    capture_projection(f"{index}.{projection}")
                )
                hooks.callback(handle.remove)
        output = model(**batch, use_cache=False)

    assert len(trace) == 4 * model.config.num_hidden_layers
    return output, trace


@pytest.mark.parametrize(
    ("device", "dtype", "backend", "rtol", "atol"),
    [
        ("cpu", torch.float32, "eager", 1e-5, 2e-6),
        ("cpu", torch.float32, "sdpa", 1e-5, 2e-6),
        ("cuda", torch.bfloat16, "sdpa", 0.016, 0.002),
    ],
)
def test_initial_conversion_preserves_residuals_projections_and_loss(
    base_checkpoint, batch, device, dtype, backend, rtol, atol
):
    if device == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        pytest.skip("CUDA with BF16 support is required")
    base = Qwen3ForCausalLM.from_pretrained(
        base_checkpoint, dtype=dtype, attn_implementation=backend
    ).to(device)
    converted = load_dca(base_checkpoint, dtype, backend).to(device)
    assert isinstance(converted.config, DCAQwen3Config)
    assert converted.config.dca_window == 2
    assert converted.lm_head.weight is converted.model.embed_tokens.weight
    converted_state = converted.state_dict()
    for name, value in base.state_dict().items():
        torch.testing.assert_close(converted_state[name], value, rtol=0, atol=0)

    batch = {name: tensor.to(device) for name, tensor in batch.items()}
    if backend == "eager":
        batch.update(output_attentions=True, output_hidden_states=True)
    expected, base_trace = trace_forward(base.eval(), batch)
    observed, converted_trace = trace_forward(converted.eval(), batch)
    torch.testing.assert_close(converted_trace, base_trace, rtol=rtol, atol=atol)
    torch.testing.assert_close(observed.logits, expected.logits, rtol=rtol, atol=atol)
    torch.testing.assert_close(observed.loss, expected.loss, rtol=rtol, atol=atol)
    if backend == "eager":
        assert len(observed.hidden_states) == base.config.num_hidden_layers + 1
        assert len(observed.attentions) == base.config.num_hidden_layers
        torch.testing.assert_close(
            observed.hidden_states, expected.hidden_states, rtol=rtol, atol=atol
        )
        torch.testing.assert_close(
            observed.attentions, expected.attentions, rtol=rtol, atol=atol
        )


def dynamic_weights(model):
    return [
        layer.router.dynamic_weight
        for layer in model.model.layers
        if layer.router is not None
    ]


def test_all_three_dynamic_routes_learn_at_initialization(base_checkpoint, batch):
    model = load_dca(base_checkpoint).train()
    weights = dynamic_weights(model)
    assert weights
    assert all(torch.count_nonzero(weight) == 0 for weight in weights)
    optimizer = torch.optim.SGD(weights, lr=1.0)

    before = model(**batch, use_cache=False)
    before.loss.backward()
    gradients = [weight.grad for weight in weights if weight.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert torch.stack(gradients).abs().sum(dim=(0, 2)).gt(0).all()
    optimizer.step()
    assert torch.stack(weights).abs().sum(dim=(0, 2)).gt(0).all()

    with torch.inference_mode():
        after = model(**batch, use_cache=False)
    assert not torch.equal(before.logits, after.logits)


def test_routes_use_embedding_older_sum_and_last_two_layer_outputs(
    base_checkpoint, batch
):
    # Compare the centered implementation to the direct weighted sum at higher precision.
    model = load_dca(base_checkpoint, dtype=torch.float64).eval()
    last_layer = model.model.layers[-1]
    attention_updates, mlp_updates = [], []
    projection_inputs = {}
    projection_names = ("q_proj", "k_proj", "v_proj")

    def capture_attention(_module, _args, output):
        attention_updates.append(output[0] if isinstance(output, tuple) else output)

    def capture_mlp(_module, _args, output):
        mlp_updates.append(output)

    def capture_projection_input(name):
        def hook(_module, args):
            projection_inputs[name] = args[0]

        return hook

    with ExitStack() as hooks, torch.inference_mode():
        for layer in model.model.layers[:-1]:
            hooks.callback(
                layer.self_attn.register_forward_hook(capture_attention).remove
            )
            hooks.callback(layer.mlp.register_forward_hook(capture_mlp).remove)
        for name in projection_names:
            projection = getattr(last_layer.self_attn, name)
            handle = projection.register_forward_pre_hook(
                capture_projection_input(name)
            )
            hooks.callback(handle.remove)

        router = last_layer.router
        router.bias.copy_(
            torch.linspace(-0.25, 1.5, router.bias.numel()).reshape_as(router.bias)
        )
        router.dynamic_weight.copy_(
            torch.linspace(-0.2, 0.2, router.dynamic_weight.numel()).reshape_as(
                router.dynamic_weight
            )
        )
        model(**batch, use_cache=False)
        deltas = [
            attention + mlp
            for attention, mlp in zip(attention_updates, mlp_updates, strict=True)
        ]
        first, second, third, fourth = deltas
        embedding = model.get_input_embeddings()(batch["input_ids"])
        contributors = torch.stack((embedding, first + second, third, fourth), dim=-2)
        normalized = torch.nn.functional.rms_norm(
            contributors, (model.config.hidden_size,), eps=model.config.rms_norm_eps
        )
        for name, weight, bias in zip(
            projection_names, router.dynamic_weight, router.bias, strict=True
        ):
            gates = torch.relu((normalized @ weight).unsqueeze(-1) + bias)
            expected = last_layer.input_layernorm((gates * contributors).sum(dim=-2))
            torch.testing.assert_close(
                projection_inputs[name], expected, rtol=1e-8, atol=1e-9
            )


def test_trained_routing_round_trips_and_decodes_with_cache(
    base_checkpoint, batch, tmp_path
):
    converted = load_dca(base_checkpoint).eval()
    with torch.no_grad():
        for index, weight in enumerate(dynamic_weights(converted), start=1):
            weight.fill_(0.125 * index)
    converted.save_pretrained(tmp_path)
    assert isinstance(AutoConfig.from_pretrained(tmp_path), DCAQwen3Config)
    restored = AutoModelForCausalLM.from_pretrained(
        tmp_path, attn_implementation="sdpa"
    ).eval()
    assert isinstance(restored, DCAQwen3ForCausalLM)
    assert restored.lm_head.weight is restored.model.embed_tokens.weight
    torch.testing.assert_close(
        restored.state_dict(), converted.state_dict(), rtol=0, atol=0
    )

    input_ids, attention_mask = batch["input_ids"], batch["attention_mask"]
    with torch.inference_mode():
        expected = converted(**batch, use_cache=False)
        full = restored(**batch, use_cache=False)
        torch.testing.assert_close(full.logits, expected.logits, rtol=0, atol=0)
        torch.testing.assert_close(full.loss, expected.loss, rtol=0, atol=0)

        cache = None
        cached_logits = []
        for end in range(1, input_ids.size(1) + 1):
            output = restored(
                input_ids=input_ids[:, end - 1 : end],
                attention_mask=attention_mask[:, :end],
                past_key_values=cache,
                use_cache=True,
            )
            cache = output.past_key_values
            cached_logits.append(output.logits)

        assert cache.get_seq_length() == input_ids.size(1)
        active_tokens = attention_mask.bool()
        torch.testing.assert_close(
            torch.cat(cached_logits, dim=1)[active_tokens],
            full.logits[active_tokens],
            rtol=1e-5,
            atol=2e-6,
        )
        generation_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": 3,
            "do_sample": False,
        }
        torch.testing.assert_close(
            restored.generate(**generation_kwargs, use_cache=True),
            restored.generate(**generation_kwargs, use_cache=False),
        )


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_gradient_checkpointing_preserves_routing_and_backbone_gradients(
    base_checkpoint, batch, use_reentrant
):
    # Reentrant backward can sum the shared embedding's contributions in a different order.
    regular = load_dca(base_checkpoint, dtype=torch.float64).train()
    checkpointed = load_dca(base_checkpoint, dtype=torch.float64).train()
    # Exercise gradients through the layer history in addition to the identity route.
    with torch.no_grad():
        for regular_weight, checkpointed_weight in zip(
            dynamic_weights(regular), dynamic_weights(checkpointed), strict=True
        ):
            regular_weight.fill_(0.25)
            checkpointed_weight.copy_(regular_weight)
    checkpointed.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": use_reentrant}
    )
    assert checkpointed.is_gradient_checkpointing

    expected = regular(**batch, use_cache=False)
    observed = checkpointed(**batch, use_cache=False)
    expected.loss.backward()
    observed.loss.backward()
    torch.testing.assert_close(observed.loss, expected.loss)
    torch.testing.assert_close(
        {name: param.grad for name, param in checkpointed.named_parameters()},
        {name: param.grad for name, param in regular.named_parameters()},
        rtol=1e-7,
        atol=5e-10,
    )
