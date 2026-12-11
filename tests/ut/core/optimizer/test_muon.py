# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Unit tests for the Muon optimizer."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, Tuple, Union
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyper_parallel.components.functional import make_gram_newton_schulz
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.dtensor.placement_types import Shard, StridedShard
from hyper_parallel.core.optimizer import muon_shard
from hyper_parallel.core.optimizer.muon import (
    Muon,
    NSInputTransform,
    _MuonPipelineTask,
    _NS_ASYM5_COEFFS,
    _NS_LEGACY_COEFFS,
    zeropower_via_newtonschulz5,
)
from hyper_parallel.core.optimizer.muon_shard import (
    build_pad_ns_inputs,
    build_param_shard_metadata_for_group,
    chunk_update_by_layout,
    fused_allgather_dtensor_params,
)
from hyper_parallel.core.optimizer.optimizer import BaseDistributedOptimizer
from hyper_parallel.core.optimizer import get_hyper_optimizer
from hyper_parallel.core.optimizer.sharding_category import (
    CommDomainKey,
    HSDPCommGroup,
    HSDPGroupAssignment,
    ParamLayoutSpec,
    ParamRecord,
)
from hyper_parallel.tools.dryrun.patches.trainer.optimizer import install_optimizer_patches


def _plain_ns_group(**overrides):
    """Group dict covering every key consumed by the batched NS paths."""
    group = {
        "lr": 0.01,
        "matched_adamw_rms": 0.2,
        "ns_steps": 1,
        "ns_variant": "asym5",
        "ns_coefficients": None,
        "ns_epsilon": 1e-10,
        "zero_rms_scale_mode": "zero",
        "apply_lr_in_update": False,
    }
    group.update(overrides)
    return group


def test_build_shard_metadata_updates_existing_record():
    """Refresh shard metadata without invalidating a batch's parameter record."""
    parameter = torch.nn.Parameter(torch.ones(3, 4))
    record = ParamRecord(0, parameter)
    domain = CommDomainKey((1,), (0,), (), (0,))
    layout = ParamLayoutSpec(2, ((0, 0),), ())
    records = [record]
    group = HSDPCommGroup(domain, layout, shard_pgs=(None,), records=records)

    first_meta = build_param_shard_metadata_for_group(group)[parameter]
    latest_meta = build_param_shard_metadata_for_group(group)[parameter]

    assert group.records is records
    assert group.records[0] is record
    assert record.shard_meta is latest_meta
    assert first_meta is not latest_meta
    assert latest_meta.stage_metas[0].split_sizes == (3,)


def test_compute_batched_ns_updates_accepts_plain_parameter_without_sharding():
    """The no-shard path should support ordinary torch parameters."""
    optimizer = object.__new__(Muon)
    optimizer.reshape_fn = None
    optimizer.ns_transform_fn = None
    optimizer.zeropower_fn = None
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    ns_inputs = {parameter: torch.ones(2, 2)}
    group = _plain_ns_group()

    updates = optimizer._compute_batched_ns_updates(  # pylint: disable=protected-access
        [parameter], ns_inputs, group, no_shard=True)

    assert updates[parameter].shape == parameter.shape


def test_compute_batched_ns_updates_with_transform_accepts_plain_parameter():
    """The ns_transform_fn routing path should also support plain parameters."""
    optimizer = object.__new__(Muon)
    optimizer.reshape_fn = None
    optimizer.ns_transform_fn = lambda param_fqn, ns_input: None
    optimizer.zeropower_fn = None
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    ns_inputs = {parameter: torch.ones(2, 2)}
    group = _plain_ns_group()

    updates = optimizer._compute_batched_ns_updates(  # pylint: disable=protected-access
        [parameter], ns_inputs, group, no_shard=True)

    assert updates[parameter].shape == parameter.shape


@pytest.mark.parametrize("input_mode", ["plain", "reshape", "transform"])
def test_muon_gram_callback_restores_updates(input_mode: str) -> None:
    """Feature: Gram NS callback integration.

    Description: Run plain, reshape and reversible transform preparation routes.
    Expectation: The two-argument callback restores updates to the original shape.
    """
    calls = []

    def backend(inputs: torch.Tensor) -> torch.Tensor:
        """Record the prepared shape and return deterministic updates."""
        calls.append(tuple(inputs.shape))
        return inputs.clone().mul_(2)

    implementation = MagicMock(return_value=backend)
    with patch(
        "hyper_parallel.components.functional.gram_newton_schulz._load_gram_newton_schulz",
        return_value=implementation,
    ):
        callback = make_gram_newton_schulz([(1, 0, 0)] * 3, use_kernels=False)

    optimizer = object.__new__(Muon)
    optimizer.zeropower_fn = callback
    optimizer.reshape_fn = None
    optimizer.ns_transform_fn = None
    parameter = torch.nn.Parameter(torch.ones(8, 8))
    parameter.model_name = "weight"
    original = torch.arange(64, dtype=torch.float32).view(8, 8)

    if input_mode == "reshape":
        optimizer.reshape_fn = lambda name, tensor: [tensor.view(4, 2, 8)]
    elif input_mode == "transform":
        def transform(name: str, tensor: torch.Tensor) -> NSInputTransform:
            """Split a matrix into slices with a matching restoration callback."""
            assert name == parameter.model_name, f"expected={parameter.model_name}, got={name}"
            def restore(updates: list[torch.Tensor], output: torch.Tensor) -> None:
                """Join transformed slice updates in their original order."""
                output.copy_(torch.cat(updates, dim=0))

            return NSInputTransform(tensors=[tensor[:4], tensor[4:]], restore=restore)

        optimizer.ns_transform_fn = transform

    updates = optimizer._compute_batched_ns_updates(  # pylint: disable=protected-access
        [parameter], {parameter: original.clone()},
        _plain_ns_group(ns_steps=3, matched_adamw_rms=0, zero_rms_scale_mode="use_lr"), no_shard=True,
    )
    torch.testing.assert_close(updates[parameter], original * 2)
    expected_shapes = {"plain": (8, 8), "reshape": (4, 2, 8), "transform": (2, 4, 8)}
    assert calls == [expected_shapes[input_mode]], f"expected={expected_shapes[input_mode]}, got={calls}"
    assert len(implementation.call_args.kwargs["ns_coefficients"]) == 3, (
        f"expected=3 coefficient groups, got={implementation.call_args.kwargs['ns_coefficients']}"
    )


@pytest.mark.parametrize("variant,steps", [("legacy", 1), ("legacy", 6), ("asym5", 1), ("asym5", 5), ("asym5", 6)])
def test_native_ns_coefficient_resolution_preserves_updates(variant: str, steps: int) -> None:
    """Feature: Native NS coefficient resolution.

    Description: Compare legacy/asym5 schedules against explicit custom schedules.
    Expectation: Updates remain bitwise equal, including asym5 step truncation.
    """
    coefficients = (_NS_LEGACY_COEFFS,) * steps if variant == "legacy" else _NS_ASYM5_COEFFS[:steps]
    inputs = torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(17))
    expected = zeropower_via_newtonschulz5(
        inputs, steps=len(coefficients), ns_variant="custom", ns_coefficients=coefficients,
    )
    actual = zeropower_via_newtonschulz5(inputs, steps=steps, ns_variant=variant)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_muon_rejects_invalid_ns_variant():
    """ns_variant outside legacy/asym5/custom must raise."""
    with pytest.raises(ValueError, match="ns_variant"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], ns_variant="unknown")


def test_muon_rejects_ns_coefficients_without_custom_variant():
    """ns_coefficients is only valid together with ns_variant='custom'."""
    with pytest.raises(ValueError, match="ns_coefficients"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            ns_variant="asym5",
            ns_coefficients=[(3.4445, -4.7750, 2.0315)],
        )


def test_muon_rejects_missing_or_short_ns_coefficients():
    """Custom NS requires at least ns_steps coefficient groups."""
    with pytest.raises(ValueError, match="ns_coefficients"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], ns_variant="custom")
    with pytest.raises(ValueError, match="exceeds"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            ns_variant="custom",
            ns_steps=2,
            ns_coefficients=[(3.4445, -4.7750, 2.0315)],
        )


def test_muon_rejects_malformed_ns_coefficients():
    """Each custom coefficient group must hold three finite values."""
    with pytest.raises(ValueError, match="exactly three"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            ns_variant="custom",
            ns_steps=1,
            ns_coefficients=[(3.4445, -4.7750)],
        )
    with pytest.raises(ValueError, match="finite"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            ns_variant="custom",
            ns_steps=1,
            ns_coefficients=[(3.4445, float("inf"), 2.0315)],
        )


def test_muon_rejects_invalid_ns_epsilon_and_zero_rms_scale_mode():
    """ns_epsilon must be finite non-negative; zero_rms_scale_mode must be known."""
    with pytest.raises(ValueError, match="ns_epsilon"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], ns_epsilon=-1e-10)
    with pytest.raises(ValueError, match="zero_rms_scale_mode"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], zero_rms_scale_mode="keep")


def test_async_hierarchical_broadcast_waits_between_mesh_dimensions():
    """A relay dimension must wait before forwarding the shared buffer."""
    first_work = MagicMock()
    final_work = MagicMock()
    process_groups = (MagicMock(), MagicMock())

    with patch(
            "hyper_parallel.core.optimizer.optimizer.dist.get_global_rank",
            side_effect=[0, 1],
    ), patch(
            "hyper_parallel.core.optimizer.optimizer.dist.broadcast",
            side_effect=[first_work, final_work],
    ) as broadcast:
        handles = BaseDistributedOptimizer._hierarchical_broadcast_buffer_async(  # pylint: disable=protected-access
            torch.ones(4),
            src_coord=(0, 0),
            replicate_pgs=process_groups,
            local_coord=(0, 0),
        )

    assert broadcast.call_count == 2
    first_work.wait.assert_called_once_with()
    final_work.wait.assert_not_called()
    assert handles == [final_work]


def test_muon_overlap_spreads_local_batches_by_default() -> None:
    """Split five local batches across one shard batch's gather and broadcast windows."""
    local_params = [torch.nn.Parameter(torch.ones(2, cols)) for cols in range(2, 7)]
    for param in local_params:
        param.grad = torch.ones_like(param)
    shard_param = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([shard_param, *local_params], overlap_shard_comm=True)
    shard_group = MagicMock()
    assignment = MagicMock(owned_params=[shard_param], shard_pgs=(shard_group,), is_shard=True,
                           is_replicated=False)
    optimizer._hsdp_assignment_batches = {  # pylint: disable=protected-access
        0: {"batch_groups": [{"sub_batches": [assignment]}], "no_comm": local_params},
    }
    calls = MagicMock()

    def run_shard_collectives(*_args, overlap_work, **_kwargs):
        """Run the callback once during gather and once during broadcast."""
        calls.gather()
        overlap_work()
        calls.broadcast()
        overlap_work()
        calls.apply()

    with patch("hyper_parallel.core.optimizer.muon.dist.get_world_size", return_value=2), \
            patch.object(optimizer, "_shard_pipeline_key", return_value=(torch.device("cpu"), (shard_group,), ())), \
            patch.object(optimizer, "_process_shard_params", side_effect=run_shard_collectives), \
            patch.object(optimizer, "_process_unshard_params", side_effect=lambda *_: calls.local()):
        optimizer.step()

    expected = [call.gather(), call.local(), call.local(), call.broadcast(),
                call.local(), call.local(), call.local(), call.apply()]
    assert calls.mock_calls == expected, f"expected {expected}, got {calls.mock_calls}"


@pytest.mark.parametrize("local_error", [False, True])
def test_muon_async_gather_waits_after_local_work(local_error: bool) -> None:
    """Feature: Run independent Muon work during an asynchronous gather.

    Description: Mock a gather whose output only becomes readable when its work is waited on.
    Expectation: Local work runs before the wait, including when local work raises.
    """
    calls = MagicMock()
    if local_error:
        calls.local_work.side_effect = RuntimeError("local work failed")
    group = MagicMock()
    layout = ParamLayoutSpec(tensor_ndim=2, shard_axes=((0, 0),), replicate_mesh_dims=())
    local = torch.arange(1, 3, dtype=torch.bfloat16).view(1, 2)

    def gather(output, packed, *, group, async_op):
        """Expose gathered data only when the caller waits for the handle."""
        calls.launch(group, async_op)
        calls.wait.side_effect = lambda: output.copy_(packed.repeat(2))
        return calls

    with patch("hyper_parallel.core.optimizer.muon_shard.dist") as dist:
        dist.get_world_size.return_value = 2
        dist.all_gather_into_tensor.side_effect = gather
        if local_error:
            with pytest.raises(RuntimeError, match="local work failed"):
                fused_allgather_dtensor_params([local], [group], layout, while_gathering=calls.local_work)
        else:
            result, = fused_allgather_dtensor_params([local], [group], layout, while_gathering=calls.local_work)
            torch.testing.assert_close(result, local.repeat(2, 1), rtol=0, atol=0)

    expected = [call.launch(group, True), call.local_work(), call.wait()]
    assert calls.mock_calls == expected, f"expected {expected}, got {calls.mock_calls}"


@pytest.mark.parametrize("async_gather", [False, True])
def test_muon_gather_stages_cpu_offload_on_group_device(async_gather: bool) -> None:
    """Feature: Stage CPU-offloaded Muon gathers on the collective device.

    Description: Simulate a collective device distinct from the CPU tensor device.
    Expectation: The gather uses the collective device and returns the full input on CPU.
    """
    layout = ParamLayoutSpec(tensor_ndim=2, shard_axes=((0, 0),), replicate_mesh_dims=())
    group = MagicMock()
    work = MagicMock()
    callback = MagicMock() if async_gather else None
    comm_device = torch.device("meta")

    with FakeTensorMode(), patch.object(muon_shard, "_comm_device_for_group", return_value=comm_device), \
            patch.object(muon_shard, "dist") as dist:
        local = torch.empty((1, 2), dtype=torch.bfloat16, device="cpu")
        dist.get_world_size.return_value = 2
        dist.all_gather_into_tensor.return_value = work

        result, = fused_allgather_dtensor_params([local], [group], layout, while_gathering=callback)

    devices = tuple(tensor.device for tensor in dist.all_gather_into_tensor.call_args.args)
    assert devices == (comm_device, comm_device), f"Expected buffers on {comm_device}, got {devices}"
    assert result.device == local.device, f"Expected NS input on {local.device}, got {result.device}"
    assert result.shape == (2, 2), f"Expected gathered shape (2, 2), got {result.shape}"
    assert work.wait.call_count == int(async_gather), f"Expected {int(async_gather)} waits, got {work.wait.call_count}"


def test_muon_pad_ns_inputs_uses_fallback_only_without_real_inputs() -> None:
    """Feature: Match the communication dtype when a rank has no valid gradient.

    Description: Construct padding for float32 parameters with and without a real NS input.
    Expectation: An explicit fallback controls empty input batches; real inputs take precedence.
    """
    first = torch.nn.Parameter(torch.ones(2, 2))
    second = torch.nn.Parameter(torch.ones(2, 2))
    inputs = build_pad_ns_inputs([first], {}, fallback_dtype=torch.bfloat16)
    torch.testing.assert_close(inputs[0], torch.zeros((2, 2), dtype=torch.bfloat16))

    reference = torch.ones((2, 2), dtype=torch.float64)
    inputs = build_pad_ns_inputs([first, second], {first: reference}, fallback_dtype=torch.bfloat16)
    torch.testing.assert_close(inputs[1], torch.zeros_like(reference))


@pytest.mark.parametrize("param_dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_muon_serial_gather_matches_bf16_payload_without_gradients(param_dtype: torch.dtype) -> None:
    """Feature: Stable Muon communication payloads for ranks without gradients.

    Description: Pack serial shard gathers with and without a real BF16 NS input.
    Expectation: Both payloads have the same dtype and padding, independent of parameter dtype.
    """
    parameter = torch.nn.Parameter(torch.ones(2, 2, dtype=param_dtype))
    optimizer = Muon([parameter])
    process_group = MagicMock()
    records = [ParamRecord(0, parameter)]
    assignment = HSDPGroupAssignment(
        owned_records=records,
        all_records=records,
        owner_by_index={0: ()},
        replicate_group_ranks=(),
        replicate_sizes=(),
        shard_pgs=(process_group,),
        layout_spec=ParamLayoutSpec(2, ((0, 0),), ()),
        is_shard=True,
    )
    payloads = []

    def gather(output: torch.Tensor, packed: torch.Tensor, *, group: object) -> None:
        """Record the real packed payload and simulate two identical shards."""
        assert group is process_group, f"Expected group {process_group}, got {group}"
        payloads.append(packed.clone())
        output.copy_(packed.repeat(2))

    with patch("hyper_parallel.core.optimizer.muon.dist") as muon_dist, \
            patch.object(muon_shard, "dist") as shard_dist, \
            patch.object(optimizer, "_compute_shard_updates", return_value={}):
        muon_dist.get_world_size.return_value = shard_dist.get_world_size.return_value = 2
        muon_dist.get_rank.return_value = 0
        shard_dist.all_gather_into_tensor.side_effect = gather
        for ns_inputs in ({parameter: torch.ones(2, 2, dtype=torch.bfloat16)}, {}):
            optimizer._gather_and_compute_shard_updates(
                [parameter], ns_inputs, assignment, {0: (0,)}, optimizer.param_groups[0], {},
            )

    assert len(payloads) == 2, f"Expected two collective payloads, got {len(payloads)}"
    assert payloads[0].dtype == torch.bfloat16, f"Expected BF16 NS payload, got {payloads[0].dtype}"
    torch.testing.assert_close(payloads[1], torch.zeros_like(payloads[0]), rtol=0, atol=0)


def test_muon_gather_reuses_owner_slot_with_column_shards() -> None:
    """Feature: Reusable pipeline storage for owner NS inputs.

    Description: Gather column shards with padding and unpack only the owner's matrix into reusable storage.
    Expectation: Reused storage contains the next gather and never aliases the raw gather buffer.
    """
    layout = ParamLayoutSpec(tensor_ndim=2, shard_axes=((0, 1),), replicate_mesh_dims=())
    group = MagicMock()
    local = torch.arange(6, dtype=torch.bfloat16).view(3, 2)
    gather_buffers, owner_buffers = {}, {}

    def gather(output, packed, *, group):  # pylint: disable=unused-argument
        """Return a copy of the local shard for each rank."""
        output.copy_(packed.repeat(2))

    with patch("hyper_parallel.core.optimizer.muon_shard.dist") as dist:
        dist.get_world_size.return_value = 2
        dist.all_gather_into_tensor.side_effect = gather
        first, skipped = fused_allgather_dtensor_params(
            [local, local], [group], layout,
            buffer_cache=gather_buffers, keep_indices={0}, owner_buffer_cache=owner_buffers,
        )
        torch.testing.assert_close(first, local.repeat(1, 2), rtol=0, atol=0)
        assert skipped is None, f"Unowned input should be empty, got {skipped}"
        second, = fused_allgather_dtensor_params(
            [local + 1], [group], layout,
            buffer_cache=gather_buffers, keep_indices={0}, owner_buffer_cache=owner_buffers,
        )

    torch.testing.assert_close(second, (local + 1).repeat(1, 2), rtol=0, atol=0)
    assert first.data_ptr() == second.data_ptr(), f"Owner buffer was replaced: {first.data_ptr()}, {second.data_ptr()}"
    assert all(tmp.data_ptr() != second.data_ptr() for tmp in gather_buffers.values()), (
        f"Owner buffer {second.data_ptr()} aliases a raw gather buffer"
    )


@pytest.mark.parametrize("mode", ["legacy", "vanilla"])
@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("momentum", [0.0, 0.95, (0.7, 0.9)])
def test_muon_momentum_matches_multistep_scalar_reference(
        mode: str, nesterov: bool, momentum: Union[float, Tuple[float, float]],
) -> None:
    """Feature: Selectable Muon momentum formulas.

    Description: Compare both modes and Nesterov settings with multistep scalar recurrences.
    Expectation: BF16 updates and persistent momentum buffers match the reference.
    """
    parameter = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float64))
    optimizer = Muon([parameter], momentum=momentum, momentum_mode=mode, nesterov=nesterov)
    update_beta, buffer_beta = momentum if isinstance(momentum, tuple) else (momentum, momentum)
    reference_buffer = [0.0] * 4
    gradients = [[1.0, -2.0, 0.5, 3.0], [-0.5, 1.0, -4.0, 0.25], [2.0, 0.0, 1.0, -1.0]]

    for gradient in gradients:
        parameter.grad = torch.tensor(gradient, dtype=torch.float64).view(2, 2)
        expected_update = []
        next_buffer = []
        for grad, old_buffer in zip(gradient, reference_buffer):
            if mode == "legacy":
                candidate = grad + update_beta * old_buffer
                update = grad + update_beta * candidate if nesterov else candidate
                buffer = grad + buffer_beta * old_buffer
            else:
                candidate = (1 - update_beta) * grad + update_beta * old_buffer
                update = (1 - update_beta) * grad + update_beta * candidate if nesterov else candidate
                buffer = (1 - buffer_beta) * grad + buffer_beta * old_buffer
            expected_update.append(update)
            next_buffer.append(buffer)

        actual = optimizer._update_muon_momentum(  # pylint: disable=protected-access
            optimizer.param_groups[0], [parameter])
        expected = torch.tensor(expected_update, dtype=torch.float64).view(2, 2).to(torch.bfloat16)
        torch.testing.assert_close(actual[parameter], expected, rtol=0, atol=0)
        torch.testing.assert_close(
            optimizer.state[parameter]["momentum_buffer"],
            torch.tensor(next_buffer, dtype=torch.float64).view(2, 2), rtol=1e-14, atol=1e-14,
        )
        reference_buffer = next_buffer


@pytest.mark.parametrize("dtypes", [
    (torch.bfloat16, torch.float32),
    (torch.float32, torch.bfloat16),
])
@pytest.mark.parametrize("mode", ["legacy", "vanilla"])
def test_muon_mixed_dtype_momentum_returns_per_tensor_bfloat16_inputs(
        dtypes: Tuple[torch.dtype, torch.dtype], mode: str,
) -> None:
    """Feature: Mixed-dtype Muon momentum preparation.

    Description: Compute one momentum update for BF16 and FP32 parameters in both orders.
    Expectation: Every Newton-Schulz input is BF16 regardless of parameter order.
    """
    parameters = [
        torch.nn.Parameter(torch.zeros(2, 2, dtype=dtype))
        for dtype in dtypes
    ]
    optimizer = Muon(parameters, momentum=0.95, nesterov=True, momentum_mode=mode)
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)

    with patch.object(torch, "_foreach_add", wraps=torch._foreach_add) as foreach_add, \
            patch.object(torch, "_foreach_lerp", wraps=torch._foreach_lerp) as foreach_lerp:
        updates = optimizer._update_muon_momentum(  # pylint: disable=protected-access
            optimizer.param_groups[0], parameters,
        )

    actual_dtypes = tuple(updates[parameter].dtype for parameter in parameters)
    expected_dtypes = (torch.bfloat16, torch.bfloat16)
    assert actual_dtypes == expected_dtypes, (
        f"Muon NS input dtype mismatch: expected={expected_dtypes}, actual={actual_dtypes}, "
        f"parameter_dtypes={dtypes}"
    )
    foreach_calls = foreach_add.call_args_list + foreach_lerp.call_args_list
    actual_foreach_dtypes = [
        tuple(tensor.dtype for tensor in call.args[0])
        for call in foreach_calls
    ]
    expected_foreach_dtypes = [(dtypes[0],), (dtypes[1],)]
    assert actual_foreach_dtypes == expected_foreach_dtypes, (
        f"Muon foreach dtype regions mismatch: expected={expected_foreach_dtypes}, "
        f"actual={actual_foreach_dtypes}"
    )


def test_muon_default_step_matches_explicit_legacy() -> None:
    """Feature: Backward-compatible Muon momentum defaults.

    Description: Run the default and explicit legacy optimizers with identical gradients.
    Expectation: Parameter trajectories remain identical across multiple steps.
    """
    first = torch.nn.Parameter(torch.eye(2))
    second = torch.nn.Parameter(torch.eye(2))
    default = Muon([first])
    legacy = Muon([second], momentum_mode="legacy")

    for step in range(3):
        gradient = torch.tensor([[1.0 + step, -0.5], [0.25, 2.0 - step]])
        first.grad = gradient.clone()
        second.grad = gradient.clone()
        default.step()
        legacy.step()
        torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["unknown", None, 1])
def test_muon_rejects_invalid_momentum_mode(mode: object) -> None:
    """Feature: Muon momentum configuration validation.

    Description: Construct Muon with unsupported momentum mode values.
    Expectation: Invalid modes raise a descriptive ValueError.
    """
    with pytest.raises(ValueError, match="momentum_mode"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], momentum_mode=mode)


def test_muon_rejects_invalid_stored_momentum_mode() -> None:
    """Feature: Muon momentum runtime validation.

    Description: Attempt a step after the stored momentum mode has become invalid.
    Expectation: The optimizer rejects the invalid mode instead of updating the parameter.
    """
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([parameter])
    optimizer._update_muon_momentum_mode = "unknown"  # pylint: disable=protected-access
    parameter.grad = torch.ones_like(parameter)

    with pytest.raises(ValueError, match="momentum_mode"):
        optimizer.step()
    torch.testing.assert_close(parameter, torch.ones_like(parameter), rtol=0, atol=0)


@pytest.mark.parametrize("fsdp_rank", [0, 20])
@pytest.mark.parametrize("fake", [False, True])
def test_muon_metadata_handles_empty_fsdp_shards_before_tp(fsdp_rank, fake):
    """FSDP gathers only TP-local rows, including ranks with empty shards."""
    install_optimizer_patches()
    layout = Layout((64, 2), ("fsdp", "tp"), init_backend=False)
    layout.set_placements((StridedShard(0, split_factor=2, uneven_shard=True), Shard(0)))
    layout.placement_to_tensor_map(2)
    mesh = MagicMock()
    mesh.get_coordinate.return_value = (fsdp_rank, 0)
    mesh.size.side_effect = lambda dim: (64, 2)[dim]
    spec = ParamLayoutSpec(tensor_ndim=2, shard_axes=((0, 0), (1, 0)), replicate_mesh_dims=())
    groups = (MagicMock(), MagicMock())
    with FakeTensorMode() if fake else nullcontext():
        local = torch.empty((1 if fsdp_rank < 16 else 0, 4))
        parameter = MagicMock(data=local, shape=(32, 4))
        parameter.layout = layout
        parameter.device_mesh = mesh
        parameter._global_shape = (32, 4)
        group = HSDPCommGroup(comm_key=None, layout_spec=spec, shard_pgs=groups,
                              records=[ParamRecord(index=0, param=parameter)])
        with patch("hyper_parallel.core.optimizer.muon_shard.dist.get_world_size", side_effect=[64, 2]), \
                patch("hyper_parallel.core.optimizer.muon_shard.dist.get_rank", side_effect=[fsdp_rank, 0]):
            meta = muon_shard.build_param_shard_metadata_for_group(group)[parameter]
        assert meta.stage_metas[0].split_sizes == (1,) * 16 + (0,) * 48
        assert meta.stage_metas[1].split_sizes == (16, 16)
        local_update = chunk_update_by_layout(torch.empty(32, 4), parameter, spec, meta)
        assert local_update.shape == local.shape


@pytest.mark.parametrize("fake", [False, True])
def test_muon_reshape_uses_untyped_storage_identity(fake):
    """Views share storage while clones remain distinguishable under FakeTensor."""
    optimizer = object.__new__(Muon)
    with FakeTensorMode() if fake else nullcontext():
        parameter = torch.nn.Parameter(torch.empty(4, 4))
        parameter.model_name = "weight"
        reshape_input = torch.empty(4, 4)

        optimizer.reshape_fn = lambda _, value: [value[:2]]
        working, reshaped = optimizer._reshape_ns_input(parameter, reshape_input)
        assert reshaped[0].untyped_storage() is working.untyped_storage()

        optimizer.reshape_fn = lambda _, value: [value.clone()]
        with pytest.raises(ValueError, match="share storage"):
            optimizer._reshape_ns_input(parameter, reshape_input)


def test_fake_subgroup_creation_uses_local_rank_membership():
    """Fake process groups create only the subgroup owned by this virtual rank."""
    install_optimizer_patches()
    optimizer = object.__new__(BaseDistributedOptimizer)
    optimizer._split_sub_pg_cache = {}
    parent_group = MagicMock()
    subgroup = MagicMock()
    with patch(
            "hyper_parallel.core.optimizer.optimizer.dist.get_process_group_ranks",
            return_value=[0, 1, 2, 3],
    ), patch(
            "hyper_parallel.core.optimizer.optimizer.dist.get_backend",
            return_value="fake",
    ), patch(
            "hyper_parallel.core.optimizer.optimizer.dist.get_rank",
            return_value=1,
    ), patch(
            "hyper_parallel.core.optimizer.optimizer.dist.new_group",
            return_value=subgroup,
    ) as new_group, patch(
            "hyper_parallel.core.optimizer.optimizer.dist.all_gather_into_tensor",
    ) as all_gather:
        result = optimizer._get_or_create_sub_pg(parent_group, 2)

    assert result is subgroup
    new_group.assert_called_once_with(ranks=[0, 1], use_local_synchronization=True)
    all_gather.assert_not_called()


@pytest.mark.parametrize("value", [1, "true", None])
def test_muon_overlap_requires_boolean(value):
    """Feature: Muon communication overlap.

        Description: Reject ambiguous runtime switches before building communication groups.
        Expectation: Updates and stream or collective boundaries satisfy the asserted contract.
    """
    with pytest.raises(ValueError, match="allgather_overlap must be a bool"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], allgather_overlap=value)


def test_muon_overlap_factory_and_cpu_fallback():
    """Feature: Muon communication overlap.

        Description: YAML-prefixed options reach Muon while CPU updates retain their trajectory.
        Expectation: Updates and stream or collective boundaries satisfy the asserted contract.
    """
    models = [torch.nn.Linear(4, 4, bias=False) for _ in range(2)]
    models[1].load_state_dict(models[0].state_dict())
    optimizers = [
        get_hyper_optimizer(model, list(model.parameters()), [], muon_kwargs={"muon_allgather_overlap": enabled})
        for model, enabled in zip(models, (False, True))
    ]
    assert optimizers[1].optimizer.allgather_overlap is True
    assert optimizers[0].optimizer.allgather_overlap is False
    for step in range(3):
        for model, optimizer in zip(models, optimizers):
            model.weight.grad = torch.arange(16, dtype=torch.float32).view(4, 4) + step
            assert optimizer.optimizer._allgather_overlap_device([model.weight], {}) is None
            optimizer.step()
        torch.testing.assert_close(models[0].weight, models[1].weight, rtol=0, atol=0)


@pytest.mark.parametrize("device_available, shard_size", [(True, 2), (False, 2), (True, 1)])
def test_muon_overlap_spans_serial_memory_batches(device_available, shard_size):
    """Feature: Muon communication overlap.

        Description: Keep one pipeline per assignment while serial fallbacks retain memory batches.
        Expectation: Updates and stream or collective boundaries satisfy the asserted contract.
    """
    optimizer = object.__new__(Muon)
    optimizer._shard_compute_coord = {0: {}}
    params = [torch.nn.Parameter(torch.ones(4, 4)) for _ in range(6)]
    assignment = SimpleNamespace(owned_params=params)
    ns_inputs = {param: torch.ones_like(param) for param in params}
    batches = [params[index:index + 2] for index in range(0, len(params), 2)]
    group = _plain_ns_group()
    device_handle = MagicMock() if device_available else None
    buffer_cache = {}

    with patch.object(optimizer, "_get_shard_info", return_value=((shard_size,), (0,), (), shard_size)), \
            patch.object(optimizer, "_allgather_overlap_device", return_value=device_handle), \
            patch.object(optimizer, "_split_into_memory_safe_batches", return_value=batches) as split, \
            patch.object(optimizer, "_process_shard_params_pipeline") as pipeline, \
            patch.object(optimizer, "_gather_and_compute_shard_updates", return_value=({}, {})) as serial, \
            patch.object(optimizer, "_fused_broadcast_and_apply") as broadcast:
        optimizer._process_shard_params(group, ns_inputs, [assignment], 0, buffer_cache)

    if device_available and shard_size > 1:
        pipeline.assert_called_once_with(params, ns_inputs, assignment, {}, group, device_handle)
        split.assert_not_called()
        serial.assert_not_called()
        broadcast.assert_not_called()
    else:
        pipeline.assert_not_called()
        split.assert_called_once_with(params, shard_size=shard_size, min_batch_size=shard_size)
        assert serial.call_args_list == [
            call(batch, ns_inputs, assignment, {}, group, buffer_cache, None) for batch in batches
        ], f"expected serial batches={batches}, got={serial.call_args_list}"
        assert broadcast.call_args_list == [
            call(batch, {}, {}, group, assignment, None) for batch in batches
        ], f"expected broadcast batches={batches}, got={broadcast.call_args_list}"


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_muon_overlap_rounds_and_stream_dependencies(rank):
    """Feature: Muon communication overlap.

        Description: Uneven owner queues and idle ranks use identical collective schedules.
        Expectation: Updates and stream or collective boundaries satisfy the asserted contract.
    """
    optimizer = object.__new__(Muon)
    optimizer._allgather_comm_streams = {}
    params = [torch.nn.Parameter(torch.ones(2, 2)) for _ in range(5)]
    positions = {param: index for index, param in enumerate(params)}
    owners = {0: (0,), 1: (0,), 2: (1,), 3: (0,), 4: (1,)}
    assignment = SimpleNamespace(owned_records=[ParamRecord(index, param) for index, param in enumerate(params)])
    handle = MagicMock()
    handle.stream.side_effect = lambda _: nullcontext()
    events = [MagicMock() for _ in range(6)]
    handle.Event.side_effect = events
    phases = []
    caches = []

    def gather(round_params: list, ns_inputs: dict, assign: Any, coords: dict, buffer_cache: dict) -> tuple:
        """Return gathered test matrices and their compute-owner coordinates."""
        del ns_inputs, assign
        indices = [positions[param] for param in round_params]
        phases.append(("gather", indices))
        caches.append(buffer_cache)
        outputs = {param: torch.ones(2, 2) for param in round_params if owners[positions[param]] == (rank,)}
        return outputs, {param: coords[positions[param]] for param in round_params}

    def compute(inputs: dict, group: dict, assign: Any) -> dict:
        """Clone owned inputs while recording the NS execution order."""
        del group, assign
        phases.append(("compute", [positions[param] for param in inputs]))
        return {param: tensor.clone() for param, tensor in inputs.items()}

    def scatter(round_params: list, updates: dict, coords: dict, group: dict, assign: Any) -> None:
        """Check that only the compute owner scatters its updates."""
        del coords, group, assign
        phases.append(("alltoall", [positions[param] for param in round_params]))
        expected = [param for param in round_params if owners[positions[param]] == (rank,)]
        assert list(updates) == expected, f"expected={expected}, got={list(updates)}"

    with patch.object(optimizer, "_get_shard_info", return_value=((3,), (rank,), (None,), 3)), \
            patch.object(optimizer, "_gather_shard_inputs", side_effect=gather), \
            patch.object(optimizer, "_compute_shard_updates", side_effect=compute), \
            patch.object(optimizer, "_fused_alltoall_and_apply", side_effect=scatter), \
            patch.object(torch.Tensor, "record_stream"):
        optimizer._process_shard_params_pipeline(params, {params[0]: torch.ones(2, 2)}, assignment, owners, {}, handle)

    expected_phases = [
        ("gather", [0, 2]),
        ("compute", [index for index in (0, 2) if owners[index] == (rank,)]),
        ("gather", [1, 4]),
        ("compute", [index for index in (1, 4) if owners[index] == (rank,)]),
        ("gather", [3]), ("alltoall", [0, 2]),
        ("compute", [3] if rank == 0 else []),
        ("alltoall", [1, 4]), ("alltoall", [3]),
    ]
    assert phases == expected_phases, f"expected={expected_phases}, got={phases}"
    assert all(cache is caches[0] for cache in caches), f"expected one cache, got={caches}"
    assert handle.Event.call_count == 6, f"expected=6, got={handle.Event.call_count}"
    compute_waits = handle.current_stream.return_value.wait_event.call_args_list
    comm_waits = handle.Stream.return_value.wait_event.call_args_list
    assert compute_waits == [call(events[index]) for index in (0, 2, 4)], (
        f"expected gather events at indices=(0, 2, 4), got={compute_waits}"
    )
    assert comm_waits == [call(events[index]) for index in (1, 3, 5)], (
        f"expected NS events at indices=(1, 3, 5), got={comm_waits}"
    )
    for index, event in enumerate(events):
        stream = handle.current_stream.return_value if index % 2 else handle.Stream.return_value
        event.record.assert_called_once_with(stream)
    handle.Stream.return_value.wait_stream.assert_called_once_with(handle.current_stream.return_value)
    handle.current_stream.return_value.wait_stream.assert_called_once_with(handle.Stream.return_value)


def test_muon_overlap_failure_joins_communication_stream():
    """Feature: Muon communication overlap.

        Description: A failed NS callback cannot leave prefetched communication racing the caller.
        Expectation: Updates and stream or collective boundaries satisfy the asserted contract.
    """
    optimizer = object.__new__(Muon)
    optimizer._allgather_comm_streams = {}
    param = torch.nn.Parameter(torch.ones(2, 2))
    assignment = SimpleNamespace(owned_records=[ParamRecord(0, param)])
    handle = MagicMock()
    handle.stream.side_effect = lambda _: nullcontext()
    with patch.object(optimizer, "_get_shard_info", return_value=((2,), (0,), (None,), 2)), \
            patch.object(optimizer, "_gather_shard_inputs", return_value=({param: torch.ones(2, 2)}, {})), \
            patch.object(optimizer, "_compute_shard_updates", side_effect=RuntimeError("NS failed")), \
            patch.object(torch.Tensor, "record_stream"), pytest.raises(RuntimeError, match="NS failed"):
        optimizer._process_shard_params_pipeline([param], {}, assignment, {0: (0,)}, {}, handle)
    handle.current_stream.return_value.wait_stream.assert_called_once_with(handle.Stream.return_value)


def test_muon_assignment_pipeline_matches_serial_updates_and_callback_boundaries():
    """Feature: Muon communication overlap.

        Description: Local NS runs first while shard assignments share the pipeline and preserve updates.
        Expectation: Updates and stream or collective boundaries satisfy the asserted contract.
    """
    torch.manual_seed(41)
    initial = [torch.randn(4, 4) for _ in range(5)]
    models = [[torch.nn.Parameter(value.clone()) for value in initial] for _ in range(2)]
    events = [[], []]
    optimizers = []
    assignments_by_optimizer = []
    for model, log in zip(models, events):
        positions = {id(param): index for index, param in enumerate(model)}
        for index, param in enumerate(model):
            param.model_name = str(index)

        def callback(param: torch.nn.Parameter, local: torch.Tensor, context: Any, log: list = log) -> None:
            """Record callback order and modify the local parameter."""
            del context
            log.append(("callback", param.model_name))
            local.add_(1e-5)

        optimizer = Muon(model, lr=0.01, ns_steps=1, weight_decay=0.1, post_update_fn=callback)
        assignments = [
            SimpleNamespace(owned_params=params, owned_records=[ParamRecord(positions[id(p)], p) for p in params],
                            is_shard=is_shard)
            for params, is_shard in [([model[2], model[3]], False), ([model[0]], True), ([model[1]], True), ([], False)]
        ]
        optimizer._hsdp_assignment_batches = {0: {
            "no_comm": [model[4]], "batch_groups": [{"sub_batches": assignments}],
        }}
        optimizer._shard_compute_coord = {0: {0: (0,), 1: (0,)}}
        optimizers.append(optimizer)
        assignments_by_optimizer.append(assignments)

    for step in range(3):
        gradients = [torch.randn_like(value) for value in initial]
        for enabled, (model, optimizer, log, assignments) in enumerate(zip(
                models, optimizers, events, assignments_by_optimizer)):
            log.clear()
            for param, gradient in zip(model, gradients):
                param.grad = gradient.clone()
            handle = MagicMock()
            handle.stream.side_effect = lambda _: nullcontext()
            handle.current_stream.return_value.wait_stream.side_effect = lambda _: log.append(("join",))
            broadcaster = MagicMock()
            broadcaster.flush_group.side_effect = lambda assign: log.append(("replica", id(assign)))

            def gather(params: list, ns_inputs: dict, assign: Any, coords: dict, cache: dict,
                       fallback_dtype: Any = None, overlap_work: Any = None) -> tuple:
                """Return gathered test matrices and their compute-owner coordinates."""
                del assign, coords, cache
                log.append(("gather", params[0].model_name))
                return {p: ns_inputs[p].clone() for p in params}, {p: (0,) for p in params}

            def apply(params: list, updates: dict, coords: dict, group: dict, assign: Any,
                      overlap_work: Any = None) -> None:
                """Apply test updates and record the communication boundary."""
                del coords, assign
                log.append(("broadcast", params[0].model_name))
                for param in params:
                    param.mul_(1 - group["lr"] * group["weight_decay"])
                    param.add_(updates[param], alpha=-group["lr"])

            local_compute = optimizer._process_unshard_params

            def run_local(group: dict, inputs: dict) -> None:
                """Record local NS work before invoking the original implementation."""
                log.append(("local", tuple(p.model_name for p in inputs)))
                local_compute(group, inputs)

            with patch.object(optimizer, "_overlap_step_device", return_value=handle if enabled else None), \
                    patch.object(optimizer, "_get_shard_info", return_value=((2,), (0,), (), 2)), \
                    patch.object(optimizer, "_gather_shard_inputs", side_effect=gather), \
                    patch.object(optimizer, "_fused_broadcast_and_apply", side_effect=apply), \
                    patch.object(optimizer, "_fused_alltoall_and_apply", side_effect=apply), \
                    patch.object(optimizer, "_process_unshard_params", side_effect=run_local), \
                    patch("hyper_parallel.core.optimizer.muon.AsyncReplicateBroadcaster", return_value=broadcaster), \
                    patch.object(torch.Tensor, "record_stream"):
                optimizer.step()

            assert [event for event in log if event[0] == "callback"] == [
                ("callback", name) for name in ["4", "2", "3", "0", "1"]
            ], f"unexpected callback order at step={step}: {log}"
            assert [event for event in log if event[0] == "replica"] == [
                ("replica", id(assignment)) for assignment in assignments
            ], f"unexpected replica order at step={step}: {log}"
            if enabled:
                assert log.index(("local", ("4",))) < log.index(("gather", "0")), f"local NS not first: {log}"
                assert log.index(("local", ("2", "3"))) < log.index(("gather", "0")), (
                    f"local expert NS not first: {log}"
                )
                assert log.index(("gather", "1")) < log.index(("broadcast", "0")), f"pipeline drained: {log}"
                assert log.index(("join",)) < log.index(("callback", "4")), f"callback precedes writes: {log}"
            broadcaster.wait_all.assert_called_once()

        for left, right in zip(*models):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
            torch.testing.assert_close(
                optimizers[0].state[left]["momentum_buffer"], optimizers[1].state[right]["momentum_buffer"],
                rtol=0, atol=0,
            )


def test_muon_assignment_pipeline_prefetch_failure_joins_communication_stream():
    """Feature: Muon communication overlap.

        Description: A failing next-assignment preparation must join already issued communication.
        Expectation: Updates and stream or collective boundaries satisfy the asserted contract.
    """
    optimizer = object.__new__(Muon)
    optimizer._allgather_comm_streams = {}
    shard_param = torch.nn.Parameter(torch.ones(2, 2))
    next_param = torch.nn.Parameter(torch.ones(2, 2))
    assignment = SimpleNamespace(owned_params=[shard_param])
    shard_task = _MuonPipelineTask({}, [shard_param], assignment, {})
    next_assignment = SimpleNamespace(owned_params=[next_param])
    next_task = _MuonPipelineTask({}, [next_param], next_assignment, {})
    handle = MagicMock()
    handle.stream.side_effect = lambda _: nullcontext()
    with patch.object(optimizer, "_gather_shard_inputs", return_value=({shard_param: torch.ones(2, 2)}, {})), \
            patch.object(optimizer, "_update_muon_momentum", side_effect=RuntimeError("momentum failed")), \
            patch.object(torch.Tensor, "record_stream"), pytest.raises(RuntimeError, match="momentum failed"):
        optimizer._run_muon_pipeline(
            [shard_task, next_task], handle, {shard_task.key: ({shard_param: torch.ones(2, 2)}, None)},
        )
    handle.current_stream.return_value.wait_stream.assert_called_once_with(handle.Stream.return_value)


@pytest.mark.parametrize("rank", [0, 1, 2])
@pytest.mark.parametrize("tensor_dim,split_sizes", [(0, (2, 2, 1)), (1, (1, 1, 1)), (0, (1, 0, 0))])
def test_muon_alltoall_update_stage_scatter_and_wait(rank, tensor_dim, split_sizes):
    """Feature: Muon communication overlap.

        Description: Scatter exact shards from multiple owners, including idle and empty ranks.
        Expectation: Updates and stream or collective boundaries satisfy the asserted contract.
    """
    optimizer = object.__new__(Muon)
    shape = (sum(split_sizes), 3) if tensor_dim == 0 else (5, sum(split_sizes))
    params = [torch.nn.Parameter(torch.zeros(shape)) for _ in range(3)]
    coords = {param: (owner,) for param, owner in zip(params, [1, 0, 1])}
    full_updates = {
        param: (torch.arange(param.numel()).view(shape) + index * 20).to(torch.bfloat16)
        for index, param in enumerate(params)
    }
    rank_shapes = tuple(
        (size, shape[1]) if tensor_dim == 0 else (shape[0], size) for size in split_sizes
    )
    stage = SimpleNamespace(tensor_dim=tensor_dim, split_sizes=split_sizes, rank_shapes=rank_shapes)
    optimizer._param_shard_metadata = {param: SimpleNamespace(stage_metas=(stage,)) for param in params}

    def shard(param: torch.nn.Parameter, destination: int) -> torch.Tensor:
        """Return the exact update slice owned by a destination rank."""
        return full_updates[param].narrow(
            tensor_dim, sum(split_sizes[:destination]), split_sizes[destination],
        ).contiguous()

    owned = [param for param in params if coords[param] == (rank,)]
    expected_packed = torch.cat([shard(param, dest).flatten() for dest in range(3) for param in owned]) \
        if owned else torch.empty(0, dtype=torch.bfloat16)
    source_params = [[param for param in params if coords[param] == (source,)] for source in range(3)]

    def exchange(received: torch.Tensor, packed: torch.Tensor, output_split_sizes: list,
                 input_split_sizes: list, group: Any, async_op: bool) -> MagicMock:
        """Populate receive shards only after the asynchronous work is waited on."""
        assert group is sentinel_group and async_op, "expected async exchange on the assignment group"
        torch.testing.assert_close(packed, expected_packed, rtol=0, atol=0)
        assert input_split_sizes == [sum(shard(param, dest).numel() for param in owned) for dest in range(3)]
        assert output_split_sizes == [sum(shard(param, rank).numel() for param in entries)
                                     for entries in source_params]
        work = MagicMock()
        # Delay writes until wait(): reading an unwaited output must fail parity.
        received.fill_(float("nan"))
        work.wait.side_effect = lambda: received.copy_(torch.cat([
            shard(param, rank).flatten() for entries in source_params for param in entries
        ]))
        return work

    sentinel_group = object()
    with patch("hyper_parallel.core.optimizer.muon.dist.all_to_all_single", side_effect=exchange) as alltoall, \
            patch("hyper_parallel.core.optimizer.muon.dist.broadcast") as broadcast:
        actual = optimizer._alltoall_update_stage(
            params, {param: full_updates[param] for param in owned}, coords, 0, rank, 3, sentinel_group,
        )
    alltoall.assert_called_once()
    broadcast.assert_not_called()
    for param in params:
        torch.testing.assert_close(actual[param], shard(param, rank), rtol=0, atol=0)
