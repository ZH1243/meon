"""Collective, rank-local API for the Hopper MoE pipeline."""

import math
import threading
from contextlib import AbstractContextManager, nullcontext
from functools import wraps

import rdma_proxy_worker as worker
from .config import resolve_config
from .control import TrainingControl


_DEFAULT_SAVE = object()


def _version(tensor):
    # Inference tensors can still be supplied under the ordinary no-mutation contract.
    return None if tensor.is_inference() else tensor._version


def _aligned_contiguous(tensor):
    dense = tensor.detach().contiguous()
    # A contiguous slice may begin inside an allocation at a non-TMA-aligned offset.
    return dense.clone() if dense.data_ptr() % 16 else dense


def _byte_span(tensor):
    """Bound all referenced bytes, including holes in a strided input view."""
    start = tensor.data_ptr()
    extent = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    return start, start + extent * tensor.element_size()


class _InputStaging(AbstractContextManager):
    """Drain writes issued during admission and retain any deferred forward input."""

    def __init__(self, control, direction):
        self.control = control
        self.direction = direction
        self.stream = self.done = None
        self.deferred_input = None
        self.backward_rows = None
        self.activation = None

    def enqueue_forward(self, stream, metadata, x, expert_ids, scores):
        self.stream = stream
        if getattr(metadata, "overlap_forward_input_copy", False):
            # Admission still drains the route inputs and any upstream producer
            # of X. Only a successful call can issue the large copy at submit.
            self.deferred_input = x
        else:
            metadata.staging.source.copy_(x)
        metadata.r.copy_(expert_ids)
        metadata.session.weights[0].copy_(scores)
        self.done = stream.record_event()

    def enqueue_backward(self, torch, metadata, grad, ctx, operation):
        # Admission joined the previous users of the send buffer and our own
        # receive slice. The saved x3 is independent of native route restoration.
        with self.control.scope("meon/backward/stage_inputs"), torch.inference_mode():
            self.stream = torch.cuda.current_stream(grad.device)
            local = ctx._saved.local_x3
            metadata.staging.source.copy_(grad)
            torch.index_select(metadata.staging.source, 0, local, out=metadata.staging.destination[:len(local)])
            self.done = self.stream.record_event()
        # Overlap staging with receiver setup and the vote. Only a successful
        # preparation needs resolution, but even a failed one must drain staging.
        pending = self.control.submit_activation(ctx._saved)
        try:
            self.backward_rows = self.control.prepare_backward(ctx._generation, operation)
            self.activation = pending.result()
        except BaseException:
            # A failed receiver setup must also retire the binding before a
            # retry or teardown can reuse its scratch and saved operands.
            pending.exception()
            raise
        rows, _ = self.activation
        if rows != self.backward_rows:
            raise RuntimeError(f"backward descriptor count mismatch: QuACK={rows}, proxy={self.backward_rows}")

    def __exit__(self, *exc):
        if self.stream is None:
            return  # Validation failed before any registered input was written.
        if self.done is None:
            # A copy or event record failed after a partial submission.
            self.stream.synchronize()
            return
        # Join these writes even on rejection, peer close or a broken vote.
        # An overlapped forward fences its separate X copy before installation.
        try:
            with self.control.scope(f"meon/{self.direction}/wait_input_staging"):
                self.done.synchronize()
        except BaseException:
            # An interrupted wait must not race teardown with pending writes.
            self.stream.synchronize()
            raise


def _accept_saved_forward_aliases(init):
    @wraps(init)
    def initialize(*args, **kwargs):
        for old, new in (("num_moe_layers", "reserve_saved_forward_slots"),
                         ("saved_row_capacity_factor", "saved_for_backward_slot_capacity_factor")):
            if old in kwargs:
                if new in kwargs:
                    raise TypeError(f"pass only one of {new} and {old}")
                kwargs[new] = kwargs.pop(old)
        return init(*args, **kwargs)
    return initialize


class ForwardContext:
    """One live routing generation. Pass it back to the session that produced it."""

    def __init__(self, proxy, generation, saved, weights):
        self._proxy = proxy
        self._generation = generation
        self._saved = saved
        self._weights = tuple((w, _version(w)) for w in weights)

    @property
    def saved_h(self):
        """Take an owned copy of the live packed SwiGLU preactivation before backward."""
        with self._proxy._lock:
            if self._saved is None or self._proxy._retiring_context is self:
                raise RuntimeError("this forward context has retired")
            with self._proxy._torch.inference_mode(False), self._proxy._torch.no_grad():
                result = self._saved.h.clone()
                self._proxy._torch.cuda.current_stream(result.device).synchronize()
                return result

    def _retire(self):
        slot = getattr(self._saved, "slot", None)
        if slot is not None:
            slot.in_use = False
        self._saved = self._weights = None


class Proxy:
    """One collective transport session with individually consumable forward contexts."""

    close_request = object()

    @_accept_saved_forward_aliases
    def __init__(self, torch, device, warmup_weights, *, enable_backward=True, caller_allocated_outputs=False,
                 persistent=False, fixed_order=False, epoch_receivers=False, statistics_mode=None, statistics_capacity=1024,
                 check_router_inputs=True,
                 reserve_saved_forward_slots=0, saved_for_backward_slot_capacity_factor=1.5):
        self._torch = torch
        self.device = torch.device("cuda", device)
        self._warmup_weights = warmup_weights
        self._enable_backward = enable_backward
        self._caller_allocated_outputs = caller_allocated_outputs
        self._persistent = persistent
        self._fixed_order = fixed_order
        self._epoch_receivers = epoch_receivers
        self._statistics_mode = statistics_mode or ("disabled" if persistent else "full")
        self._statistics_capacity = statistics_capacity
        self._legacy_statistics = not persistent and statistics_mode is None
        self._check_router_inputs = check_router_inputs
        self._reserve_saved_forward_slots = reserve_saved_forward_slots
        self._saved_for_backward_slot_capacity_factor = saved_for_backward_slot_capacity_factor
        self._lock = threading.Lock()
        self._engine = self._metadata = self._control = self._send = None
        self._pending_completion = None
        self._retiring_context = None
        self._contexts = {}
        self.first_gradients = None
        self._warmup_dw = None
        self._iteration = 0
        self._operation = 0

    @property
    def enable_backward(self):
        """Whether the session can save contexts and run backward."""
        return self._enable_backward

    @property
    def caller_allocated_outputs(self):
        """Whether every explicit call requires an out destination."""
        return self._caller_allocated_outputs

    @property
    def persistent(self):
        """Keep the session open through the last successful operation."""
        return self._persistent

    @property
    def fixed_order(self):
        """Use the preceding completion barrier to admit the next forward."""
        return self._fixed_order

    @property
    def epoch_receivers(self):
        """Prepare receives before the preceding completion and skip backward votes."""
        return self._epoch_receivers

    @property
    def statistics_mode(self):
        return self._statistics_mode

    @property
    def statistics_capacity(self):
        return self._statistics_capacity

    @property
    def num_forward_calls(self):
        """Configured number of forward calls per rank."""
        return self.num_iterations

    def bind_runtime(self, metadata, local_experts, intermediate_size, num_iterations, control=None):
        # This runs inside the collectively checked training setup.
        if not isinstance(self.caller_allocated_outputs, bool):
            raise ValueError("caller_allocated_outputs must be a bool")
        worker.validate_saved_forward_reservation(self._reserve_saved_forward_slots,
                                                  self._saved_for_backward_slot_capacity_factor)
        self._metadata = metadata
        self._control = control or TrainingControl(metadata)
        self._send = metadata.staging.source
        self.num_tokens, self.token_dimension = self._send.shape
        self.top_k = metadata.r.shape[1]
        self.num_experts = getattr(metadata, "num_experts", 128)
        self.dtype = self._send.dtype
        self.local_experts = local_experts
        self.world_size = self.num_experts // local_experts
        self.intermediate_size = intermediate_size
        self.num_iterations = num_iterations
        if self.enable_backward:
            if self.caller_allocated_outputs:
                # Only the two weight GEMMs need destinations during compute
                # warmup. Never overwrite user-supplied warmup parameters.
                self._warmup_dw = self._allocate_weight_pair()
            else:
                self.first_gradients = self._allocate_gradients()
        weights, self._warmup_weights = self._warmup_weights, None
        if weights is not None:
            return self._weight_views(*weights)
        warmup = self.first_gradients[1:3] if self.first_gradients is not None else self._warmup_dw
        if warmup is None:
            warmup = self._allocate_weight_pair()
        return tuple(w.zero_() for w in warmup)

    def take_backward_warmup_outputs(self):
        """Transfer warmup scratch to the worker. Only real combines need dX and dScores."""
        if self._warmup_dw is None:
            return self.first_gradients
        dw, self._warmup_dw = self._warmup_dw, None
        return (None, *dw, None)

    def reserve_saved_forwards(self, down, options, async_scatter):
        if not self.enable_backward or not self._reserve_saved_forward_slots:
            return None
        from down_wave_schedule import DownWaveGeometry
        from .saved_forward import SavedForwardPool

        metadata = self._metadata
        rows = math.ceil(self._saved_for_backward_slot_capacity_factor * metadata.r.numel())
        geometry = DownWaveGeometry.for_options(down.up, options)
        inverse = down.combine_output_to_input if async_scatter is None else async_scatter.inverse
        return SavedForwardPool(metadata, down, geometry, inverse, self._reserve_saved_forward_slots, rows,
                                validate=options.check_projections)

    def _allocate_weight_pair(self):
        e, d, h = self.local_experts, self.token_dimension, self.intermediate_size
        return self._send.new_empty((e, 2 * h, d)).mT, self._send.new_empty((e, h, d))

    def _allocate_gradients(self):
        return (self._torch.empty_like(self._send), *self._allocate_weight_pair(),
                self._metadata.r.new_empty(self._metadata.r.shape, dtype=self._torch.float32))

    def _check_tensor(self, name, tensor, shape, dtypes):
        if (not isinstance(tensor, self._torch.Tensor) or tensor.device != self.device
                or tensor.layout != self._torch.strided or tensor.dtype not in dtypes or tuple(tensor.shape) != tuple(shape)):
            raise ValueError(f"{name} requires shape {tuple(shape)}, dtype {dtypes} on {self.device}")

    def _weight_views(self, w1, w2):
        e, d, h = self.local_experts, self.token_dimension, self.intermediate_size
        self._check_tensor("w1", w1, (e, d, 2 * h), (self.dtype,))
        self._check_tensor("w2", w2, (e, h, d), (self.dtype,))
        return _aligned_contiguous(w1.mT).mT, _aligned_contiguous(w2)

    def _check_outputs(self, outputs, inputs):
        # Compare addresses, including offsets and mixed element sizes. An arena
        # can supply several disjoint buffers. No CUDA work or storage copies.
        spans = [(name, *_byte_span(tensor)) for name, tensor in inputs]
        for ctx in self._contexts.values():
            for i, (weight, _) in enumerate(ctx._weights, 1):
                spans.append((f"forward {ctx._generation} w{i}", *_byte_span(weight)))
        for name, tensor, shape, dtype, strides in outputs:
            self._check_tensor(name, tensor, shape, (dtype,))
            if tensor.stride() != strides:
                raise ValueError(f"{name} requires strides {strides}")
            if tensor.requires_grad or tensor.is_neg() or tensor.is_conj():
                raise ValueError(f"{name} must be writable without autograd or lazy view transforms")
            start, end = _byte_span(tensor)
            if not start or start % 16:
                raise ValueError(f"{name} requires a 16-byte aligned data pointer")
            for other, lo, hi in spans:
                if start < hi and lo < end:
                    raise ValueError(f"{name} overlaps {other}")
            spans.append((name, start, end))

    def _stage_forward(self, x, expert_ids, scores, w1, w2, staging, out):
        torch, metadata = self._torch, self._metadata
        self._check_tensor("x", x, self._send.shape, (self.dtype,))
        self._check_tensor("expert_ids", expert_ids, metadata.r.shape, (torch.int32, torch.int64))
        self._check_tensor("scores", scores, metadata.r.shape, (torch.float32,))
        weights = self._weight_views(w1, w2)
        if self.caller_allocated_outputs:
            if out is None:
                raise ValueError("caller_allocated_outputs=True requires forward_pass(..., out=output)")
            self._check_outputs(
                [("out", out, self._send.shape, self.dtype, (self.token_dimension, 1))],
                [("x", x), ("expert_ids", expert_ids), ("scores", scores), ("w1", w1), ("w2", w2)])
        elif out is not None:
            raise ValueError("out requires caller_allocated_outputs=True")
        if self._check_router_inputs:
            ordered = expert_ids.sort(dim=1).values
            invalid = ((ordered[:, 0] < 0).any() | (ordered[:, -1] >= self.num_experts).any()
                       | (ordered[:, 1:] == ordered[:, :-1]).any())
            if invalid.item():
                raise ValueError(f"every token must select {self.top_k} distinct global expert IDs in [0, {self.num_experts})")
            if not (torch.isfinite(scores) & (scores >= 0)).all().item():
                raise ValueError("scores must be finite and nonnegative")
        output = out if self.caller_allocated_outputs else torch.empty_like(self._send)
        staging.enqueue_forward(torch.cuda.current_stream(self.device), metadata, x, expert_ids, scores)
        return (*weights, output)

    def _validate_backward(self, grad_output, ctx, out):
        if not self.enable_backward:
            raise ValueError("backward_pass requires enable_backward=True")
        if not isinstance(ctx, ForwardContext) or self._contexts.get(ctx._generation) is not ctx:
            raise RuntimeError("backward requires an outstanding forward context from this proxy")
        if any(_version(w) != version for w, version in ctx._weights):
            raise RuntimeError("expert weights changed between forward and backward")
        self._check_tensor("grad_output", grad_output, self._send.shape, (self.dtype,))
        if self.caller_allocated_outputs:
            if not isinstance(out, tuple) or len(out) != 4:
                raise ValueError("caller_allocated_outputs=True requires out=(dx, dw1, dw2, dscores)")
            e, d, h = self.local_experts, self.token_dimension, self.intermediate_size
            self._check_outputs([
                ("dx", out[0], self._send.shape, self.dtype, (d, 1)),
                ("dw1", out[1], (e, d, 2 * h), self.dtype, (2 * h * d, 1, d)),
                ("dw2", out[2], (e, h, d), self.dtype, (h * d, d, 1)),
                ("dscores", out[3], self._metadata.r.shape, self._torch.float32, (self.top_k, 1)),
            ], [("grad_output", grad_output)])
            return grad_output, out
        if out is not None:
            raise ValueError("out requires caller_allocated_outputs=True")
        outputs = self.first_gradients if self.first_gradients is not None else self._allocate_gradients()
        return grad_output, outputs

    def _agree(self, phase, prepare, *, staging=None):
        # No rank may submit metadata before all ranks have joined the previous call.
        if self._engine is None:
            raise RuntimeError("proxy is closed" if self.enable_backward else
                               "forward-only proxy is closed (enable_backward=False)")
        # prepare() can overwrite registered inputs. The vote itself can use the
        # same TCP channel as the previous pass's completion barrier.
        if self._pending_completion is not None:
            try:
                with self._control.scope("meon/control/join_pending"):
                    self._pending_completion.result()
            except BaseException:
                self._abort()
                raise
            self._release_pending()
        # Use the ordinary close vote, including when peers ask for different
        # operations or explicitly close. No input or receiver can be staged.
        exhausted = (self.persistent and phase != "close" and self._iteration >= self.num_forward_calls
                     and not self._contexts)
        if exhausted:
            phase = "close"
        result = error = None
        try:
            if self.epoch_receivers and phase[0] == "backward":
                # A peer can already be writing. Any local failure is terminal.
                # Join our own staging event before releasing the send buffer.
                if not self._control.combined_backward:
                    raise RuntimeError("epoch receivers require prepared backward receivers")
                with staging:
                    result = prepare()
                self._control.resolve_backward(phase[1], True)
                return result
            with staging or nullcontext():
                if self.fixed_order and phase[0] == "forward":
                    # Setup or the preceding completion covered every rank.
                    # Exiting this context still drains the caller's writes.
                    # Without a vote, even a local validation error is terminal.
                    return prepare()
                try:
                    if not exhausted:
                        result = prepare()
                except Exception as exc:
                    error = f"rank {self._metadata.rank}: {exc}"
                close, votes = self._control.call_votes(phase, self._operation, error)
            mismatch = any(vote[:2] != (phase, self._operation) for vote in votes)
            errors = [message for _, _, message in votes if message]
            if staging is not None and staging.backward_rows is not None:
                self._control.resolve_backward(phase[1], not (close or mismatch or errors))
        except BaseException:
            # Peers may already be dispatching. Do not vote again or retry.
            self._abort()
            raise
        if close:
            # Every rank is still at a joined boundary. An application exception
            # on one rank can close cleanly while its peers enter their next call.
            self._resume(self.close_request)
            if exhausted:
                raise RuntimeError(f"persistent forward budget exhausted ({self.num_forward_calls} calls), "
                                   "proxy closed collectively")
            if phase != "close":
                raise RuntimeError(f"a peer closed the proxy before {phase}")
            return None
        if mismatch:
            raise RuntimeError(f"ranks submitted different meon calls: {votes}")
        if errors:
            raise ValueError(" | ".join(errors))
        return result

    def _abort(self):
        try:
            self._engine.close()
        finally:
            self._release()

    def _resume(self, value):
        try:
            return self._engine.send(value)
        except StopIteration as done:
            self._release()
            return done.value
        except BaseException:
            self._release()
            raise

    def _release_pending(self):
        self._pending_completion = None
        if self._retiring_context is not None:
            self._retiring_context._retire()
            self._retiring_context = None

    def _release(self):
        self._release_pending()
        for ctx in self._contexts.values():
            ctx._retire()
        self._contexts.clear()
        self._engine = self._metadata = self._control = self._send = self.first_gradients = None
        self._warmup_weights = self._warmup_dw = None

    def forward_pass(self, x, expert_ids, scores, w1, w2, save_for_backward=_DEFAULT_SAVE, *, out=None):
        """Return O and a single-use context or None. Caller allocation requires a dense out tensor."""
        if save_for_backward is _DEFAULT_SAVE:
            save_for_backward = self.enable_backward
        return self._forward(x, expert_ids, scores, w1, w2, True, save_for_backward, out=out)

    def _forward(self, x, expert_ids, scores, w1, w2, can_backward, save_for_backward=True, *, out=None):
        def prepare():
            if not isinstance(save_for_backward, bool):
                raise ValueError("save_for_backward must be a bool")
            if save_for_backward and not self.enable_backward:
                raise ValueError("moe and save_for_backward=True require enable_backward=True. "
                                 "Use forward_pass on a forward-only proxy.")
            if not can_backward:
                raise ValueError("moe requires autograd enabled and a differentiable input on every rank")
            if self._iteration >= self.num_forward_calls:
                if self.persistent:
                    raise RuntimeError("persistent forward budget exhausted, finish outstanding backwards or close")
                raise RuntimeError("all configured forwards have completed")
            if reuse_after_agreement:
                self._metadata.check_forward_ready(self._iteration)
            return self._stage_forward(x, expert_ids, scores, w1, w2, staging, out)

        torch = self._torch
        with self._lock, torch.cuda.device(self.device), torch.inference_mode(False), torch.no_grad():
            reuse_after_agreement = getattr(self._metadata, "reuse_after_agreement", False)
            vote_save = save_for_backward if isinstance(save_for_backward, bool) else None
            staging = _InputStaging(self._control, "forward")
            inputs = self._agree(("forward", self._iteration, vote_save), prepare, staging=staging)
            if reuse_after_agreement:
                # The caller's staging event has completed. Admit one graph.
                self._metadata.agreed_forward = self._iteration
            try:
                # At this point previous readers have retired, admission succeeded
                # and the input event completed. Routing does not depend on W1/W2.
                if self._control.submit_forward_metadata is not None:
                    with self._control.scope("meon/forward/submit_metadata"):
                        self._control.submit_forward_metadata(self._iteration)
                with torch.autocast("cuda", enabled=False):
                    output, saved = self._resume(worker.ForwardCall(*inputs, save_for_backward, staging.deferred_input))
            except BaseException:
                # Submission can fail or be interrupted before the generator resumes.
                # Peers may already be using our records. Never retry this admission.
                if self._engine is not None:
                    self._abort()
                raise
            ctx = None
            if save_for_backward:
                ctx = ForwardContext(self, self._iteration, saved, (w1, w2))
                self._contexts[self._iteration] = ctx
            self._iteration += 1
            self._operation += 1
            return output, ctx

    def backward_pass(self, grad_output, ctx, *, out=None):
        """Return (dx, dw1, dw2, dscores). Caller allocation requires out in this order."""
        def prepare():
            grad, outputs = self._validate_backward(grad_output, ctx, out)
            if self._control.combined_backward:
                staging.enqueue_backward(torch, self._metadata, grad, ctx, self._operation)
            return grad, outputs

        torch = self._torch
        with self._lock, torch.cuda.device(self.device), torch.inference_mode(False), torch.no_grad():
            generation = ctx._generation if isinstance(ctx, ForwardContext) else None
            staging = _InputStaging(self._control, "backward")
            with torch.autocast("cuda", enabled=False):
                grad, outputs = self._agree(("backward", generation), prepare, staging=staging)
                self.first_gradients = None
                call = worker.BackwardCall(generation, ctx._saved, grad, outputs, staging.backward_rows,
                                           staging.activation)
                result = self._resume(call)
            if self._pending_completion is None:
                ctx._retire()
            else:
                # Consume the context immediately, but keep its slot, weights
                # and replay operands reserved until the background join.
                self._retiring_context = ctx
            self._contexts.pop(generation, None)
            self._operation += 1
            return result

    def moe(self, x, expert_ids, scores, w1, w2):
        """Apply the layer to a PyTorch autograd graph."""
        from .autograd import MoE
        torch = self._torch
        can_backward = (torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
                        and any(getattr(t, "requires_grad", False) for t in (x, scores, w1, w2)))
        return MoE.apply(self, can_backward, x, expert_ids, scores, w1, w2)

    def close(self):
        """Collectively close, including when all ranks abandon the same forward."""
        with self._lock:
            if self._engine is None:
                return
            with self._torch.cuda.device(self.device), self._control.scope("meon/control/close"):
                self._agree("close", lambda: None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


@_accept_saved_forward_aliases
def initialize_proxy(config=None, *, num_forward_calls=None, enable_backward=True, warmup_weights=None,
                     caller_allocated_outputs=False, persistent=False,
                     statistics_mode=None, statistics_capacity=1024,
                     base_args_file=None, training_args_file=None, **options):
    """Collectively initialize the H800 profile for training or forward-only execution.

    num_forward_calls limits successful forwards per rank. Omit it to inherit the
    configured budget. num_iterations is a compatibility alias.
    persistent=True replaces any budget with the safe return-sequence ceiling.
    Close collectively with close() or a context manager after the final call.
    Statistics modes are disabled (persistent default), bounded (last
    statistics_capacity records) and full. Finite sessions retain their
    existing reporting policy when statistics_mode is omitted.
    Use the same num_experts (64, 128 or 256) and top_k (4, 8 or 16) on all
    8 or 16 ranks. Each GPU owns num_experts // WORLD_SIZE consecutive experts.
    Set enable_backward=False on every rank to reserve and warm only the forward path.
    Set forward_down_sm_count and forward_intra_node_combine_ctas to tune
    forward only. Each defaults to its corresponding down_sm_count or
    intra_node_combine_ctas setting, which also governs backward dX.
    The H800 training profile enables backward_down_act_pingpong for the
    down-projection activation gradient, halving its N tile if needed.
    It also enables fixed_order and epoch_receivers for both training and
    forward-only sessions. Set both to False for per-call agreement.
    fixed_order=True skips per-forward votes. All ranks must issue the same
    valid calls with matching save flags and IDs and close at the same boundary.
    epoch_receivers=True skips payload start handshakes and backward votes.
    All ranks must use the same valid call order and saved context IDs.
    Forward metadata admission still follows the fixed_order setting.
    A failed call is terminal and may require aborting the distributed job.
    Set caller_allocated_outputs=True to require out= on the explicit APIs.
    Use the default allocation mode for autograd.
    Set check_router_inputs=False to skip value checks only if every token has
    top_k distinct expert IDs in [0, num_experts) and finite, nonnegative scores.
    Tensor shape, dtype and device checks remain enabled.
    Set overlap_forward_input_copy=True to copy X into registered storage
    alongside the routing exchange. The default copies X during admission.
    With inter_node_combine_per_group=True and down_output_reset="end-of-iteration",
    overlap_save_for_backward=True queues saved X and metadata after down GEMM
    when slots are reserved, native maps and packed score codes are available
    and worker checks are off. save_gather_ctas defaults to down_sm_count
    capped by the SMs left available by forward intra-node combine.
    Set it to zero to compare with prewarmed PyTorch index_select.
    trace_save_for_backward=True logs submission and pending GPU events.
    defer_iteration_completion=True lets unchecked passes return after the local
    clear and any forward capture. By default calls wait for transport and retirement.
    The next operation, close(), or final automatic shutdown joins deferred work.
    base_args_file and training_args_file replace two_node_torchrun.args and
    h800_training.args independently. Both modes load the base file first.
    Relative paths use the working directory. Bare names also search Meon's
    config directory. Worker arguments and mappings override the profiles,
    followed by worker options passed as keywords.
    """
    if num_forward_calls is not None:
        options["num_forward_calls"] = num_forward_calls
    args, native_args, rank = resolve_config(config, options, enable_backward=enable_backward,
                                             persistent=persistent, statistics_mode=statistics_mode,
                                             statistics_capacity=statistics_capacity,
                                             base_args_file=base_args_file, training_args_file=training_args_file)
    device = int(rank["cuda_device_id"])
    torch = worker.import_torch_for_proxy(device)
    library = worker.load_proxy_library(args.library.resolve(), torch_cuda_version=torch.version.cuda)
    proxy = Proxy(torch, device, warmup_weights, enable_backward=enable_backward,
                  persistent=persistent, fixed_order=args.fixed_order, epoch_receivers=args.epoch_receivers,
                  statistics_mode=args.statistics_mode,
                  statistics_capacity=statistics_capacity,
                  caller_allocated_outputs=caller_allocated_outputs,
                  check_router_inputs=args.check_router_inputs,
                  reserve_saved_forward_slots=args.reserve_saved_forward_slots,
                  saved_for_backward_slot_capacity_factor=args.saved_for_backward_slot_capacity_factor)
    proxy._engine = worker.proxy_iterations(library, native_args, device, training=proxy,
                                            **worker.compute_options(args, rank))
    with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
        proxy._resume(None)
    return proxy


def forward_pass(proxy, x, expert_ids, scores, w1, w2, save_for_backward=_DEFAULT_SAVE, *, out=None):
    return proxy.forward_pass(x, expert_ids, scores, w1, w2, save_for_backward, out=out)


def backward_pass(grad_output, ctx, *, out=None):
    return ctx._proxy.backward_pass(grad_output, ctx, out=out)
