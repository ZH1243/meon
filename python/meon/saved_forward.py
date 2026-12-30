"""Live expert rows and launch operands owned by a training forward."""

from collections import namedtuple
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import replace

from down_wave_schedule import input_gradient_inputs
from .score_gradients import packed_score_slots, score_slot_bits


_SavedReturnMaps = namedtuple("_SavedReturnMaps", "slab intra_counts outgoing_counts")


class _SavedForwardSlot:
    def __init__(self, pool, rows):
        self.in_use = False
        self.local_x3 = pool.x3.new_empty((len(pool.source),))
        self.counts = pool.counts.new_empty(pool.counts.shape)
        self.inverse = None if pool.inverse is None else pool.inverse.new_empty(pool.inverse.shape)
        if pool.map_slab is not None:
            self.map_slab = pool.torch.empty_like(pool.map_slab)
        if pool.validation is not None:
            table, indices, weights, ids = pool.validation
            self.up_table = pool.torch.empty_like(table)
            self.source_indices = tuple(pool.torch.empty_like(t) for t in indices)
            self.source_weights = tuple(pool.torch.empty_like(t) for t in weights)
            self.expert_ids = pool.torch.empty_like(ids)
        self.reserve_rows(pool, rows)

    def reserve_rows(self, pool, rows):
        torch, empty = pool.torch, pool.source.new_empty
        table_rows, prefixes = pool.geometry.saved_extents(rows, pool.experts)
        # Commit the replacement only once every allocation succeeds. The
        # local dispatch and return maps keep their original capacities.
        (self.h, self.packed_x, self.weights, self.codes, self.addresses,
         self.table, self.prefix) = (
            empty((rows, pool.h_width)), empty((rows, pool.source.shape[1])),
            empty((rows,), dtype=torch.float32), empty((rows,), dtype=pool.code_dtype),
            empty((rows, *pool.address_shape), dtype=torch.int64),
            empty((table_rows, 4), dtype=torch.int32), empty((prefixes,), dtype=torch.int32),
        )


class SavedForwardPool:
    """Rank-local storage. Proxy calls serialize checkout, capture and retirement."""

    gather = None

    def __init__(self, metadata, down, geometry, inverse, slots, rows, *, validate=False):
        self.torch = down.up.torch
        self.source, self.x3 = metadata.staging.source, metadata.plan.x3
        self.h_width = down.up.gemm_dimension
        self.experts = len(down.weights)
        self.address_shape = down.inputs.scatter_row_addresses.shape[1:]
        codes = down.packed_score_codes
        self.code_dtype = codes.dtype if codes is not None else self.torch.int16
        self.counts, self.inverse = down.return_exchange.rows_host, inverse
        maps = getattr(down.return_exchange, "return_maps", None)
        self.map_slab = maps.slab if maps is not None else None
        self.geometry, self.initial_rows = geometry, rows
        up = down.up
        self.validation = (up.table_storage, up.index_storage, up.weight_storage, metadata.r) if validate else None
        self.slots = [_SavedForwardSlot(self, rows) for _ in range(slots)]

    def warmup_gather(self, up, stream, ctas, combine_ctas, *, trace=None):
        """Exercise the selected launch before any readiness-polling kernels run."""
        torch = self.torch
        pool, indices = up.x_pool, up.pooled_index_storage
        out = self.slots[0].packed_x
        available = torch.cuda.get_device_properties(pool.device).multi_processor_count - combine_ctas
        if ctas > available:
            raise ValueError(f"--save-gather-ctas must be <= {available} with {combine_ctas} combine CTAs")
        stream.wait_stream(torch.cuda.current_stream(pool.device))
        with torch.cuda.stream(stream), torch.cuda.nvtx.range("meon/setup/save_gather_warmup"):
            try:
                if ctas:
                    from benchmark_metadata_backend import load_metadata_cute
                    gather = load_metadata_cute().compile_packed_gather(pool, indices, ctas, stream)
                    # warmup_pooled initialized index zero and the first input row.
                    # Live row count and destination are runtime kernel arguments.
                    gather(pool, indices[:1], out[:1])
                else:
                    # The tiny backward warmup can dispatch indexSelectSmallIndex.
                    # Use a large int32 selection and the real out= path as well.
                    def gather(source, live_indices, destination):
                        torch.index_select(source, 0, live_indices, out=destination)

                    rows = min(len(indices), len(out))
                    gather(pool, indices.new_zeros((rows,)), out[:rows])
            finally:
                stream.synchronize()
        if trace is None:
            self.gather = gather
        else:
            done = self.gather_done = torch.cuda.Event()

            def traced_gather(source, live_indices, destination):
                trace("submitting gather")
                gather(source, live_indices, destination)
                done.record(stream)
                trace("gather submitted, submitting metadata copies")

            self.gather = traced_gather

    def acquire(self, rows):
        # Keep a previously grown slot available when a smaller one fits.
        free = sorted((slot for slot in self.slots if not slot.in_use), key=lambda slot: len(slot.h))
        slot = next((slot for slot in free if len(slot.h) >= rows), None)
        if slot is None:
            scope = self.torch.cuda.nvtx.range if self.source.is_cuda else nullcontext
            with scope("meon/forward/allocate_saved_slot"):
                if free:
                    slot = free[-1]
                    slot.reserve_rows(self, rows)
                else:
                    slot = _SavedForwardSlot(self, max(rows, self.initial_rows))
                    self.slots.append(slot)
        slot.in_use = True
        return slot


class SavedForward:
    def __init__(self, metadata, down, *, validate, slot=None, local_x3_bounds=None, gather=None):
        up, rows = down.up, down.routes
        self.slot = slot

        def snapshot(tensor, name, source=None):
            if slot is None:
                return tensor.clone()
            storage = getattr(slot, name)
            if source is not None:
                storage = storage[source]
            live = storage[tuple(slice(size) for size in tensor.shape)]
            return live.copy_(tensor)

        self.w1, self.w2 = up.weights, down.weights
        # QuACK wrote H directly into this forward's storage. Only the
        # descriptor-covered prefix is live, even with padded source lists.
        self.h = up.saved_h[:rows]
        if len(self.h) != rows or (rows and slot is not None and self.h.data_ptr() != slot.h.data_ptr()):
            raise RuntimeError("up GEMM did not bind this forward's saved H storage")
        scope = up.torch.cuda.nvtx.range if up.x_pool.is_cuda else nullcontext
        with scope("meon/forward/pack_input"):
            indices = up.pooled_a_idx[:rows]
            if slot is None:
                self.packed_x = up.x_pool.index_select(0, indices)
            else:
                self.packed_x = slot.packed_x[:rows]
                if gather is None:
                    up.torch.index_select(up.x_pool, 0, indices, out=self.packed_x)
                elif rows:
                    gather(up.x_pool, indices, self.packed_x)
        self.table_rows = len(up.work_table)
        if local_x3_bounds is None:
            local_x3_bounds = metadata.plan.node_offsets[metadata.node:metadata.node + 2].tolist()
        start, end = local_x3_bounds
        self.local_x3 = snapshot(metadata.plan.x3[start:end], "local_x3")
        self.counts = snapshot(down.return_exchange.rows_host, "counts")
        # An empty expert rank can still reduce contributions from its peers.
        maps = getattr(down.return_exchange, "return_maps", None)
        self.return_maps = None
        if maps is not None:
            with scope("meon/forward/save_return_maps"):
                self.return_maps = _SavedReturnMaps(snapshot(maps.slab, "map_slab"),
                                                    tuple(maps.intra_counts), tuple(maps.outgoing_counts))
        inverse = down.combine_output_to_input
        self.inverse = snapshot(inverse[:, :self.counts.max().item()], "inverse") if inverse is not None else None
        self.weights = snapshot(down.route_weights[:rows], "weights")
        codes = down.packed_score_codes
        if codes is None:
            source, topk_slot = packed_score_slots(metadata, up, down)
            codes = (source << score_slot_bits(getattr(metadata, "top_k", 8))) | topk_slot
            self.codes = codes.to(up.torch.int16) if slot is None else snapshot(codes, "codes")
        else:
            self.codes = snapshot(codes[:rows], "codes")
        self.inputs = input_gradient_inputs(down)
        if rows:
            # QuACK's expert offsets and identity indices are immutable. Its
            # wave table, prefixes and scatter addresses can alias native slabs.
            self.inputs = replace(self.inputs, A=None, X=None, route_weights=self.weights,
                                  gather_work_table=snapshot(self.inputs.gather_work_table, "table"),
                                  wave_ready_prefix=snapshot(self.inputs.wave_ready_prefix, "prefix"),
                                  scatter_row_addresses=snapshot(self.inputs.scatter_row_addresses[:rows], "addresses"))
        self.empty_publisher = None if rows else down.publish_empty_down
        self.validation = None
        if validate:
            from backward_weights import check_packed_x, reference_batches
            check_packed_x(up.torch, up, self.packed_x, reference_batches(up.torch, up, down))
            self.validation = (snapshot(up.work_table, "up_table"),
                               tuple(snapshot(t, "source_indices", i) for i, t in enumerate(up.a_idx)),
                               tuple(snapshot(t, "source_weights", i) for i, t in enumerate(up.route_weights)),
                               snapshot(metadata.r, "expert_ids"))

    @contextmanager
    def replay(self, current):
        """Bind saved operands. Packed return maps can wait until dispatch is running."""
        down, up = copy(current), copy(current.up)
        down.up, down.inputs = up, self.inputs
        down.dx_wave = None  # The snapshot already owns this route's dX descriptors.
        down.routes = len(self.h)
        up.saved_h, up.weights, down.weights = self.h, self.w1, self.w2
        up.output = up.output_storage[:down.routes]
        up.pooled_a_idx = up.pooled_index_storage[:down.routes]
        up.work_table = up.table_storage[:self.table_rows]
        if self.validation is not None:
            up.work_table, up.a_idx, up.route_weights, _ = self.validation
        down.route_weights, down.packed_score_codes = self.weights, self.codes
        if not down.routes:
            down.publish_empty_down = self.empty_publisher
            down.launch_gemm = down._complete_empty_down
        exchange = down.return_exchange
        exchange.rows_host.copy_(self.counts)
        down.cpu_scatter_counts = down.combine_valid_rows = exchange.rows_host
        down.combine_output_to_input = self.inverse
        exchange.down = down
        try:
            if self.return_maps is None:
                # Legacy builders require an idle route before prepare_backward.
                down.intra_node_combine.refresh_routes()
            yield down
            current._written_output_rows = down._written_output_rows
        finally:
            exchange.down = current
            # The empty launch is a bound method on this temporary runner.
            if not down.routes:
                down.launch_gemm = None
