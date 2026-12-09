"""Live expert rows and launch operands owned by a training forward."""

from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import replace

from .score_gradients import packed_score_slots


class SavedForward:
    def __init__(self, metadata, down, *, validate):
        up, rows = down.up, down.routes
        self.w1, self.w2 = up.weights, down.weights
        self.h = up.saved_h[:rows].clone()
        # index_select writes the result directly into the context's allocation.
        scope = up.torch.cuda.nvtx.range("meon/forward/pack_input") if up.x_pool.is_cuda else nullcontext()
        with scope:
            self.packed_x = up.x_pool.index_select(0, up.pooled_a_idx[:rows])
        self.table_rows = len(up.work_table)
        start, end = metadata.plan.node_offsets[metadata.node:metadata.node + 2].tolist()
        self.local_x3 = metadata.plan.x3[start:end].clone()
        self.counts = down.return_exchange.rows_host.clone()
        inverse = down.combine_output_to_input
        self.inverse = inverse[:, :self.counts.max().item()].clone() if inverse is not None else None
        self.weights = down.route_weights.clone()
        codes = down.packed_score_codes
        if codes is None:
            source, slot = packed_score_slots(metadata, up, down)
            self.codes = ((source << 3) | slot).to(up.torch.int16)
        else:
            self.codes = codes.clone()
        self.inputs = down.inputs
        if rows:
            # QuACK's expert offsets and identity indices are immutable. Its
            # wave table, prefixes and scatter addresses can alias native slabs.
            self.inputs = replace(self.inputs, A=None, X=None, route_weights=self.weights,
                                  gather_work_table=self.inputs.gather_work_table.clone(),
                                  wave_ready_prefix=self.inputs.wave_ready_prefix.clone(),
                                  scatter_row_addresses=self.inputs.scatter_row_addresses.clone())
        self.empty_publisher = None if rows else down.publish_empty_down
        self.validation = None
        if validate:
            from backward_weights import check_packed_x, reference_batches
            check_packed_x(up.torch, up, self.packed_x, reference_batches(up.torch, up, down))
            self.validation = (up.work_table.clone(), tuple(t.clone() for t in up.a_idx),
                               tuple(t.clone() for t in up.route_weights), metadata.r.clone())

    @contextmanager
    def replay(self, current):
        """Reconstruct both combine maps from the selected native x3/x4 route."""
        down, up = copy(current), copy(current.up)
        down.up, down.inputs = up, self.inputs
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
            down.intra_node_combine.refresh_routes()
            yield down
            current._written_output_rows = down._written_output_rows
        finally:
            exchange.down = current
            # The empty launch is a bound method on this temporary runner.
            if not down.routes:
                down.launch_gemm = None
