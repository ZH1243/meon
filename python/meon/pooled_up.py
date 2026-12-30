"""Prepared SM90 SwiGLU launches for sessions that supply W1 on every forward."""

from functools import partial


def _layout(tensor, *, live_rows=False):
    # Only the leading extent of the packed operands and table is dynamic.
    shape = tensor.shape[1:] if live_rows else tensor.shape
    return tensor.device, tensor.dtype, shape, tensor.stride(), tensor.data_ptr() % 16


class PooledUpPlans:
    """Keep one resolved executable per save mode, without retaining any operands."""

    def __init__(self):
        from quack.epilogue.library import linear_act_mod
        from quack.gemm_runtime.host import run_gemm_epi_plan

        self._mod = linear_act_mod("swiglu", gated=True, has_c=False, has_rowvec=False, has_colvec=False)
        self._run = run_gemm_epi_plan
        self._plans = {}

    def bind_launch(self, x, w1_t, h, output, indices, table, ready, config, sm_count):
        rows = len(indices)
        if len(output) != rows or (h is not None and len(h) != rows) or (len(table) and not rows):
            raise ValueError("invalid live extents for pooled SwiGLU gather")
        if not len(table):
            return None

        # Use the same dynamic M and descriptor dimensions as QuACK's prepared
        # gather. A new weight, H slot or grown workspace can have the same layout.
        key = (config, sm_count, _layout(x), _layout(w1_t), _layout(ready),
               _layout(indices, live_rows=True), _layout(table, live_rows=True),
               _layout(output, live_rows=True), _layout(h, live_rows=True) if h is not None else None)
        return partial(self._launch, key, x, w1_t, h, {"mAuxOut": output}, indices, table, ready)

    def _launch(self, key, x, w1_t, h, args, indices, table, ready, *, plan_observer=None):
        save = h is not None
        cached = self._plans.get(save)
        if cached is not None and cached[0] == key:
            if plan_observer is not None:
                plan_observer("plan_reused")
            self._run(cached[1], x, w1_t, h, None, args, A_idx=indices,
                      gather_table=table, gather_table_ready=ready)
            return

        # The regular QuACK frontend validates, submits and returns the plan.
        # Publish it only after a successful first dispatch on the compute stream.
        config, sm_count = key[:2]
        plan = self._mod.gemm(
            x, w1_t, h, None, epi_args=args, A_idx=indices, gather_work_table=table,
            gather_work_table_ready=ready, concat_layout=("B",), tile_M=config.tile_m,
            tile_N=config.tile_n, tile_K=config.tile_k, cluster_M=config.cluster_m,
            cluster_N=config.cluster_n, pingpong=config.pingpong, persistent=True,
            is_dynamic_persistent=False, sm_count=sm_count, max_swizzle_size=config.max_swizzle_size,
            use_tma_gather=config.use_tma_gather, plan_observer=plan_observer)
        self._plans[save] = key, plan
