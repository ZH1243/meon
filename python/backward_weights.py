"""Expert-local QuACK weight gradients and their independent numerical checks."""


class WeightGradients:
    def __init__(self, torch, w1, w2, outputs=None, *, collect_statistics=True):
        from quack.gemm_interface import gemm

        self.gemm = gemm
        self.nvtx = torch.cuda.nvtx
        self.dw1, self.dw2 = outputs if outputs is not None else (torch.empty_like(w1), torch.empty_like(w2))
        self.start = torch.cuda.Event(enable_timing=True) if collect_statistics else None
        self.down_done = torch.cuda.Event(enable_timing=True) if collect_statistics else None
        self.up_done = torch.cuda.Event(enable_timing=True) if collect_statistics else None

    def launch(self, up, down, packed_x, dh, weighted_a):
        """Run on the current compute stream after dispatch and activation backward have joined."""
        # Rows of the forward down GEMM become the reduction dimension of both GEMMs.
        offsets = down.inputs.cu_seqlens_m if down.routes else None
        if self.start is not None:
            self.start.record()
        with self.nvtx.range("meon/backward/down_weight_grad"):
            if offsets is not None:
                indices = up.pooled_a_idx[:down.routes]
                # Gathering the left operand computes dW2.T directly into a view of dW2.
                self.gemm(up.x_pool.T, weighted_a, out=self.dw2.mT, cu_seqlens_k=offsets,
                          A_idx=indices, tuned=False)
            else:
                self.dw2.zero_()
        if self.down_done is not None:
            self.down_done.record()
        with self.nvtx.range("meon/backward/up_weight_grad"):
            if offsets is not None:
                # dH interleaves gate/up pairs. W1 stores all gates followed by all up channels.
                self.gemm(dh.T, packed_x, out=self.dw1.mT, cu_seqlens_k=offsets,
                          concat_layout=("out",), tuned=False)
            else:
                self.dw1.zero_()
        if self.up_done is not None:
            self.up_done.record()

    def elapsed_ms(self):
        return self.start.elapsed_time(self.down_done), self.down_done.elapsed_time(self.up_done)


def reference_batches(torch, up, down):
    """Decode logical source rows independently of the pooled index and down expert offsets."""
    from projection_validation import route_metadata

    groups = {}
    for row, (expert, source, token) in enumerate(route_metadata(up, down.routes)):
        groups.setdefault((expert, source), []).append((row, token))
    batches = [[] for _ in range(len(down.weights))]
    device = down.weights.device
    for (expert, source), pairs in groups.items():
        for start in range(0, len(pairs), 256):
            rows, tokens = zip(*pairs[start:start + 256])
            batches[expert].append((source, torch.tensor(rows, device=device),
                                    torch.tensor(tokens, device=device)))
    return batches


def check_packed_x(torch, up, packed_x, batches):
    for expert_batches in batches:
        for source, rows, tokens in expert_batches:
            torch.testing.assert_close(packed_x[rows], up.x_buffers[source][tokens], rtol=0, atol=0)


def check_weight_gradients(torch, up, packed_x, dh, weighted_a, gradients, batches):
    """Compare all weight entries, including empty experts, in bounded FP32 blocks."""
    from projection_validation import _assert_values

    width = weighted_a.shape[1]
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for expert, expert_batches in enumerate(batches):
            for start in range(0, packed_x.shape[1], 256):
                end = min(start + 256, packed_x.shape[1])
                w1 = packed_x.new_zeros((end - start, 2 * width), dtype=torch.float32)
                w2 = packed_x.new_zeros((width, end - start), dtype=torch.float32)
                for source, rows, tokens in expert_batches:
                    x = packed_x[rows, start:end].float()
                    grad = up.x_buffers[source][tokens, start:end].float()
                    w1.addmm_(x.T, dh[rows].float())
                    w2.addmm_(weighted_a[rows].float().T, grad)
                actual = gradients.dw1[expert, start:end]
                _assert_values(torch, actual[:, :width], w1[:, ::2], "dW1 gate")
                _assert_values(torch, actual[:, width:], w1[:, 1::2], "dW1 up")
                _assert_values(torch, gradients.dw2[expert, :, start:end], w2, "dW2")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
