"""Collective call agreement for embedded sessions and completion of saved forwards."""

import ctypes as C
import os
from contextlib import nullcontext


# RdmaProxyTrainingCall and RdmaProxyTrainingDecision in rdma_proxy_c_api.h.
FORWARD, SAVED_FORWARD, BACKWARD, CLOSE, FINISH_SAVED = range(1, 6)
PROCEED, CLOSE_ALL, DIAGNOSE = range(3)


class TrainingControl:
    def __init__(self, metadata, scope=nullcontext):
        self.metadata = metadata
        self.scope = scope
        self.native = None
        self.combined_backward = False
        self.submit_forward_metadata = None
        self.submit_activation = None

    def bind(self, library, handle, prepare):
        weights = None

        def setup():
            nonlocal weights
            weights = prepare()
            return self._probe(library, handle)

        # An older worker contributes None to this existing collective.
        # Every rank must choose the same wire protocol before its first call.
        votes = self.metadata._setup_step("preparing training tensors", setup, gather_status=True)
        if not all(vote == 0 for vote in votes):
            self.native = None
        return weights

    def _probe(self, library, handle):
        mode = os.environ.get("MEON_TRAINING_CONTROL", "auto")
        if mode not in ("auto", "gloo"):
            raise ValueError("MEON_TRAINING_CONTROL requires auto or gloo")
        query = getattr(library, "rdma_proxy_training_vote_available", None)
        vote = getattr(library, "rdma_proxy_training_vote", None)
        if mode == "gloo" or query is None or vote is None:
            return None
        query.argtypes, query.restype = [C.c_void_p, C.POINTER(C.c_int32)], C.c_int
        available = C.c_int32()
        self.metadata._check(query(handle, C.byref(available)), "querying native training control")
        if available.value:
            vote.argtypes = [C.c_void_p, C.c_uint32, C.c_uint64, C.c_uint64, C.c_int32, C.POINTER(C.c_int32)]
            vote.restype = C.c_int
            self.native = vote
            return 0
        return None

    def _vote(self, call, operation, generation, failed):
        result = C.c_int32()
        self.metadata._check(self.native(self.metadata.handle, call, operation, generation, failed, C.byref(result)),
                             "native training vote")
        if result.value not in (PROCEED, CLOSE_ALL, DIAGNOSE):
            raise RuntimeError(f"unknown native training decision {result.value}")
        return result.value

    def prepare_backward(self, generation, operation):
        meta = self.metadata
        rows = C.c_uint64()
        with self.scope("meon/backward/prepare_receivers"):
            status = meta.library.rdma_proxy_prepare_backward_receivers(meta.handle, generation, operation, C.byref(rows))
            meta._check(status, f"preparing backward receivers for forward {generation}")
        return rows.value

    def resolve_backward(self, generation, accepted):
        meta = self.metadata
        status = meta.library.rdma_proxy_resolve_backward_receivers(meta.handle, generation, int(accepted))
        meta._check(status, f"resolving backward receivers for forward {generation}")

    def call_votes(self, phase, operation, error):
        with self.scope("meon/control/call_agreement"):
            if self.native is not None:
                if phase == "close":
                    call, generation = CLOSE, 0
                elif phase[0] == "forward":
                    call, generation = (SAVED_FORWARD if phase[2] is True else FORWARD), phase[1]
                else:
                    call, generation = BACKWARD, phase[1]
                # An invalid context must still participate before Python raises.
                if type(generation) is not int:
                    generation = 0
                decision = self._vote(call, operation, generation, error is not None)
                if decision != DIAGNOSE:
                    return decision == CLOSE_ALL, ()
            votes = self.metadata._all((phase, operation, error))
            if self.native is not None and all(vote == (phase, operation, None) for vote in votes):
                # DIAGNOSE cannot authorize a graph even if Python sees no mismatch.
                raise RuntimeError("native call agreement rejected a call without a reported error")
            return any(submitted == "close" for submitted, _, _ in votes), votes

    def complete_forward(self, iteration, save, complete, *, join_after_save=None, before_done=None):
        saved = error = None
        if save is not None:
            try:
                saved = save()  # Joins the CUDA stream after its last read of the receive pool.
            except Exception as exc:
                error = f"rank {self.metadata.rank}: {type(exc).__name__}: {exc}"
            finally:
                # Even a failed capture must drain transport before a status
                # vote. A transport failure itself must bypass both protocols.
                if join_after_save is not None:
                    join_after_save()

        # Fixed-order peers may reuse the exchange as soon as they leave
        # forward_done. Include local retirement in the existing save vote.
        if before_done is not None:
            try:
                before_done()
            except Exception as exc:
                if save is None:
                    raise
                if error is None:
                    error = f"rank {self.metadata.rank}: {type(exc).__name__}: {exc}"

        if save is not None:
            if self.native is not None:
                with self.scope("meon/control/forward_done"):
                    decision = self._vote(FINISH_SAVED, 0, iteration, error is not None)
                if decision == PROCEED:
                    return saved
                if decision != DIAGNOSE:
                    raise RuntimeError("unexpected close during native forward_done")
            with self.scope("meon/control/save_status"):
                failures = [message for message in self.metadata._all(error) if message]
            if failures:
                raise RuntimeError("saving the training forward failed: " + " | ".join(failures))
            if self.native is not None:
                raise RuntimeError("native forward_done rejected the save without a reported save error")

        with self.scope("meon/control/forward_done"):
            complete(iteration)
        return saved
