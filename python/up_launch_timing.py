"""Host timing for one worker's measured up-GEMM launches."""

from contextlib import ExitStack, contextmanager
from time import perf_counter_ns


class UpLaunchTiming:
    def __init__(self, nvtx):
        self.nvtx = nvtx
        self.marks = {}
        self.iterations = []

    def mark(self, name):
        self.marks[name] = perf_counter_ns()

    def timed(self, name, call):
        """Time the host call on its invoking thread with an NVTX range."""
        label = f"meon/up/{name}"
        start, end = f"{name}_start", f"{name}_end"

        def measured(*args, **kwargs):
            with self.nvtx.range(label):
                self.mark(start)
                try:
                    return call(*args, **kwargs)
                finally:
                    self.mark(end)

        return measured

    def timed_context_entry(self, name, factory):
        """Measure context creation and entry, leaving the context active for the caller."""
        def enter(stack, argument):
            return stack.enter_context(factory(argument))

        timed_enter = self.timed(name, enter)

        @contextmanager
        def measured(argument):
            with ExitStack() as stack:
                yield timed_enter(stack, argument)

        return measured

    def finish_iteration(self, extents):
        self.iterations.append((extents, self.marks))
        self.marks = {}

    def report(self, node, gpu):
        for iteration, ((source_rows, table_rows), marks) in enumerate(self.iterations):
            durations = {}
            for name in ("bind_routing", "coordinator_submit", "up_call", "publication_state",
                         "compute_stream_entry", "format_metadata_stats", "bind_weight_views", "quack_bind_launch"):
                if f"{name}_start" in marks:
                    durations[name] = marks[f"{name}_end"] - marks[f"{name}_start"]
            if "bind_routing" in durations:
                durations["bind_other"] = (durations["bind_routing"] - durations.get("bind_weight_views", 0)
                                           - durations.get("quack_bind_launch", 0))
            fields = [f"{name}_us={ns / 1000:.3f}" for name, ns in durations.items()]
            if table_rows and "bind_routing_end" in marks and "up_call_start" in marks:
                gap = marks["up_call_start"] - marks["bind_routing_end"]
                fields.append(f"bind_to_up_call_us={gap / 1000:.3f}")
            cache = "no_lookup" if table_rows else "empty"
            if "plan_reused" in marks:
                cache = "prepared"
                key_start = lookup_end = plan_ready = marks["plan_reused"]
            elif "key_start" in marks:
                cache = "hit" if "cache_hit" in marks else "miss"
                key_start = marks["key_start"]
                lookup_end = marks[f"cache_{cache}"]
                plan_ready = lookup_end if cache == "hit" else marks["plan_built"]
            if cache in ("prepared", "hit", "miss"):
                for name, elapsed in (
                    ("pre_key", key_start - marks["up_call_start"]),
                    ("plan_lookup", lookup_end - key_start),
                    ("plan_build", plan_ready - lookup_end),
                    ("after_plan", marks["up_call_end"] - plan_ready),
                ):
                    fields.append(f"{name}_us={elapsed / 1000:.3f}")
            print(f"  up_launch_timing node={node} gpu={gpu} iteration={iteration} "
                  f"source_index_rows={source_rows} table_rows={table_rows} plan_cache={cache} "
                  f"{' '.join(fields)}", flush=True)
