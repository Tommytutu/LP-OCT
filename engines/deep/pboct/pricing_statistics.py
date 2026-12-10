"""Observational wrappers: no changes to solver decisions or native binaries."""

import time
import numpy as np


def install(module):
    profile = dict(
        evaluator_wall_seconds=0.0,
        evaluator_outer_calls=0,
        rmp_solve_calls=0,
        rmp_completed_solves=0,
        rmp_wall_seconds=0.0,
        rmp_update_wall_seconds=0.0,
        rmp_cost_updates=0,
        generated_columns_total=0,
    )
    state_holder, masters = [], []
    state_init = module.PricingState.__init__

    def init_state(self, *args, **kwargs):
        state_init(self, *args, **kwargs)
        state_holder.append(self)
        profile["initial_resolved_boundary_states"] = resolved(self)

    module.PricingState.__init__ = init_state

    # Include warm-start and eager evaluation, not just pricing batches.
    nesting = [0]

    def timed(fn):
        def call(self, *args, **kwargs):
            outer = nesting[0] == 0
            tick = time.perf_counter() if outer else 0.0
            nesting[0] += 1
            try:
                return fn(self, *args, **kwargs)
            finally:
                nesting[0] -= 1
                if outer:
                    profile["evaluator_wall_seconds"] += time.perf_counter() - tick
                    profile["evaluator_outer_calls"] += 1

        return call

    for name in ("terminal", "terminal_many", "refine"):
        setattr(module.TerminalMessages, name, timed(getattr(module.TerminalMessages, name)))

    cls = module.NativeRMP
    old_init, old_update, old_solve = cls.__init__, cls.update, cls.solve

    def init_master(self, blocks, features, classes, *args, **kwargs):
        old_init(self, blocks, features, classes, *args, **kwargs)
        self._stat_M, self._stat_F, self._stat_A = blocks, features, features + classes
        self._stat_P = features + classes if blocks == 2 else features * (features + classes) + classes
        self._stat_cost = np.full(blocks * self._stat_P, np.nan)
        self._stat_rows = np.zeros(self._pi.size, dtype=bool)
        masters.append(self)

    def update_master(self, ids, costs):
        tick = time.perf_counter()
        try:
            result = old_update(self, ids, costs)
        finally:
            profile["rmp_update_wall_seconds"] += time.perf_counter() - tick
        ids, costs = np.asarray(ids, dtype=int), np.asarray(costs)
        prev = self._stat_cost[ids]
        profile["generated_columns_total"] += int(np.count_nonzero(np.isnan(prev)))
        profile["rmp_cost_updates"] += int(np.count_nonzero(np.isfinite(prev) & (prev != costs)))
        self._stat_cost[ids] = costs
        P, A, F = self._stat_P, self._stat_A, self._stat_F
        q, s = ids // P, ids % P
        if self._stat_M == 2:
            self._stat_rows[s] = True
        else:
            roots = np.where(s < F * A, s // A, F + s - F * A)
            self._stat_rows[s[q <= 1]] = True
            middle = (q == 1) | (q == 2)
            self._stat_rows[P + roots[middle]] = True
            self._stat_rows[P + A + s[q >= 2]] = True
        return result

    def solve_master(self, *args, **kwargs):
        profile["rmp_solve_calls"] += 1
        tick = time.perf_counter()
        try:
            result = old_solve(self, *args, **kwargs)
        finally:
            profile["rmp_wall_seconds"] += time.perf_counter() - tick
        assert result["columns"] == int(np.count_nonzero(np.isfinite(self._stat_cost)))
        assert result["rows"] == self._stat_M + int(np.count_nonzero(self._stat_rows))
        if result["status"] == 2:
            profile["rmp_completed_solves"] += 1
        return result

    cls.__init__, cls.update, cls.solve = init_master, update_master, solve_master

    def resolved(state):
        trivial = sum(meta is not None and gid < 0 for meta, gid in zip(state.meta, state.private))
        return int(trivial + sum(len(g["ids"]) for g in state.groups if g["record"].exact))

    def finish():
        if state_holder:
            state = state_holder[-1]
            full = sum(x is not None for x in state.meta)
            private = int(np.count_nonzero(state.private >= 0))
            exact_private = sum(len(g["ids"]) for g in state.groups if g["record"].exact)
            profile.update(
                full_candidate_states=full,
                allocated_slots=state.N,
                private_boundary_states=private,
                resolved_boundary_states=resolved(state),
                resolved_private_boundary_states=exact_private,
                unique_conditional_subproblems=len(state.groups),
                resolved_conditional_subproblems=sum(g["record"].exact for g in state.groups),
                resolved_state_ratio=resolved(state) / full,
                initialization_trivial_states=full - private,
            )
        else:
            profile.update(
                full_candidate_states=None,
                resolved_boundary_states=None,
                resolved_state_ratio=None,
                early_exit_before_state_domain=True,
            )
        last = masters[-1] if masters else None
        profile["final_columns"] = int(np.count_nonzero(np.isfinite(last._stat_cost))) if last else 0
        profile["final_separator_rows"] = int(np.count_nonzero(last._stat_rows)) if last else 0
        profile["normalization_rows"] = last._stat_M if last else 0
        profile["column_ratio"] = (
            profile["final_columns"] / profile["full_candidate_states"]
            if profile["full_candidate_states"]
            else None
        )
        return profile

    return finish
