from dataclasses import replace
import json
import time

import jax.numpy as jnp
import numpy as np

from .initialization import copy_bend_parameters, initialize_physics_data
from .kernel import get_reference_centroid_lengths
from .mesh.builder import build_mesh
from .nudge_drag import (
    apply_dirichlet_constraints,
    apply_nudge_force,
    step_with_dirichlet_and_delta,
)
from .optimize import (
    SolverSettings,
    apply_solver_settings,
    step,
    step_with_delta,
    step_with_delta_and_line_search_info,
)
from .relaxation import (
    QuasiStaticRelaxationCriterion,
    QuasiStaticRelaxationProgress,
    force_residual_stats,
)


# These are used to run a 'warm' simulation:
_UNCHANGED = object()
_WARMED_UP_SOLVER_SIGNATURES = set()


def _array_signature(value):
    return (tuple(value.shape), str(value.dtype))


def _physics_signature(physics):
    return (
        _array_signature(physics.elements),
        _array_signature(physics.cross_kernels),
        _array_signature(physics.kernel_rest_lengths),
        _array_signature(physics.bend_targets),
    )


class FEMSimulation:
    def __init__(
        self,
        nodes,
        faces,
        pattern_array,
        physics,
        solver_settings=None,
        mesh_props=None,
        shape_mask=None,
        bend_parameters=None,
        config=None,
    ):
        if config is None:
            with open("data/config.json", encoding="utf-8") as file:
                config = json.load(file)
        self.config = config
        self.solver_settings = solver_settings or SolverSettings(**self.config["solver"])
        apply_solver_settings(self.solver_settings)

        self.bend_parameters = copy_bend_parameters(
            bend_parameters if bend_parameters is not None else self.config["physics"]
        )
        self.source_pattern_array = np.asarray(pattern_array, dtype=np.uint8)
        self.shape_mask = None if shape_mask is None else np.asarray(shape_mask, dtype=bool)
        if mesh_props is None:
            mesh_props = build_mesh(
                self.source_pattern_array,
                self.shape_mask,
                bend_parameters=self.bend_parameters,
            ).props
        self.mesh_props = mesh_props

        self.current_nodes = nodes
        self.rest_nodes = nodes
        self.faces = faces
        self.physics = physics
        self.pattern_array = self.mesh_props.pattern_grid
        self.step_fn = step

        self.k_values = jnp.array([
            self.config["physics"][key] for key in ("k_spring", "k_stretch", "k_bend")
        ])
        self.steps_per_frame = self.config["simulation"]["steps_per_frame"]
        self.is_relaxed = False
        self.relaxation_criterion = QuasiStaticRelaxationCriterion.from_settings(
            self.solver_settings
        )
        self.relaxation_progress = QuasiStaticRelaxationProgress(
            self.relaxation_criterion
        )
        self.relaxation_threshold = self.solver_settings.relaxation_threshold
        self.absolute_force_residual_threshold = (
            self.relaxation_criterion.absolute_rms_force_tolerance
        )
        self.relative_force_residual_threshold = (
            self.relaxation_criterion.relative_rms_force_tolerance
        )
        self.relaxation_consecutive_steps = (
            self.relaxation_criterion.consecutive_steps
        )
        self.initial_rms_force_residual = None
        self.final_max_force_residual = None
        self.final_rms_force_residual = None
        self.final_relative_rms_force_residual = None
        self.converged_step_count = 0
        self.max_export_frames = self.solver_settings.max_relaxation_steps

        self.drag_constraint_indices = None
        self.drag_constraint_positions = None
        self.nudge_radius = self.config["interaction"]["nudge_radius"]
        self.nudge_amount = self.config["interaction"]["nudge_amount"]

    def set_current_nodes(self, nodes):
        self.current_nodes = nodes
        self._apply_active_drag_constraint()
        self._mark_unrelaxed()

    def set_k_value(self, idx, value):
        self.k_values = self.k_values.at[idx].set(value)
        self._mark_unrelaxed()

    def set_bend_parameter(self, key, value):
        if not hasattr(self.bend_parameters, key):
            raise ValueError(f"Unknown bend parameter: {key}")

        self.bend_parameters = replace(
            self.bend_parameters,
            **{key: max(float(value), 0.0)},
        )
        self.rebuild_bend_targets()
        self._mark_unrelaxed()

    def rebuild_bend_targets(self):
        self.physics = initialize_physics_data(
            elements=self.physics.elements,
            pattern_grid=self.mesh_props.pattern_grid,
            active_mask=self.mesh_props.active_mask,
            cell_grid=self.mesh_props.cell_grid,
            flat_centroid_lengths=get_reference_centroid_lengths(),
            bend_parameters=self.bend_parameters,
        )

    def set_steps_per_frame(self, value):
        self.steps_per_frame = int(value)

    def restart(self):
        self.clear_drag_constraint()
        self.current_nodes = self.rest_nodes
        self._mark_unrelaxed()

    def rebuild(self, pattern_array=None, shape_mask=_UNCHANGED):
        self.clear_drag_constraint()
        if pattern_array is not None:
            self.source_pattern_array = np.asarray(pattern_array, dtype=np.uint8)
        if shape_mask is not _UNCHANGED:
            self.shape_mask = None if shape_mask is None else np.asarray(shape_mask, dtype=bool)

        result = build_mesh(
            self.source_pattern_array,
            self.shape_mask,
            bend_parameters=self.bend_parameters,
        )
        self.current_nodes = result.nodes
        self.faces = result.faces
        self.physics = result.physics
        self.mesh_props = result.props
        self.pattern_array = self.mesh_props.pattern_grid
        self.rest_nodes = self.current_nodes
        self._mark_unrelaxed()

    def rebuild_with_current_nodes(self, pattern_array=None, shape_mask=_UNCHANGED):
        """Rebuild topology for a new pattern while preserving current node positions.

        If the rebuilt mesh has the same node count, the previous relaxed
        coordinates are preserved and used as the starting guess for the new
        pattern. Otherwise the simulation falls back to the new flat mesh.
        """
        previous_nodes = self.current_nodes
        self.rebuild(pattern_array=pattern_array, shape_mask=shape_mask)
        if previous_nodes.shape == self.current_nodes.shape:
            self.set_current_nodes(previous_nodes)
            return True
        return False

    def nudge(self, picked_point, direction):
        self.current_nodes = apply_nudge_force(
            self.current_nodes,
            jnp.array(picked_point, dtype=self.current_nodes.dtype),
            direction,
            self.nudge_radius,
            self.nudge_amount,
        )
        self._mark_unrelaxed()

    def begin_drag_constraint(self, node_indices, target_positions):
        self.drag_constraint_indices = jnp.array(node_indices, dtype=jnp.int32)
        self.drag_constraint_positions = jnp.array(
            target_positions, dtype=self.current_nodes.dtype)
        self._apply_active_drag_constraint()
        self._mark_unrelaxed()

    def update_drag_constraint(self, target_positions):
        if self.drag_constraint_indices is None:
            return
        self.drag_constraint_positions = jnp.array(
            target_positions, dtype=self.current_nodes.dtype)
        self._apply_active_drag_constraint()
        self._mark_unrelaxed()

    def clear_drag_constraint(self):
        self.drag_constraint_indices = None
        self.drag_constraint_positions = None
        self._mark_unrelaxed()

    def _mark_unrelaxed(self):
        self.initial_rms_force_residual = None
        self.final_max_force_residual = None
        self.final_rms_force_residual = None
        self.final_relative_rms_force_residual = None
        self.relaxation_progress.reset()
        self._sync_relaxation_progress()

    def mark_unrelaxed(self):
        self._mark_unrelaxed()

    def _sync_relaxation_progress(self):
        self.is_relaxed = self.relaxation_progress.relaxed
        self.converged_step_count = self.relaxation_progress.converged_step_count

    def _compute_force_residuals(self):
        stats = force_residual_stats(
            self.current_nodes,
            self.rest_nodes,
            self.physics,
            self.k_values,
        )
        return stats.max_force_residual, stats.rms_force_residual

    def _ensure_initial_force_residual(self):
        if self.initial_rms_force_residual is None:
            _, rms_force = self._compute_force_residuals()
            self.initial_rms_force_residual = rms_force

    def _update_relaxation_state(self):
        max_force, rms_force = self._compute_force_residuals()
        status = self.relaxation_criterion.evaluate(
            rms_force,
            self.initial_rms_force_residual,
        )

        self.final_max_force_residual = max_force
        self.final_rms_force_residual = rms_force
        self.final_relative_rms_force_residual = status.relative_rms_force_residual

        self.relaxation_progress.update(status)
        self._sync_relaxation_progress()

    def _apply_active_drag_constraint(self):
        if self.drag_constraint_indices is None:
            return
        self.current_nodes = apply_dirichlet_constraints(
            self.current_nodes,
            self.drag_constraint_indices,
            self.drag_constraint_positions,
        )

    def warmup_signature(self):
        return (
            _array_signature(self.current_nodes),
            _array_signature(self.rest_nodes),
            _physics_signature(self.physics),
            _array_signature(self.k_values),
            self.solver_settings,
        )

    def needs_warm_up(self):
        return self.warmup_signature() not in _WARMED_UP_SOLVER_SIGNATURES

    def warm_up(self):
        signature = self.warmup_signature()
        if signature in _WARMED_UP_SOLVER_SIGNATURES:
            return False

        step_with_delta(
            self.current_nodes,
            self.rest_nodes,
            self.physics,
            self.k_values,
        )[0].block_until_ready()
        step_with_delta_and_line_search_info(
            self.current_nodes,
            self.rest_nodes,
            self.physics,
            self.k_values,
        )[0].block_until_ready()
        step_with_dirichlet_and_delta(
            self.current_nodes,
            self.rest_nodes,
            self.physics,
            self.k_values,
            jnp.array([0], dtype=jnp.int32),
            self.current_nodes[jnp.array([0], dtype=jnp.int32)],
        )[0].block_until_ready()
        _WARMED_UP_SOLVER_SIGNATURES.add(signature)
        return True

    def step_frame(self):
        if self.is_relaxed:
            return 0.0

        return self.step_solver_steps(self.steps_per_frame)

    def step_solver_steps(self, count):
        solver_delta = 0.0
        for _ in range(max(int(count), 0)):
            step_delta = self.step_solver_once()
            solver_delta = max(solver_delta, step_delta)

            if self.is_relaxed:
                break

        return solver_delta

    def step_solver_once(self):
        self._ensure_initial_force_residual()
        if self.drag_constraint_indices is None:
            next_nodes, step_delta = step_with_delta(
                self.current_nodes,
                self.rest_nodes,
                self.physics,
                self.k_values,
            )
        else:
            next_nodes, step_delta = step_with_dirichlet_and_delta(
                self.current_nodes,
                self.rest_nodes,
                self.physics,
                self.k_values,
                self.drag_constraint_indices,
                self.drag_constraint_positions,
            )

        self.current_nodes = next_nodes
        step_delta = float(step_delta)
        self._update_relaxation_state()
        return step_delta

    def relax_to_convergence(self, max_steps=None):
        """Run the solver until the fabric is relaxed or max_steps is reached."""
        if self.is_relaxed:
            return {
                "steps": 0,
                "runtime_s": 0.0,
                "final_rms_force_residual": float(self.final_rms_force_residual or 0.0),
                "final_relative_rms_force_residual": float(self.final_relative_rms_force_residual or 0.0),
            }

        max_steps = max_steps or self.solver_settings.max_relaxation_steps
        start_time = time.time()
        step_count = 0
        while step_count < int(max_steps) and not self.is_relaxed:
            self.step_solver_once()
            step_count += 1

        runtime_s = time.time() - start_time
        return {
            "steps": step_count,
            "runtime_s": runtime_s,
            "final_rms_force_residual": float(self.final_rms_force_residual or 0.0),
            "final_relative_rms_force_residual": float(self.final_relative_rms_force_residual or 0.0),
            "relaxed": self.is_relaxed,
        }
