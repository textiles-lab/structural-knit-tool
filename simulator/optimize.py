from dataclasses import dataclass

import jax.numpy as jnp
import jax
from jax import jit
import jax.scipy.sparse.linalg
from .model import get_physics_kernels, potential_energy


@dataclass(frozen=True)
class SolverSettings:
    cg_damping: float
    cg_tolerance: float
    cg_max_iterations: int
    max_node_step: float
    line_search_steps: int
    fallback_step_fraction: float
    relaxation_threshold: float
    absolute_force_residual_threshold: float
    relative_force_residual_threshold: float
    relaxation_consecutive_steps: int
    max_relaxation_steps: int


# Set from the simulation's JSON settings before the solver is compiled.
CG_DAMPING = None
CG_TOLERANCE = None
CG_MAX_ITERATIONS = None
MAX_NODE_STEP = None
LINE_SEARCH_STEPS = None
FALLBACK_STEP_FRACTION = None
_ACTIVE_SOLVER_SETTINGS = None

@jit
def _masked_hessian_vector_product(curr_flat, v, dof_mask, rest_nodes, physics, k_values):
    free_v = jnp.where(dof_mask, v, 0.0) # Dichirilet nodes.
    hessian_v = get_physics_kernels(
        curr_flat, free_v, rest_nodes, physics, k_values)[1]
    damped_hessian_v = hessian_v + free_v * CG_DAMPING
    return jnp.where(dof_mask, damped_hessian_v, v)


@jit
def step_with_free_node_mask_and_line_search_info(
    current_nodes,
    rest_nodes,
    physics,
    k_values,
    free_node_mask,
):
    curr_flat = current_nodes.flatten()
    dof_mask = jnp.broadcast_to(free_node_mask, current_nodes.shape).flatten()
    g, _ = get_physics_kernels(curr_flat, jnp.zeros_like(
        curr_flat), rest_nodes, physics, k_values)
    g = jnp.where(dof_mask, g, 0.0)

    delta_x_flat, _ = jax.scipy.sparse.linalg.cg(
        lambda v: _masked_hessian_vector_product(
            curr_flat, v, dof_mask, rest_nodes, physics, k_values),
        -g, tol=CG_TOLERANCE, maxiter=CG_MAX_ITERATIONS)
    delta_x_flat = jnp.where(dof_mask, delta_x_flat, 0.0)

    delta_x = delta_x_flat.reshape(-1, 3)
    step_magnitudes = jnp.sqrt(jnp.sum(delta_x**2, axis=1, keepdims=True) + 1e-8)
    delta_x *= jnp.where(step_magnitudes > MAX_NODE_STEP,
                         MAX_NODE_STEP / step_magnitudes, 1.0)

    curr_energy = potential_energy(
        current_nodes, rest_nodes, physics, k_values)
    init_nodes = current_nodes + delta_x
    init_energy = potential_energy(
        init_nodes, rest_nodes, physics, k_values)

    def scan_fn(carry, _):
        alpha, best_nodes, best_energy = carry

        new_alpha = alpha * 0.5
        new_nodes = current_nodes + new_alpha * delta_x
        new_energy = potential_energy(
            new_nodes, rest_nodes, physics, k_values)

        needs_update = best_energy > curr_energy

        next_alpha = jnp.where(needs_update, new_alpha, alpha)
        next_nodes = jnp.where(needs_update, new_nodes, best_nodes)
        next_energy = jnp.where(needs_update, new_energy, best_energy)

        return (next_alpha, next_nodes, next_energy), None

    final_val, _ = jax.lax.scan(
        scan_fn, (1.0, init_nodes, init_energy), jnp.arange(LINE_SEARCH_STEPS))

    fallback_used = final_val[2] > curr_energy
    accepted_alpha = jnp.where(fallback_used, FALLBACK_STEP_FRACTION, final_val[0])
    next_nodes = jnp.where(
        fallback_used,
        current_nodes + FALLBACK_STEP_FRACTION * delta_x,
        final_val[1],
    )
    return next_nodes, accepted_alpha, fallback_used


@jit
def step_with_free_node_mask(current_nodes, rest_nodes, physics, k_values, free_node_mask):
    return step_with_free_node_mask_and_line_search_info(
        current_nodes,
        rest_nodes,
        physics,
        k_values,
        free_node_mask,
    )[0]


@jit
def _max_node_displacement(current_nodes, next_nodes):
    node_delta = next_nodes - current_nodes
    return jnp.max(jnp.sqrt(jnp.sum(node_delta * node_delta, axis=1)))


@jit
def step_with_free_node_mask_and_delta(
    current_nodes,
    rest_nodes,
    physics,
    k_values,
    free_node_mask,
):
    next_nodes = step_with_free_node_mask(
        current_nodes,
        rest_nodes,
        physics,
        k_values,
        free_node_mask,
    )
    return next_nodes, _max_node_displacement(current_nodes, next_nodes)


@jit
def step_with_free_node_mask_delta_and_line_search_info(
    current_nodes,
    rest_nodes,
    physics,
    k_values,
    free_node_mask,
):
    next_nodes, line_search_alpha, fallback_used = (
        step_with_free_node_mask_and_line_search_info(
            current_nodes,
            rest_nodes,
            physics,
            k_values,
            free_node_mask,
        )
    )
    line_search_backtracked = line_search_alpha < (1.0 - 1e-12)
    return (
        next_nodes,
        _max_node_displacement(current_nodes, next_nodes),
        line_search_alpha,
        line_search_backtracked,
        fallback_used,
    )


# TODO: Add something better than CG to solve?
@jit
def step(current_nodes, rest_nodes, physics, k_values):
    # For interaction purposes, we have a mask describing no-touch nodes.
    free_node_mask = jnp.ones((current_nodes.shape[0], 1), dtype=bool)
    return step_with_free_node_mask(
        current_nodes,
        rest_nodes,
        physics,
        k_values,
        free_node_mask,
    )


@jit
def step_with_delta(current_nodes, rest_nodes, physics, k_values):
    free_node_mask = jnp.ones((current_nodes.shape[0], 1), dtype=bool)
    return step_with_free_node_mask_and_delta(
        current_nodes,
        rest_nodes,
        physics,
        k_values,
        free_node_mask,
    )


@jit
def step_with_delta_and_line_search_info(
    current_nodes,
    rest_nodes,
    physics,
    k_values,
):
    free_node_mask = jnp.ones((current_nodes.shape[0], 1), dtype=bool)
    return step_with_free_node_mask_delta_and_line_search_info(
        current_nodes,
        rest_nodes,
        physics,
        k_values,
        free_node_mask,
    )


def apply_solver_settings(settings):
    if not isinstance(settings, SolverSettings):
        settings = SolverSettings(**settings)

    global _ACTIVE_SOLVER_SETTINGS
    if settings == _ACTIVE_SOLVER_SETTINGS:
        return

    global CG_DAMPING
    global CG_TOLERANCE
    global CG_MAX_ITERATIONS
    global MAX_NODE_STEP
    global LINE_SEARCH_STEPS
    global FALLBACK_STEP_FRACTION

    CG_DAMPING = settings.cg_damping
    CG_TOLERANCE = settings.cg_tolerance
    CG_MAX_ITERATIONS = settings.cg_max_iterations
    MAX_NODE_STEP = settings.max_node_step
    LINE_SEARCH_STEPS = settings.line_search_steps
    FALLBACK_STEP_FRACTION = settings.fallback_step_fraction
    _ACTIVE_SOLVER_SETTINGS = settings

    for fn in (
        _masked_hessian_vector_product,
        step_with_free_node_mask_and_line_search_info,
        step_with_free_node_mask,
        _max_node_displacement,
        step_with_free_node_mask_and_delta,
        step_with_free_node_mask_delta_and_line_search_info,
        step,
        step_with_delta,
        step_with_delta_and_line_search_info,
    ):
        clear_cache = getattr(fn, "clear_cache", None)
        if clear_cache is not None:
            clear_cache()
