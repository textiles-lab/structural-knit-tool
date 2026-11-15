import jax
import jax.numpy as jnp
from jax import grad, jit

# def jnp.norm(x, axis=None, keepdims=False):
#    # Because X/||x|| sometimes has 0/0 errors, so we use this, which is similar.
#    return jnp.sqrt(jnp.sum(x**2, axis=axis, keepdims=keepdims) + 1e-8)


def _cross_kernel_geometry(curr_centroids, kernels):
    # Return the geometric quantities shared by strech and bend energies.
    C, L, R, U, D = [curr_centroids[kernels[:, i]] for i in range(5)]

    horizontal_axis = R - L
    vertical_axis = D - U
    normals = jnp.cross(horizontal_axis, vertical_axis)
    normals = normals / jnp.linalg.norm(normals, axis=1, keepdims=True)

    horizontal_displacement = (L + R) / 2.0 - C
    vertical_displacement = (U + D) / 2.0 - C

    return (
        horizontal_axis,
        vertical_axis,
        normals,
        horizontal_displacement,
        vertical_displacement,
    )


# This is not actually a strech energy so we need to figure out a better term for this?
def strech_energy(cross_kernel_geometry, kernel_rest_lengths, k_strech):
    (
        horizontal_axis,
        vertical_axis,
        _,
        horizontal_displacement,
        vertical_displacement,
    ) = cross_kernel_geometry

    left_centroid_vector = horizontal_displacement - 0.5 * horizontal_axis
    right_centroid_vector = horizontal_displacement + 0.5 * horizontal_axis
    up_centroid_vector = vertical_displacement - 0.5 * vertical_axis
    down_centroid_vector = vertical_displacement + 0.5 * vertical_axis

    horizontal_rest_length = kernel_rest_lengths[:, 0]
    vertical_rest_length = kernel_rest_lengths[:, 1]

    # E_strech asks each C-centered centroid length to match the kernel rest
    # length: C-L and C-R use horizontal_rest_length; C-T and C-B use
    # vertical_rest_length.
    centroid_length_error = (
        (jnp.linalg.norm(left_centroid_vector, axis=1) - horizontal_rest_length) ** 2
        + (jnp.linalg.norm(right_centroid_vector, axis=1) - horizontal_rest_length) ** 2
        + (jnp.linalg.norm(up_centroid_vector, axis=1) - vertical_rest_length) ** 2
        + (jnp.linalg.norm(down_centroid_vector, axis=1) - vertical_rest_length) ** 2
    )

    return jnp.sum(0.5 * k_strech * centroid_length_error)


def bend_energy(cross_kernel_geometry, bend_targets, k_bend):
    (
        _,
        _,
        normals,
        horizontal_displacement,
        vertical_displacement,
    ) = cross_kernel_geometry

    bend_H = jnp.sum(horizontal_displacement * normals, axis=1)
    bend_V = jnp.sum(vertical_displacement * normals, axis=1)

    # E_bend = sum_kernels 1/2 k_bend * material_stiff * ((bH - tH)^2 + (bV - tV)^2)
    return jnp.sum(
        (0.5 * k_bend * bend_targets[:, 2])
        * ((bend_H - bend_targets[:, 0]) ** 2 + (bend_V - bend_targets[:, 1]) ** 2)
    )


def spring_energy(current_nodes, rest_nodes, elements_array, k_spring):
    c = current_nodes[elements_array]
    r = rest_nodes[elements_array]

    def get_squared_strain(a, b):
        curr_dist = jnp.linalg.norm(c[:, a] - c[:, b], axis=1)
        rest_dist = jnp.linalg.norm(r[:, a] - r[:, b], axis=1)
        return (curr_dist - rest_dist) ** 2

    edge_strain = (
        get_squared_strain(0, 1)
        + get_squared_strain(1, 2)
        + get_squared_strain(2, 3)
        + get_squared_strain(3, 0)
    )
    diag_strain = get_squared_strain(0, 2) + get_squared_strain(1, 3)

    # E_spring = sum_kernels 1/2 k_spring (L_curr - L_rest)^2, where L = [n0,n1][n1,n2][n2,n3][n3,n0][n0,n2][n1, n3]
    energy_edges = jnp.sum(0.5 * k_spring * edge_strain)
    energy_diags = jnp.sum(0.5 * k_spring * diag_strain)
    return energy_edges + energy_diags


@jit
def potential_energy(current_nodes, rest_nodes, physics, k_values):
    # Unpack k-values
    k_spring, k_strech, k_bend = k_values[0], k_values[1], k_values[2]

    curr_centroids = jnp.mean(current_nodes[physics.elements], axis=1)
    cross_kernel_geometry = _cross_kernel_geometry(
        curr_centroids,
        physics.cross_kernels,
    )

    return (
        strech_energy(cross_kernel_geometry, physics.kernel_rest_lengths, k_strech)
        + bend_energy(cross_kernel_geometry, physics.bend_targets, k_bend)
        + spring_energy(current_nodes, rest_nodes, physics.elements, k_spring)
    )


@jit
def force_residuals(current_nodes, rest_nodes, physics, k_values):
    node_shape = current_nodes.shape

    def energy_fn(flat_pos):
        return potential_energy(
            flat_pos.reshape(node_shape),
            rest_nodes,
            physics,
            k_values,
        )

    energy_gradient = grad(energy_fn)(current_nodes.reshape(-1))
    force_magnitudes = jnp.sqrt(
        jnp.sum(energy_gradient.reshape(node_shape) ** 2, axis=1)
    )
    rms_force_residual = jnp.sqrt(jnp.mean(force_magnitudes * force_magnitudes))
    return jnp.max(force_magnitudes), rms_force_residual


@jit
def energy_and_force_residuals(current_nodes, rest_nodes, physics, k_values):
    node_shape = current_nodes.shape

    def energy_fn(flat_pos):
        return potential_energy(
            flat_pos.reshape(node_shape),
            rest_nodes,
            physics,
            k_values,
        )

    energy, energy_gradient = jax.value_and_grad(energy_fn)(current_nodes.reshape(-1))
    force_magnitudes = jnp.sqrt(
        jnp.sum(energy_gradient.reshape(node_shape) ** 2, axis=1)
    )
    rms_force_residual = jnp.sqrt(jnp.mean(force_magnitudes * force_magnitudes))
    return energy, jnp.max(force_magnitudes), rms_force_residual


@jit
def get_physics_kernels(flat_pos, v, rest_nodes, physics, k_values):
    def energy_fn(p):
        return potential_energy(p.reshape(-1, 3), rest_nodes, physics, k_values)

    return grad(energy_fn)(flat_pos), jax.jvp(grad(energy_fn), (flat_pos,), (v,))[1]
