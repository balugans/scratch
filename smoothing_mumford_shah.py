import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve

def reinitialize_sdf(phi):
    """Reinitialize phi to a signed distance function."""
    inside = phi < 0
    outside = ~inside
    dist_out = distance_transform_edt(outside)
    dist_in = distance_transform_edt(inside)
    return dist_out - dist_in

def solve_screened_poisson(I, mask, mu):
    """
    Solves (I_op - mu * Laplacian) u = I on the region defined by `mask`
    with natural Neumann boundary conditions (du/dN = 0 along the curve).
    """
    H, W = I.shape
    idx_map = -np.ones((H, W), dtype=int)
    coords = np.argwhere(mask)
    N = len(coords)
    if N == 0:
        return np.zeros_like(I)
    for k, (r, c) in enumerate(coords):
        idx_map[r, c] = k

    rows, cols, vals = [], [], []
    rhs = np.zeros(N)

    for k, (r, c) in enumerate(coords):
        rhs[k] = I[r, c]
        diag_val = 1.0
        # 4-connected neighbors inside the same region (Neumann BC drops outside neighbors)
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and mask[nr, nc]:
                neighbor_k = idx_map[nr, nc]
                rows.append(k)
                cols.append(neighbor_k)
                vals.append(-mu)
                diag_val += mu
        rows.append(k)
        cols.append(k)
        vals.append(diag_val)

    from scipy.sparse import coo_matrix
    A = coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()
    u_vals = spsolve(A, rhs)

    u_full = np.zeros_like(I)
    u_full[mask] = u_vals
    return u_full

def upwind_grad_norm(phi, speed):
    """Godunov / Rouy-Tourin upwind scheme for speed * |grad(phi)|."""
    dx_f = np.roll(phi, -1, axis=1) - phi
    dx_b = phi - np.roll(phi, 1, axis=1)
    dy_f = np.roll(phi, -1, axis=0) - phi
    dy_b = phi - np.roll(phi, 1, axis=0)

    # Zero Neumann boundary padding
    dx_f[:, -1] = 0; dx_b[:, 0] = 0
    dy_f[-1, :] = 0; dy_b[0, :] = 0

    grad_plus = np.sqrt(
        np.maximum(dx_b, 0)**2 + np.minimum(dx_f, 0)**2 +
        np.maximum(dy_b, 0)**2 + np.minimum(dy_f, 0)**2
    )
    grad_minus = np.sqrt(
        np.minimum(dx_b, 0)**2 + np.maximum(dx_f, 0)**2 +
        np.minimum(dy_b, 0)**2 + np.maximum(dy_f, 0)**2
    )
    return np.maximum(speed, 0) * grad_plus + np.minimum(speed, 0) * grad_minus

def curvature_term(phi, eps=1e-6):
    """Central differences for mean curvature kappa * |grad(phi)|."""
    px = 0.5 * (np.roll(phi, -1, axis=1) - np.roll(phi, 1, axis=1))
    py = 0.5 * (np.roll(phi, -1, axis=0) - np.roll(phi, 1, axis=0))
    pxx = np.roll(phi, -1, axis=1) - 2*phi + np.roll(phi, 1, axis=1)
    pyy = np.roll(phi, -1, axis=0) - 2*phi + np.roll(phi, 1, axis=0)
    pxy = 0.25 * (
        np.roll(np.roll(phi, -1, axis=0), -1, axis=1) -
        np.roll(np.roll(phi, -1, axis=0), 1, axis=1) -
        np.roll(np.roll(phi, 1, axis=0), -1, axis=1) +
        np.roll(np.roll(phi, 1, axis=0), 1, axis=1)
    )
    denom = (px**2 + py**2) + eps
    kappa_grad = (pxx * py**2 - 2 * px * py * pxy + pyy * px**2) / denom
    return kappa_grad

def mumford_shah_yezzi(I, mode="cartoon", nu=0.05, mu=50.0, dt=0.2, n_iters=150):
    """
    Runs Tsai-Yezzi-Willsky curve evolution.
    mode='cartoon' -> piecewise-constant (mu -> infinity)
    mode='smooth'  -> piecewise-smooth (solves screened Poisson inside & outside)
    """
    H, W = I.shape
    Y, X = np.ogrid[:H, :W]
    # Initialize level set as a circle (phi < 0 inside, phi > 0 outside)
    phi = np.sqrt((X - W/2)**2 + (Y - H/2)**2) - min(H, W) * 0.3

    for it in range(n_iters):
        inside = phi < 0
        outside = ~inside

        if mode == "cartoon":
            c_in = I[inside].mean() if np.any(inside) else 0.0
            c_out = I[outside].mean() if np.any(outside) else 0.0
            u_in = np.full_like(I, c_in)
            u_out = np.full_like(I, c_out)
            grad_term = 0.0
        else:
            u_in = solve_screened_poisson(I, inside, mu)
            u_out = solve_screened_poisson(I, outside, mu)
            # Smoothness energy jump: mu * (|grad u_in|^2 - |grad u_out|^2)
            gy_in, gx_in = np.gradient(u_in)
            gy_out, gx_out = np.gradient(u_out)
            grad_term = mu * ((gx_in**2 + gy_in**2) - (gx_out**2 + gy_out**2))

        # Yezzi outward normal data force: F_data = (I - u_in)^2 - (I - u_out)^2 + grad_term
        F_data = (I - u_in)**2 - (I - u_out)**2 + grad_term

        # Update phi: d(phi)/dt + F_data * |grad(phi)| = nu * kappa * |grad(phi)|
        advection = upwind_grad_norm(phi, F_data)
        smoothing = nu * curvature_term(phi)
        phi = phi + dt * (smoothing - advection)

        if (it + 1) % 10 == 0:
            phi = reinitialize_sdf(phi)

    # Reconstruct final segmented image
    reconstructed = np.where(phi < 0, u_in, u_out)
    return phi, reconstructed
