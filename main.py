import numpy as np
from scipy.linalg import lu



# 1. Inverse Matrix — LU Factorization
def inverse_lu(A):
    P, L, U = lu(A)
    n = A.shape[0]
    I = np.eye(n)
    A_inv = np.zeros_like(A)

    for i in range(n):
        y = np.linalg.solve(L, P @ I[:, i])
        A_inv[:, i] = np.linalg.solve(U, y)

    return A_inv



# 2. Inverse Matrix — Iterative Method (Neumann)
def inverse_iterative(A, eps=1e-6, max_iter=100):
    n = A.shape[0]
    I = np.eye(n)

    X = A.T / (np.linalg.norm(A, 1) * np.linalg.norm(A, np.inf))

    for _ in range(max_iter):
        X_new = X @ (2 * I - A @ X)
        if np.linalg.norm(X_new - X) < eps:
            break
        X = X_new

    return X


# 3. Power Method (Largest Eigenvalue)
def power_method(A, eps=1e-6, max_iter=1000):
    n = A.shape[0]
    x = np.ones(n)

    for _ in range(max_iter):
        x_new = A @ x
        x_new = x_new / np.linalg.norm(x_new)

        if np.linalg.norm(x_new - x) < eps:
            break
        x = x_new

    eigenvalue = (x @ A @ x) / (x @ x)
    return eigenvalue, x


# 4. Jacobi Method (All Eigenvalues)
def jacobi_method(A, eps=1e-6, max_iter=100):
    A = A.copy()
    n = A.shape[0]
    V = np.eye(n)

    for _ in range(max_iter):
        max_val = 0
        p, q = 0, 1

        for i in range(n):
            for j in range(i + 1, n):
                if abs(A[i, j]) > max_val:
                    max_val = abs(A[i, j])
                    p, q = i, j

        if max_val < eps:
            break

        phi = 0.5 * np.arctan2(2 * A[p, q], A[p, p] - A[q, q])
        c = np.cos(phi)
        s = np.sin(phi)

        for i in range(n):
            if i != p and i != q:
                aip = A[i, p]
                aiq = A[i, q]
                A[i, p] = c * aip - s * aiq
                A[p, i] = A[i, p]
                A[i, q] = s * aip + c * aiq
                A[q, i] = A[i, q]

        app = A[p, p]
        aqq = A[q, q]
        apq = A[p, q]

        A[p, p] = c * c * app - 2 * s * c * apq + s * s * aqq
        A[q, q] = s * s * app + 2 * s * c * apq + c * c * aqq
        A[p, q] = 0
        A[q, p] = 0

        for i in range(n):
            vip = V[i, p]
            viq = V[i, q]
            V[i, p] = c * vip - s * viq
            V[i, q] = s * vip + c * viq

    eigenvalues = np.diag(A)
    return eigenvalues, V


# MAIN PROGRAM

A = np.array([
    [4, 3],
    [6, 3]
], dtype=float)

B = np.array([
    [4, 1],
    [1, 3]
], dtype=float)

print("Inverse Matrix using LU:")
print(inverse_lu(A))

print("\nInverse Matrix using Iterative Method:")
print(inverse_iterative(A))

eig_val, eig_vec = power_method(B)
print("\nPower Method:")
print("Eigenvalue:", eig_val)
print("Eigenvector:", eig_vec)

eig_vals, eig_vecs = jacobi_method(B)
print("\nJacobi Method:")
print("Eigenvalues:", eig_vals)
print("Eigenvectors:")
print(eig_vecs)
