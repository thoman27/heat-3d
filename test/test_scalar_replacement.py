import ast
import numpy as np
from swiftpack import ScalarReplacement


def test_scalar_replacement_reuses_repeated_array_reads():
    source = """
def solve_heat_naive_python_step(T_curr, T_next, r):
    nx, ny, nz = T_curr.shape

    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                T_next[i, j, k] = r * (T_curr[i+1, j, k] - 2.0 * T_curr[i, j, k] + T_curr[i-1, j, k]
                                       + T_curr[i, j+1, k] - 2.0 * T_curr[i, j, k] + T_curr[i, j-1, k]
                                       + T_curr[i, j, k+1] - 2.0 * T_curr[i, j, k] + T_curr[i, j, k-1]) + T_curr[i, j, k]
    return T_next
"""
    tree = ast.parse(source)
    transformation = ScalarReplacement()

    assert transformation.check_legality(tree)
    transformed = transformation.apply(tree)

    innermost_body = transformed.body[0].body[1].body[0].body[0].body
    assert len(innermost_body) == 2
    assert isinstance(innermost_body[0].value, ast.Subscript)
    assert sum(isinstance(node, ast.Subscript) for node in ast.walk(transformed)) == 8

    namespace = {}
    print(ast.unparse(transformed))
    exec(compile(transformed, "<test>", "exec"), namespace)

    r = 1.0
    N = 100
    values = np.zeros((N, N, N))

    cx, cy, cz = N // 2, N // 2, N // 2
    for i in range(N):
        for j in range(N):
            for k in range(N):
                if (i - cx)**2 + (j - cy)**2 + (k - cz)**2 <= 16:
                    values[i, j, k] = 100.0

    result = np.zeros_like(values)
    returned = namespace["solve_heat_naive_python_step"](values, result, r)
    expected = np.zeros_like(values)

    nx, ny, nz = values.shape

    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                expected[i, j, k] = r * (values[i+1, j, k] - 2.0 * values[i, j, k] + values[i-1, j, k]
                                          + values[i, j+1, k] - 2.0 * values[i, j, k] + values[i, j-1, k]
                                          + values[i, j, k+1] - 2.0 * values[i, j, k] + values[i, j, k-1]) + values[i, j, k]

    assert np.allclose(returned, expected, atol=1e-5)