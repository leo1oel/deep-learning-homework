import numpy as np
from a import Conv2D, Linear, MaxPool2D, ReLU, Reshape, Tanh


def generate_linear_tests():
    print("# ================== Linear Layer Tests ==================")

    # Test case 1: Unbatched input with gradient checking
    print("# Test case 1: Unbatched input with full gradient checking")
    x = np.array(
        [0.41259363, -0.40173373, -0.9616683, 0.32021663, 0.30066854], dtype=np.float32
    )
    w = np.array(
        [
            [-0.29742905, -0.4652604, 0.03716598],
            [0.3899886, 0.46831214, 0.228934507],
            [0.7614463, 0.45421863, -0.7652458],
            [0.62334591, 0.71807355, 0.81113486],
            [-0.34458044, 0.09443455, 0.70938754],
        ],
        dtype=np.float32,
    )
    b = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    l = Linear(5, 3)
    l.params["weight"] = w
    l.params["bias"] = b
    l.is_init = True
    y = l._forward(x)

    # Generate upstream gradient
    upstream_grad = np.array([1.5, -0.5, 0.8], dtype=np.float32)
    grad_x = l._backward(upstream_grad)

    print("x = np.array(")
    print(f"    {x.tolist()}, dtype=np.float32)")
    print("w = np.array(")
    print(f"    {w.tolist()}, dtype=np.float32)")
    print("b = np.array(", end="")
    print(f"{b.tolist()}, dtype=np.float32)")
    print("upstream_grad = np.array(", end="")
    print(f"{upstream_grad.tolist()}, dtype=np.float32)")
    print()
    print("l = Linear(5, 3)")
    print("l.params['weight'] = w")
    print("l.params['bias'] = b")
    print("l.is_init = True")
    print("y = l._forward(x)")
    print("grad_x = l._backward(upstream_grad)")
    print()
    print("expected_grad_b = np.array(", end="")
    print(f"{l.grads['bias'].tolist()}, dtype=np.float32)")
    print("expected_grad_w = np.array(")
    print(f"    {l.grads['weight'].tolist()}, dtype=np.float32)")
    print("expected_grad_x = np.array(", end="")
    print(f"{grad_x.tolist()}, dtype=np.float32)")
    print()
    print("assert (np.abs(l.grads['bias'] - expected_grad_b) < 1e-5).all()")
    print("assert (np.abs(l.grads['weight'] - expected_grad_w) < 1e-5).all()")
    print("assert (np.abs(grad_x - expected_grad_x) < 1e-5).all()")
    print("print('success!')")

    # Test case 2: Batched input with small dimensions and edge cases
    print("\n# Test case 2: Batched input with edge cases and zero values")
    x = np.array(
        [[1.2, 0.0, 0.8], [-0.7, 0.8, 0.3], [0.4, -0.9, 0.0]], dtype=np.float32
    )
    w = np.array(
        [
            [0.2, -0.3],
            [0.0, 0.1],  # Added zero weights
            [-0.1, 0.0],
        ],
        dtype=np.float32,
    )  # Added zero weights
    b = np.array([0.0, -0.2], dtype=np.float32)  # Include zero bias

    l = Linear(3, 2)
    l.params["weight"] = w
    l.params["bias"] = b
    l.is_init = True
    y = l._forward(x)
    upstream_grad = np.array(
        [
            [1.0, 0.0],  # Test zero gradient
            [0.5, -0.8],
            [-0.8, 0.3],
        ],
        dtype=np.float32,
    )
    grad_x = l._backward(upstream_grad)

    print("x = np.array(")
    print(f"    {x.tolist()}, dtype=np.float32)")
    print("w = np.array(")
    print(f"    {w.tolist()}, dtype=np.float32)")
    print("b = np.array(", end="")
    print(f"{b.tolist()}, dtype=np.float32)")
    print("upstream_grad = np.array(")
    print(f"    {upstream_grad.tolist()}, dtype=np.float32)")
    print()
    print("l = Linear(3, 2)")
    print("l.params['weight'] = w")
    print("l.params['bias'] = b")
    print("l.is_init = True")
    print("y = l._forward(x)")
    print("grad_x = l._backward(upstream_grad)")
    print()
    print("expected_grad_b = np.array(", end="")
    print(f"{l.grads['bias'].tolist()}, dtype=np.float32)")
    print("expected_grad_w = np.array(")
    print(f"    {l.grads['weight'].tolist()}, dtype=np.float32)")
    print("expected_grad_x = np.array(")
    print(f"    {grad_x.tolist()}, dtype=np.float32)")
    print()
    print("assert (np.abs(l.grads['bias'] - expected_grad_b) < 1e-5).all()")
    print("assert (np.abs(l.grads['weight'] - expected_grad_w) < 1e-5).all()")
    print("assert (np.abs(grad_x - expected_grad_x) < 1e-5).all()")
    print("print('success!')")

    # Test case 3: Large batch size and dimensions
    print("\n# Test case 3: Large batch size and dimensions")
    np.random.seed(42)  # For reproducibility
    x = np.random.randn(32, 64).astype(np.float32)
    w = np.random.randn(64, 16).astype(np.float32)
    b = np.random.randn(16).astype(np.float32)
    upstream_grad = np.random.randn(32, 16).astype(np.float32)

    l = Linear(64, 16)
    l.params["weight"] = w
    l.params["bias"] = b
    l.is_init = True
    y = l._forward(x)
    grad_x = l._backward(upstream_grad)

    print("x = np.array(")
    print(f"    {x.tolist()}, dtype=np.float32)")
    print("w = np.array(")
    print(f"    {w.tolist()}, dtype=np.float32)")
    print("b = np.array(", end="")
    print(f"{b.tolist()}, dtype=np.float32)")
    print("upstream_grad = np.array(")
    print(f"    {upstream_grad.tolist()}, dtype=np.float32)")
    print()
    print("l = Linear(64, 16)")
    print("l.params['weight'] = w")
    print("l.params['bias'] = b")
    print("l.is_init = True")
    print("y = l._forward(x)")
    print("grad_x = l._backward(upstream_grad)")
    print()
    print("expected_grad_b = np.array(", end="")
    print(f"{l.grads['bias'].tolist()}, dtype=np.float32)")
    print("expected_grad_w = np.array(")
    print(f"    {l.grads['weight'].tolist()}, dtype=np.float32)")
    print("expected_grad_x = np.array(")
    print(f"    {grad_x.tolist()}, dtype=np.float32)")
    print()
    print("assert (np.abs(l.grads['bias'] - expected_grad_b) < 1e-5).all()")
    print("assert (np.abs(l.grads['weight'] - expected_grad_w) < 1e-5).all()")
    print("assert (np.abs(grad_x - expected_grad_x) < 1e-5).all()")
    print("print('success!')")


def generate_conv2d_tests():
    print("\n# ================== Conv2D Layer Tests ==================")

    # Test case 1: Single channel with specific gradient checking
    print("# Test case 1: Single channel with gradient checking")
    x = np.array(
        [
            [
                [
                    [1.0, -1.0, 0.5, -0.5],
                    [-0.5, 1.5, -1.0, 0.0],
                    [0.4, -1.0, 2.0, -1.5],
                    [0.5, 0.0, -0.5, 1.6],
                ]
            ]
        ],
        dtype=np.float32,
    )
    w = np.array([[[[0.5, -0.3], [-0.2, 0.4]]]], dtype=np.float32)
    b = np.array([0.0], dtype=np.float32)
    upstream_grad = np.array(
        [[[[1.0, -0.5, 0.8], [0.3, 0.2, -0.4], [0.9, -0.1, 0.9]]]], dtype=np.float32
    )

    l = Conv2D(kernel=[1, 1, 2, 2], padding="VALID", stride=(1, 1))
    l.params["weight"] = w
    l.params["bias"] = b
    l.is_init = True
    y = l._forward(x)
    grad_x = l._backward(upstream_grad)

    print("x = np.array(")
    print(f"    {x.tolist()}, dtype=np.float32)")
    print("w = np.array(")
    print(f"    {w.tolist()}, dtype=np.float32)")
    print("b = np.array(", end="")
    print(f"{b.tolist()}, dtype=np.float32)")
    print("upstream_grad = np.array(")
    print(f"    {upstream_grad.tolist()}, dtype=np.float32)")
    print()
    print('l = Conv2D(kernel=[1, 1, 2, 1], padding="VALID", stride=(1, 1))')
    print("l.params['weight'] = w")
    print("l.params['bias'] = b")
    print("l.is_init = True")
    print("y = l._forward(x)")
    print("grad_x = l._backward(upstream_grad)")
    print()
    print("expected_grad_b = np.array(", end="")
    print(f"{l.grads['bias'].tolist()}, dtype=np.float32)")
    print("expected_grad_w = np.array(")
    print(f"    {l.grads['weight'].tolist()}, dtype=np.float32)")
    print("expected_grad_x = np.array(")
    print(f"    {grad_x.tolist()}, dtype=np.float32)")
    print()
    print("assert (np.abs(l.grads['bias'] - expected_grad_b) < 1e-5).all()")
    print("assert (np.abs(l.grads['weight'] - expected_grad_w) < 1e-5).all()")
    print("assert (np.abs(grad_x - expected_grad_x) < 1e-5).all()")
    print("print('success!')")


def generate_maxpool_tests():
    print("\n# ================== MaxPool2D Layer Tests ==================")

    # Test case 1: Single channel with edge cases
    print("# Test case 1: Single channel with edge cases")
    x = np.array(
        [
            [
                [
                    [2.0, -1.0, 3.0, 0.5],
                    [-0.5, 1.2, -2.0, 1.5],
                    [0.0, -1.5, 2.5, -0.2],
                    [1.0, 0.5, -1.7, 1.0],
                ]
            ]
        ],
        dtype=np.float32,
    )
    upstream_grad = np.array([[[[1.0, -0.5], [0.3, 0.8]]]], dtype=np.float32)

    l = MaxPool2D(pool_size=(2, 2), stride=(2, 2))
    l.is_init = True
    y = l._forward(x)
    dx = l._backward(upstream_grad)

    print("x = np.array(")
    print(f"    {x.tolist()}, dtype=np.float32)")
    print("upstream_grad = np.array(")
    print(f"    {upstream_grad.tolist()}, dtype=np.float32)")
    print()
    print("l = MaxPool2D(pool_size=(2, 2), stride=(2, 2))")
    print("l.is_init = True")
    print("y = l._forward(x)")
    print("dx = l._backward(upstream_grad)")
    print()
    print("expected_dx = np.array(")
    print(f"    {dx.tolist()}, dtype=np.float32)")
    print()
    print("assert (np.abs(dx - expected_dx) < 1e-5).all()")
    print("print('success!')")

    # Test case 2: Multi-channel with overlapping windows
    print("\n# Test case 2: Multi-channel with overlapping windows")
    x = np.array(
        [
            [
                [
                    [1.0, -0.5, 2.0, 0.3, 1.2],
                    [-1.0, 0.8, -0.4, 1.5, -0.2],
                    [0.5, -1.2, 0.9, -0.8, 1.8],
                    [1.3, 0.9, -0.8, 1.1, -0.9],
                ],
                [
                    [0.6, -1.1, 0.8, -0.2, 1.4],
                    [-0.8, 1.2, -0.5, 0.9, -0.3],
                    [1.7, -0.6, 1.3, -0.4, 0.8],
                    [-0.9, 0.24, -1.5, 1.0, -0.1],
                ],
            ]
        ],
        dtype=np.float32,
    )

    upstream_grad = np.random.randn(1, 2, 2, 3).astype(np.float32)

    l = MaxPool2D(pool_size=(3, 3), stride=(2, 2))
    l.is_init = True
    y = l._forward(x)
    dx = l._backward(upstream_grad)

    print("x = np.array(")
    print(f"    {x.tolist()}, dtype=np.float32)")
    print("upstream_grad = np.array(")
    print(f"    {upstream_grad.tolist()}, dtype=np.float32)")
    print()
    print("l = MaxPool2D(pool_size=(3, 3), stride=(2, 2))")
    print("l.is_init = True")
    print("y = l._forward(x)")
    print("dx = l._backward(upstream_grad)")
    print()
    print("expected_dx = np.array(")
    print(f"    {dx.tolist()}, dtype=np.float32)")
    print()
    print("assert (np.abs(dx - expected_dx) < 1e-5).all()")
    print("print('success!')")


def generate_reshape_tests():
    print("\n# ================== Reshape Layer Tests ==================")

    # Test case 1: 4D to 2D (CNN to FC)
    print("# Test case 1: 4D to 2D (CNN to FC)")
    x = np.array(
        [
            [[[1.0, -0.5], [0.8, -1.24]], [[0.3, 0.7], [-0.93, 1.1]]],
            [[[-0.2, 0.6], [1.4, -0.8]], [[0.5, -1.0], [0.29, -0.4]]],
        ],
        dtype=np.float32,
    )

    upstream_grad = np.random.randn(2, 8).astype(np.float32)

    l = Reshape(-1)
    l.is_init = True
    y = l._forward(x)
    dx = l._backward(upstream_grad)

    print("x = np.array(")
    print(f"    {x.tolist()}, dtype=np.float32)")
    print("upstream_grad = np.array(")
    print(f"    {upstream_grad.tolist()}, dtype=np.float32)")
    print()
    print("l = Reshape(-1)")
    print("l.is_init = True")
    print("y = l._forward(x)")
    print("dx = l._backward(upstream_grad)")
    print()
    print("expected_dx = np.array(")
    print(f"    {dx.tolist()}, dtype=np.float32)")
    print()
    print("assert (np.abs(dx - expected_dx) < 1e-5).all()")
    print("print('success!')")


def generate_activation_tests():
    print("\n# ================== ReLU Layer Tests ==================")

    # Test case 1: Mix of positive, negative and zero values
    print("# Test case 1: Mix of positive, negative and zero values")
    x = np.array(
        [
            [-1.0, 2.0, 0.0, 4.0],  # Added zero
            [5.0, -6.0, 0.404, -8.0],  # Added zero
            [0.0, 10.0, -11.0, 12.0],  # Added zero
        ],
        dtype=np.float32,
    )

    l = ReLU()
    l.is_init = True
    y = l._forward(x)
    upstream_grad = np.random.randn(*x.shape).astype(np.float32)
    grad_x = l._backward(upstream_grad)

    print("x = np.array(")
    print(f"    {x.tolist()}, dtype=np.float32)")
    print("upstream_grad = np.array(")
    print(f"    {upstream_grad.tolist()}, dtype=np.float32)")
    print()
    print("l = ReLU()")
    print("l.is_init = True")
    print("y = l._forward(x)")
    print("grad_x = l._backward(upstream_grad)")
    print()
    print("expected_grad_x = np.array(")
    print(f"    {grad_x.tolist()}, dtype=np.float32)")
    print()
    print("assert (np.abs(grad_x - expected_grad_x) < 1e-5).all()")
    print("print('success!')")

    # Test case 2: Values around zero (numerical stability)
    print("\n# Test case 2: Values around zero and numerical stability")
    x = np.array(
        [[-1e-7, 1e-7, 0.0, 1e-6], [1e-5, -1e-5, 1e-4, -1e-4], [0.0, 0.04, -0.0, 0.0]],
        dtype=np.float32,
    )

    l = ReLU()
    l.is_init = True
    y = l._forward(x)
    upstream_grad = np.ones_like(x)  # Use ones to check exact zeros
    grad_x = l._backward(upstream_grad)

    print("x = np.array(")
    print(f"    {x.tolist()}, dtype=np.float32)")
    print("upstream_grad = np.array(")
    print(f"    {upstream_grad.tolist()}, dtype=np.float32)")
    print()
    print("l = ReLU()")
    print("l.is_init = True")
    print("y = l._forward(x)")
    print("grad_x = l._backward(upstream_grad)")
    print()
    print("expected_grad_x = np.array(")
    print(f"    {grad_x.tolist()}, dtype=np.float32)")
    print()
    print("assert (np.abs(grad_x - expected_grad_x) < 1e-5).all()")
    print("print('success!')")

    print("\n# ================== Tanh Layer Tests ==================")

    # Test case 1: Regular values
    print("# Test case 1: Mix of positive and negative values")
    x = np.array(
        [[-2.0, -1.0, 0.02, 1.0, 2.0], [-1.5, -0.65, 0.5, 1.5, 2.5]], dtype=np.float32
    )

    l = Tanh()
    l.is_init = True
    y = l._forward(x)
    upstream_grad = np.random.randn(*x.shape).astype(np.float32)
    grad_x = l._backward(upstream_grad)

    print("x = np.array(")
    print(f"    {x.tolist()}, dtype=np.float32)")
    print("upstream_grad = np.array(")
    print(f"    {upstream_grad.tolist()}, dtype=np.float32)")
    print()
    print("l = Tanh()")
    print("l.is_init = True")
    print("y = l._forward(x)")
    print("grad_x = l._backward(upstream_grad)")
    print()
    print("expected_grad_x = np.array(")
    print(f"    {grad_x.tolist()}, dtype=np.float32)")
    print()
    print("assert (np.abs(grad_x - expected_grad_x) < 1e-5).all()")
    print("print('success!')")

    # Test case 2: Large magnitude values
    print("\n# Test case 2: Large magnitude values")
    x = np.array(
        [[-10.0, -5.0, 0.4, 5.0, 10.0], [-7.5, -2.5, 2.5, 7.5, 12.5]], dtype=np.float32
    )

    l = Tanh()
    l.is_init = True
    y = l._forward(x)
    upstream_grad = np.random.randn(*x.shape).astype(np.float32)
    grad_x = l._backward(upstream_grad)

    print("x = np.array(")
    print(f"    {x.tolist()}, dtype=np.float32)")
    print("upstream_grad = np.array(")
    print(f"    {upstream_grad.tolist()}, dtype=np.float32)")
    print()
    print("l = Tanh()")
    print("l.is_init = True")
    print("y = l._forward(x)")
    print("grad_x = l._backward(upstream_grad)")
    print()
    print("expected_grad_x = np.array(")
    print(f"    {grad_x.tolist()}, dtype=np.float32)")
    print()
    print("assert (np.abs(grad_x - expected_grad_x) < 1e-5).all()")
    print("print('success!')")


def print_test_case(x, w, b, upstream_grad, layer, layer_name):
    print("x = np.array(")
    print(f"    {x.tolist()}, dtype=np.float32)")
    print("w = np.array(")
    print(f"    {w.tolist()}, dtype=np.float32)")
    print("b = np.array(", end="")
    print(f"{b.tolist()}, dtype=np.float32)")
    print("upstream_grad = np.array(")
    print(f"    {upstream_grad.tolist()}, dtype=np.float32)")
    print()
    print(f"l = {layer_name}")
    print("l.params['weight'] = w")
    print("l.params['bias'] = b")
    print("l.is_init = True")
    print("y = l._forward(x)")
    print("grad_x = l._backward(upstream_grad)")
    print()

    # Use the actual gradients computed by the layer
    print("expected_grad_b = np.array(", end="")
    print(f"{layer.grads['bias'].tolist()}, dtype=np.float32)")
    print("expected_grad_w = np.array(")
    print(f"    {layer.grads['weight'].tolist()}, dtype=np.float32)")
    print("expected_grad_x = np.array(")
    print(f"    {layer._backward(upstream_grad).tolist()}, dtype=np.float32)")
    print()
    print("assert (np.abs(l.grads['bias'] - expected_grad_b) < 1e-5).all()")
    print("assert (np.abs(l.grads['weight'] - expected_grad_w) < 1e-5).all()")
    print("assert (np.abs(grad_x - expected_grad_x) < 1e-5).all()")
    print("print('success!')")


def print_conv_test_case(x, w, b, upstream_grad, layer, layer_name):
    print("x = np.array(")
    print(f"    {x.tolist()}, dtype=np.float32)")
    print("w = np.array(")
    print(f"    {w.tolist()}, dtype=np.float32)")
    print("b = np.array(", end="")
    print(f"{b.tolist()}, dtype=np.float32)")
    print("upstream_grad = np.array(")
    print(f"    {upstream_grad.tolist()}, dtype=np.float32)")
    print()
    print(f"l = {layer_name}")
    print("l.params['weight'] = w")
    print("l.params['bias'] = b")
    print("l.is_init = True")
    print("y = l._forward(x)")
    print("grad_x = l._backward(upstream_grad)")
    print()

    # Use the actual gradients computed by the layer
    print("expected_grad_b = np.array(", end="")
    print(f"{layer.grads['bias'].tolist()}, dtype=np.float32)")
    print("expected_grad_w = np.array(")
    print(f"    {layer.grads['weight'].tolist()}, dtype=np.float32)")
    print("expected_grad_x = np.array(")
    print(f"    {layer._backward(upstream_grad).tolist()}, dtype=np.float32)")
    print()
    print("assert (np.abs(l.grads['bias'] - expected_grad_b) < 1e-5).all()")
    print("assert (np.abs(l.grads['weight'] - expected_grad_w) < 1e-5).all()")
    print("assert (np.abs(grad_x - expected_grad_x) < 1e-5).all()")
    print("print('success!')")


if __name__ == "__main__":
    # Generate all test cases
    generate_linear_tests()
    generate_conv2d_tests()
    generate_maxpool_tests()
    generate_reshape_tests()
    generate_activation_tests()
