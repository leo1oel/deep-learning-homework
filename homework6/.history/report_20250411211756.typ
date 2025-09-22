#import "template.typ": *
// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Deep Learning: Homework 5",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= Q & A
== Problem 1
Since $x' = x + u$ where $x ~ p_("data")(x)$ and $u ~ "Uniform"([0,1]^d)$, we can rewrite this as:
$
cal(L)(theta) = E_(x ~ p_("data")(x)) E_(u ~ "Uniform"([0,1]^d)) [log hat(p)(x + u)]
$

Now, looking at the definition of $p(x)$:
$
p(x) = integral_([0,1]^d) hat(p)(x + u) d u
$

This can be rewritten as an expectation:
$
p(x) = E_(u ~ "Uniform"([0,1]^d)) [hat(p)(x + u)]
$

Taking the logarithm of both sides:
$
log p(x) = log(E_(u ~ "Uniform"([0,1]^d)) [hat(p)(x + u)])
$

Since the logarithm is a concave function, we can apply Jensen's inequality:
$
log(E_(u ~ "Uniform"([0,1]^d)) [hat(p)(x + u)]) >= E_(u ~ "Uniform"([0,1]^d)) [log hat(p)(x + u)]
$

Therefore:
$
log p(x) >= E_(u ~ "Uniform"([0,1]^d)) [log hat(p)(x + u)]
$

Taking the expectation with respect to $p_("data")(x)$ on both sides:
$
E_(x ~ p_("data")(x)) [log p(x)] >= E_(x ~ p_("data")(x)) E_(u ~ "Uniform"([0,1]^d)) [log hat(p)(x + u)]
$

The right side is exactly our training objective $cal(L)(theta)$, so:
$
E_(x ~ p_("data")(x)) [log p(x)] >= cal(L)(theta)
$
== Problem 2
To prove that the transformation $T: bb(R)^L arrow.r bb(R)^L$ defined by:
$
x_i = mu_i (x_(<i)) + exp(alpha_i (x_(<i))) dot u_i quad "for" i = 1, 2, ..., L
$
is a valid normalizing flow, we need to verify three key properties:

1. Invertibility

We need to show that given $x$, we can uniquely recover $u$.

Rearranging the transformation equation:
$
u_i = (x_i - mu_i (x_(<i))) / exp(alpha_i (x_(<i)))
$

We can sequentially recover each $u_i$:
- For $i=1$, compute $u_1$ using $mu_1$ and $alpha_1$ (which depend on no previous variables)
- For $i=2$, use the now-known $x_1$ to compute $mu_2(x_1)$ and $alpha_2(x_1)$, then recover $u_2$
- Continue this process for all $i=1,2,...,L$

Thus, $T$ is invertible.

2. Jacobian Determinant

The Jacobian matrix $J$ has elements $J_(i j) = (partial x_i) / (partial u_j)$.

Due to the autoregressive nature:
- $(partial x_i) / (partial u_j) = 0$ for $j > i$ (making the Jacobian lower triangular)
- $(partial x_i) / (partial u_i) = exp(alpha_i (x_(<i)))$

For a triangular matrix, the determinant is the product of diagonal elements:
$
det(J) = product_(i=1)^L (partial x_i) / (partial u_i) = product_(i=1)^L exp(alpha_i (x_(<i))) = exp(sum_(i=1)^L alpha_i (x_(<i)))
$

3. Change of Variables Formula

For a valid normalizing flow, the probability densities must follow:
$
p_X (x) = p_U (T^(-1)(x)) dot abs(det((partial T^(-1)) / (partial x)))
$

Let's verify this:

For a standard Gaussian $u_i ~ cal(N)(0,1)$, the PDF is:
$
p_U (u_i) = 1 / sqrt(2 pi) exp(-u_i^2 / 2)
$

For the conditional distribution in our model:
$
p(x_i|x_(<i)) = cal(N)(x_i|mu_i (x_(<i)), exp(2alpha_i (x_(<i))))
$

The PDF of this conditional is:
$
p(x_i|x_(<i)) = 1 / (sqrt(2 pi) exp(alpha_i (x_(<i)))) exp(-(x_i - mu_i (x_(<i)))^2 / (2 exp(2 alpha_i (x_(<i)))))
$

Substituting $u_i = (x_i - mu_i (x_(<i))) / exp(alpha_i (x_(<i)))$:
$
p(x_i|x_(<i)) = 1 / (sqrt(2 pi) exp(alpha_i (x_(<i)))) exp(-u_i^2 / 2)
$

Therefore:
$
p(x_i|x_(<i)) = (p_U (u_i)) / exp(alpha_i (x_(<i)))
$

Taking the product over all $i$:
$
p(x) = product_(i=1)^L p(x_i|x_(<i)) = product_(i=1)^L (p_U (u_i)) / exp(alpha_i (x_(<i))) = p_U (u) dot exp(-sum_(i=1)^L alpha_i (x_(<i)))
$

This matches the change of variables formula since $abs(det((partial T^(-1)) / (partial x))) = 1 / abs(det(J)) = exp(-sum_(i=1)^L alpha_i (x_(<i)))$

Therefore, the transformation $T$ is a valid normalizing flow.

== Problem 3
The sawtooth-shaped receptive field in PixelCNN is a direct result of how masked convolution kernels constrain information flow. Let me explain why this pattern emerges:

// ## Masked Convolutions in PixelCNN

// PixelCNN generates images pixel by pixel in a specific order (typically left-to-right, top-to-bottom). For this autoregressive generation to work, each pixel can only depend on previously generated pixels, not future ones.

// Masked convolutions enforce this constraint by zeroing out specific weights in the convolution kernel:

// - **Type A mask** (first layer): Prevents a pixel from seeing itself or any future pixels
// - **Type B mask** (subsequent layers): Allows a pixel to see itself from previous layers and all prior pixels

// For a standard 3×3 kernel with raster scan ordering, these masks look like:
// ```
// Type A:        Type B:
// 1 1 1          1 1 1
// 1 0 0          1 1 0
// 0 0 0          0 0 0
// ```
// (where 1 = weight kept, 0 = masked/zeroed)

// ## Formation of the Sawtooth Pattern

// When stacking multiple layers with these masked convolutions:

// 1. Information can only flow from previous pixels (above and to the left)
// 2. The receptive field expands upward and leftward with each layer
// 3. The diagonal boundary forms because information can travel diagonally through intermediate pixels

// Looking at the diagram:
// - The arrows show the directions the receptive field can expand
// - The "blind spot" represents pixels that can never influence the current pixel, regardless of network depth
// - The sawtooth shape emerges from this fundamental constraint on information flow

// This distinctive pattern is unavoidable in PixelCNN's design and is a direct consequence of maintaining the autoregressive property while maximizing the context available for each pixel prediction.