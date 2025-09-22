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
=== 1
A typical masked convolution might have a structure like:
```
1 1 1
1 1 0
0 0 0
```
Where 1 indicates connections that are allowed, and 0 indicates blocked connections. This particular mask (Type B) allows a pixel to see its upper neighbors, left neighbors, and itself, but not pixels to the right or below.

The sawtooth pattern emerges when multiple layers of masked convolutions are stacked.

- First layer receptive field: A pixel can only see neighboring pixels according to the mask (typically above and to the left)

- Stacking effect: As we add more layers, the receptive field grows recursively:

  - Each added layer allows the current pixel to see pixels that were in the receptive fields of its visible neighbors

  - This creates an expanding pattern that maintains the causal constraint


- Boundary formation: The boundary between the visible region (receptive field) and the blind spot follows a characteristic stair-step pattern that, at scale, forms the sawtooth shape



=== 2
The issue with PixelCNN's blind spot comes from its sawtooth-shaped receptive field, which prevents a pixel from seeing all previously generated pixels. Specifically, when generating a pixel at position $(i,j)$, it cannot access all pixels at positions $(i',j')$ where $i' < i$ or $(i' = i "and "j' < j)$ due to the limitation of the masked convolution.

We can propose a minimal modification using a two-stream approach similar to Gated PixelCNN but simplified:
- Vertical stream: captures dependencies from above
- Horizontal stream: captures dependencies from the left

This eliminates blind spots by ensuring each pixel can access all previously generated pixels.

Computation Process:

For each layer l, we maintain two feature maps: vertical ($v_l$) and horizontal ($h_l$).

Initialization:

Input image/feature map: $x$

$
v_0 = h_0 = x
$

Layer Computation (for layer $l$)

Vertical stream update:
m_v = [1 1 1]  (vertical mask allowing only top connections)
      [0 0 0]
      [0 0 0]

$v_l = "conv"(m_v · w_v, v_(l-1))$

Horizontal stream update:
m_h = [0 0 0]  (horizontal mask allowing only left connections)
      [1 1 0]
      [0 0 0]

$v_("l_to_h") = "conv"_"1x1"(v_l)$  (1×1 convolution to transfer information)

$h_l = "conv"(m_h · w_h, h_(l-1)) + v_("l_to_h")$

Final output (after L layers):
$y = "conv"_"1x1"(h_L)$


In this way:
- The vertical stream captures all information from above without any blind spots
- The horizontal stream captures information from the left
- The crucial connection is transferring vertical information to the horizontal stream at each layer
- This information flow ensures each pixel has access to all previously generated pixels

This maintains the autoregressive property because:
- The vertical mask ensures we only look at pixels above
- The horizontal mask ensures we only look at pixels to the left
- The information transfer between streams occurs at the current position, preserving causality

// To remove this blind spot while maintaining the autoregressive property, we can split the computation into vertical and horizontal components:

// 1. *Vertical stack* (processes information from above):
//    $ v = "conv"(m_v · w_v, x)$, where $m_v$ is a mask with 1's only in positions above the center:
//     ```
//     1 1 1
//     0 0 0
//     0 0 0
//     ```

// 2. Shift the vertical feature maps downward by one position:
//     $ v_"shifted" = "shift"_"down" (v)$

// 3. *Horizontal stack* (processes information from the left):
//    $ h = "conv"(m_h · w_h, x)$, where $m_h$ is a mask with 1's only in positions to the left of the center:
//     ```
//     0 0 0
//     1 0 0
//     0 0 0
//     ```

// 4. Combine the results:
//    $ y = v_"shifted" + h$

// This modification eliminates the blind spot by ensuring that information from all previously generated pixels can reach the current pixel. The vertical convolution captures information from pixels above, while the horizontal convolution captures information from pixels to the left. The shift operation ensures that the information from diagonal positions (which were in the blind spot) is properly propagated.

// The autoregressive property is maintained because each pixel still only depends on previously generated pixels (those above and to the left).




