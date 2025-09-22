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
To prove that the transformation $T: bb(R)^L rightarrow mathbb(R)^L$ defined by:
$
x_i = mu_i(x_{<i}) + exp(alpha_i(x_{<i})) * u_i quad text(for ) i = 1, 2, ..., L
$
is a valid normalizing flow, I need to verify three key properties:

// ## 1. Invertibility

// I need to show that given $\mathbf{x}$, we can uniquely recover $\mathbf{u}$.

// Rearranging the transformation equation:
// $$u_i = \frac{x_i - \mu_i(x_{<i})}{\exp(\alpha_i(x_{<i}))}$$

// We can sequentially recover each $u_i$:
// - For $i=1$, compute $u_1$ using $\mu_1$ and $\alpha_1$ (which depend on no previous variables)
// - For $i=2$, use the now-known $x_1$ to compute $\mu_2(x_1)$ and $\alpha_2(x_1)$, then recover $u_2$
// - Continue this process for all $i=1,2,...,L$

// Thus, $T$ is invertible.

// ## 2. Jacobian Determinant

// The Jacobian matrix $J$ has elements $J_{ij} = \frac{\partial x_i}{\partial u_j}$.

// Due to the autoregressive nature:
// - $\frac{\partial x_i}{\partial u_j} = 0$ for $j > i$ (making the Jacobian lower triangular)
// - $\frac{\partial x_i}{\partial u_i} = \exp(\alpha_i(x_{<i}))$

// For a triangular matrix, the determinant is the product of diagonal elements:
// $$\det(J) = \prod_{i=1}^{L} \frac{\partial x_i}{\partial u_i} = \prod_{i=1}^{L} \exp(\alpha_i(x_{<i})) = \exp\left(\sum_{i=1}^{L} \alpha_i(x_{<i})\right)$$

// ## 3. Change of Variables Formula

// For a valid normalizing flow, the probability densities must follow:
// $$p_X(\mathbf{x}) = p_U(T^{-1}(\mathbf{x})) \cdot \left|\det\left(\frac{\partial T^{-1}}{\partial \mathbf{x}}\right)\right|$$

// Let's verify this:

// For a standard Gaussian $u_i \sim \mathcal{N}(0,1)$, the PDF is:
// $$p_U(u_i) = \frac{1}{\sqrt{2\pi}}\exp\left(-\frac{u_i^2}{2}\right)$$

// For the conditional distribution in our model:
// $$p(x_i|x_{<i}) = \mathcal{N}(x_i|\mu_i(x_{<i}), \exp(2\alpha_i(x_{<i})))$$

// The PDF of this conditional is:
// $$p(x_i|x_{<i}) = \frac{1}{\sqrt{2\pi}\exp(\alpha_i(x_{<i}))}\exp\left(-\frac{(x_i-\mu_i(x_{<i}))^2}{2\exp(2\alpha_i(x_{<i}))}\right)$$

// Substituting $u_i = \frac{x_i - \mu_i(x_{<i})}{\exp(\alpha_i(x_{<i}))}$:
// $$p(x_i|x_{<i}) = \frac{1}{\sqrt{2\pi}\exp(\alpha_i(x_{<i}))}\exp\left(-\frac{u_i^2}{2}\right)$$

// Therefore:
// $$p(x_i|x_{<i}) = \frac{p_U(u_i)}{\exp(\alpha_i(x_{<i}))}$$

// Taking the product over all $i$:
// $$p(\mathbf{x}) = \prod_{i=1}^{L} p(x_i|x_{<i}) = \prod_{i=1}^{L} \frac{p_U(u_i)}{\exp(\alpha_i(x_{<i}))} = p_U(\mathbf{u}) \cdot \exp\left(-\sum_{i=1}^{L} \alpha_i(x_{<i})\right)$$

// This matches the change of variables formula since $\left|\det\left(\frac{\partial T^{-1}}{\partial \mathbf{x}}\right)\right| = \frac{1}{|\det(J)|} = \exp\left(-\sum_{i=1}^{L} \alpha_i(x_{<i})\right)$

// Therefore, the transformation $T$ is a valid normalizing flow.
