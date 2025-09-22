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
== Problem 2


=== 1

We need to prove:
$
x_t = sqrt(overline(alpha)_t)x_0 + sqrt(1-overline(alpha)_t)epsilon, "where" epsilon ~ cal(N)(0, I)
$

We know that:
$
  x_t &= sqrt(alpha_t)x_(t-1) + sqrt(1-alpha_t)epsilon_(t-1) \
  &= sqrt(alpha_t)sqrt(alpha_(t-1))x_(t-2) + sqrt(alpha_t)sqrt(1-alpha_(t-1))epsilon_(t-2) + sqrt(1-alpha_t)epsilon_(t-1) \
$
Let $w = sqrt(alpha_t)sqrt(1-alpha_(t-1))epsilon_(t-2) + sqrt(1-alpha_t)epsilon_(t-1)$, the mean remains $0$ and the covariance matrix of $w$ is:
$
  E[w w^T] &= E[sqrt(alpha_t)sqrt(1-alpha_(t-1))epsilon_(t-2) epsilon_(t-2)^T sqrt(alpha_t)sqrt(1-alpha_(t-1))^T] + E[sqrt(1-alpha_t)epsilon_(t-1) epsilon_(t-1)^T sqrt(1-alpha_t)] \
  &= alpha_t (1-alpha_(t-1))E[epsilon_(t-2) epsilon_(t-2)^T] + (1-alpha_t)E[epsilon_(t-1) epsilon_(t-1)^T] \
  &= alpha_t (1-alpha_(t-1))I + (1-alpha_t)I \
  &= (1 - alpha_t alpha_(t-1))I
$
Thus, $w$ is a Gaussian random variable with mean $0$ and covariance matrix $(1 - alpha_t alpha_(t-1))I$.
$
  x_t &= sqrt(alpha_t alpha_(t-1))x_(t-2) + sqrt(1-alpha_t alpha_(t-1))epsilon_(t-2)\
  &= sqrt(alpha_t alpha_(t - 1) alpha_(t - 2))x_(t-3) + sqrt(1-alpha_t alpha_(t - 1) alpha_(t - 2))epsilon_(t-3) \
  &= ... \
  &= sqrt(overline(alpha)_t)x_0 + sqrt(1-overline(alpha)_t)epsilon_0
$
So we have proved that $x_t ~ cal(N)(sqrt(overline(alpha)_t)x_0, (1-overline(alpha)_t)I)$.
=== 2
$
  q(x_(t - 1) | x_t, x_0) = (q(x_t | x_(t - 1), x_0)q(x_(t - 1) | x_0)) / q(x_t | x_0)\
  = (cal(N)(x_t | sqrt(alpha_t)x_(t - 1), (1-alpha_t)I) cal(N)(x_(t - 1) | sqrt(overline(alpha)_(t - 1))x_0, (1-overline(alpha)_(t - 1))I)) / (cal(N)(x_t | sqrt(overline(alpha)_t)x_0, (1-overline(alpha)_t)I)) \
  prop exp(-1/2(x_t - sqrt(alpha_t)x_(t - 1))^2 / (1-alpha_t) - 1/2(x_(t - 1) - sqrt(overline(alpha)_(t - 1))x_0)^2 / (1-overline(alpha)_(t - 1)) + 1/2(x_t - sqrt(overline(alpha)_t)x_0)^2 / (1-overline(alpha)_t))
$
We let $x = x_t, y = x_(t - 1), z = x_0, a = alpha_t, b = overline(alpha)_(t - 1), c = overline(alpha)_t$, then we consider
$
  f(y) = -(x - sqrt(a)y)^2 / (2(1-a)) - (y - sqrt(b)z)^2 / (2(1-b)) + (x - sqrt(c)z)^2 / (2(1-c))
$
Let $f'(y) = 0$, we have
$
  y = ((1-b)sqrt(a))/(1 - a b) x + ((1-a)sqrt(b))/(1 - a b) z
$
Thus
$
tilde(mu)_t = ((1 - overline(alpha)_(t - 1)) sqrt(alpha_t))/(1 - alpha_t overline(alpha)_(t - 1)) x_t + ((1 - alpha_t) sqrt(overline(alpha)_(t - 1)))/(1 - alpha_t overline(alpha)_(t - 1)) x_0 = ((1 - overline(alpha)_(t - 1)) sqrt(alpha_t))/(1 - overline(alpha)_(t)) x_t + ((1 - alpha_t) sqrt(overline(alpha)_(t - 1)))/(1 - overline(alpha)_(t)) x_0
$
We also know that
$
  x_t = sqrt(overline(alpha)_t)x_0 + sqrt(1-overline(alpha)_t)epsilon_0
$
So we have
$
  tilde(mu)_t &= ((1 - overline(alpha)_(t - 1)) sqrt(alpha_t) x_t +  (1 - alpha_t) sqrt(overline(alpha)_(t - 1)) (x_t - sqrt(1-overline(alpha)_t)epsilon_0)/sqrt(overline(alpha)_t))/(1 - overline(alpha)_(t)) \
&= ((1 - overline(alpha)_(t - 1)) sqrt(alpha_t) + (1 - alpha_t) sqrt(overline(alpha)_(t - 1))/sqrt(overline(alpha)_t))/(1 - overline(alpha)_(t)) x_t - (1 - alpha_t) sqrt(overline(alpha)_(t - 1)) sqrt(1-overline(alpha)_t)/((1 - overline(alpha)_(t)) sqrt(overline(alpha)_t)) epsilon_0 \
&= 1/(sqrt(alpha_t)) x_t - (1 - alpha_t)/(sqrt(1 - overline(alpha)_t) sqrt(alpha_t)) epsilon_0 \
&= 1/(sqrt(alpha_t)) (x_t - (1-alpha_t)/sqrt(1-overline(alpha)_t)epsilon_0)
$
=== 3
Since
$
  -log p_theta (x_0) <= - log p_theta (x_0) + D_("KL")(q(x_(1:T)|x_0)||p_theta (x_(1:T)|x_0))
$
Take expectation on both sides, we have
$
  E_(q(x_0))[-log p_theta (x_0)] <= E_(q(x_0))[-log p_theta (x_0) + D_("KL")(q(x_(1:T)|x_0)||p_theta (x_(1:T)|x_0))]
$
RHS is
$
  E_(q(x_0))[-log p_theta (x_0) + D_("KL")(q(x_(1:T)|x_0)||p_theta (x_(1:T)|x_0))] = E_(q(x_0))[- log p_theta (x_0) + E_(q(x_(1:T)|x_0))[log (q(x_(1:T)|x_0))/(p_theta (x_(1:T)|x_0))]]\
  = E_(q(x_(0:T)))[- log p_theta (x_0)] + E_(q(x_0))[E_(q(x_(1:T)|x_0))[log (q(x_(1:T)|x_0))/(p_theta (x_(1:T)|x_0))]] \
  = E_(q(x_(0:T)))[- log p_theta (x_0) + log (q(x_(1:T)|x_0))/(p_theta (x_(1:T)|x_0))]\
  = E_(q(x_(0:T)))[log (q(x_(1:T)|x_0))/(p_theta (x_(0:T)))]\
$
Thus
$
  E_(q(x_(0:T)))[log (q(x_(1:T)|x_0))/(p_theta (x_(0:T)))] >= - E_(q(x_0))[log p_theta (x_0)]
$
For the second part, we have
$
E_q [log (q(x_(1:T)|x_0))/(p_theta (x_(0:T)))] & = E_q [- log frac(p_theta (x_(0:T)), q(x_(1:T)|x_0))] \
& = E_q [- log p(x_T) - sum_(t>=1) log frac(p_theta (x_(t-1)|x_t), q(x_t|x_(t-1)))] \
& = E_q [- log p(x_T) - sum_(t>1) log (frac(p_theta (x_(t-1)|x_t), q(x_(t-1)|x_t, x_0)) dot frac(q(x_(t-1)|x_0), q(x_t|x_0))) - log frac(p_theta (x_0|x_1), q(x_1|x_0))] \
& = E_q [- log frac(p(x_T), q(x_T|x_0)) - sum_(t>1) log frac(p_theta (x_(t-1)|x_t), q(x_(t-1)|x_t, x_0)) - log p_theta (x_0|x_1)] \
& = E_q [ D_"KL" (q(x_T|x_0) || p(x_T)) + sum_(t>1) D_"KL" (q(x_(t-1)|x_t, x_0) || p_theta (x_(t-1)|x_t)) - log p_theta (x_0|x_1) ]
$
=== 4
$
  L_t &= E_(x_0, epsilon) [1/(2 norm(Sigma_theta)_2^2) norm(tilde(mu)_t (x_t, x_0) - mu_theta (x_t, t))^2]\
  &= E_(x_0, epsilon) [1/(2 norm(Sigma_theta)_2^2) 1/alpha_t norm(x_t - (1-alpha_t)/sqrt(1-overline(alpha)_t)epsilon - (x_t - (1 - alpha_t)/sqrt(1 - overline(alpha)_(t-1)) epsilon_theta (x_t, t)))^2]\
  &= E_(x_0, epsilon) [1/(2 norm(Sigma_theta)_2^2) 1/alpha_t (1 - alpha_t)^2/(1 - overline(alpha)_(t-1)) norm(epsilon -  epsilon_theta (x_t, t))^2]\
  &= E_(x_0, epsilon) [(1 - alpha_t)^2/(2 alpha_t (1 - overline(alpha)_(t-1)) norm(Sigma_theta)_2^2) norm(epsilon -  epsilon_theta (sqrt(overline(alpha)_t)x_0 + sqrt(1 - overline(alpha)_t)epsilon_t, t))^2]\
$
== Problem 3

$
F(p_(text("data"))||p_(theta)) = frac(1, 2) E_(x ~ p_(text("data"))) [norm(nabla_x log p_(text("data"))(x) - nabla_x log p_(theta)(x))_2^2]
$

$
  norm(nabla_x log p_(text("data"))(x) - nabla_x log p_(theta)(x))_2^2 = norm(nabla_x log p_(text("data"))(x))_2^2 - 2 angle.l nabla_x log p_(text("data"))(x), nabla_x log p_(theta)(x) angle.r + norm(nabla_x log p_(theta)(x))_2^2
$

Substituting this expansion into the Fisher divergence:
$
  F(p_(text("data"))||p_(theta)) = frac(1, 2) E_(x ~ p_(text("data"))) [norm(nabla_x log p_(text("data"))(x))_2^2 - 2 angle.l nabla_x log p_(text("data"))(x), nabla_x log p_(theta)(x) angle.r + norm(nabla_x log p_(theta)(x))_2^2]
$

The first term, $frac(1, 2) E_(x ~ p_(text("data"))) [norm(nabla_x log p_(text("data"))(x))_2^2]$, depends only on $p_(text("data"))$ and not on $p_(theta)$, so it can be treated as a constant with respect to $p_(theta)$.

Since $nabla_x log p_(text("data"))(x) = frac(nabla_x p_(text("data"))(x), p_(text("data"))(x))$, this expectation can be rewritten as:
$
  E_(x ~ p_(text("data"))) [angle.l nabla_x log p_(text("data"))(x), nabla_x log p_(theta)(x) angle.r] = integral angle.l nabla_x log p_(text("data"))(x), nabla_x log p_(theta)(x) angle.r p_(text("data"))(x) d x\
   = integral angle.l nabla_x p_(text("data"))(x), nabla_x log p_(theta)(x) angle.r d x
$

Using the divergence theorem and the product rule for the divergence (assuming boundary terms vanish for well-behaved probability distributions):
$
  nabla_x dot.c (p_(text("data"))(x) nabla_x log p_(theta)(x)) = nabla_x p_(text("data"))(x) dot.c nabla_x log p_(theta)(x) + p_(text("data"))(x) nabla_x dot.c (nabla_x log p_(theta)(x))
$

Integrating over all space and noting that the boundary term vanishes:
$
  integral nabla_x p_(text("data"))(x) dot.c nabla_x log p_(theta)(x) d x = - integral p_(text("data"))(x) nabla_x dot.c (nabla_x log p_(theta)(x)) d x
$

Since $nabla_x dot.c (nabla_x log p_(theta)(x)) = nabla_x^2 log p_(theta)(x) = text(tr)(nabla_x^2 log p_(theta)(x))$, we have:
$
  integral nabla_x p_(text("data"))(x) dot.c nabla_x log p_(theta)(x) d x = - integral p_(text("data"))(x) text(tr)(nabla_x^2 log p_(theta)(x)) d x
$

Therefore:
$
  E_(x ~ p_(text("data"))) [angle.l nabla_x log p_(text("data"))(x), nabla_x log p_(theta)(x) angle.r] = - E_(x ~ p_(text("data"))) [text(tr)(nabla_x^2 log p_(theta)(x))]
$

Substituting this result back into our Fisher divergence expression:
$
  F(p_(text("data"))||p_(theta)) = text("Const.") + E_(x ~ p_(text("data"))) [text(tr)(nabla_x^2 log p_(theta)(x))] + frac(1, 2) E_(x ~ p_(text("data"))) [norm(nabla_x log p_(theta)(x))_2^2]
$

Rearranging:
$
  F(p_(text("data"))||p_(theta)) = E_(p_(text("data"))) [frac(1, 2) norm(nabla_x log p_(theta)(x))_2^2 + text(tr)(nabla_x^2 log p_(theta)(x))] + text("Const.")
$

== Problem 4
Let's start by establishing the relationship between the marginal distribution $q_sigma (tilde(x))$ and the conditional distribution $q_sigma (tilde(x)|x)$.

By the law of total probability, we can express the marginal as:
$
  q_sigma (tilde(x)) = integral p_(text("data"))(x) q_sigma (tilde(x)|x) d x
$

// Now, let's find the relationship between the score function of the marginal $\nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}})$ and the score function of the conditional $\nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}}|\mathbf{x})$.

// Taking the gradient of the marginal with respect to $\tilde{\mathbf{x}}$:
// $$\nabla_{\tilde{\mathbf{x}}} q_\sigma(\tilde{\mathbf{x}}) = \nabla_{\tilde{\mathbf{x}}} \int p_{\text{data}}(\mathbf{x}) q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) d\mathbf{x}$$

// Under suitable regularity conditions, we can interchange the gradient and integral:
// $$\nabla_{\tilde{\mathbf{x}}} q_\sigma(\tilde{\mathbf{x}}) = \int p_{\text{data}}(\mathbf{x}) \nabla_{\tilde{\mathbf{x}}} q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) d\mathbf{x}$$

// Using the identity $\nabla_{\tilde{\mathbf{x}}} q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) = q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) \nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}}|\mathbf{x})$:
// $$\nabla_{\tilde{\mathbf{x}}} q_\sigma(\tilde{\mathbf{x}}) = \int p_{\text{data}}(\mathbf{x}) q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) \nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) d\mathbf{x}$$

// The score function of the marginal is:
// $$\nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}}) = \frac{\nabla_{\tilde{\mathbf{x}}} q_\sigma(\tilde{\mathbf{x}})}{q_\sigma(\tilde{\mathbf{x}})}$$

// Substituting our expression for $\nabla_{\tilde{\mathbf{x}}} q_\sigma(\tilde{\mathbf{x}})$:
// $$\nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}}) = \frac{\int p_{\text{data}}(\mathbf{x}) q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) \nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) d\mathbf{x}}{q_\sigma(\tilde{\mathbf{x}})}$$

// Now let's substitute this into the LHS of our target equation (11):
// $$\int q_\sigma(\tilde{\mathbf{x}}) \nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}})^{\top} s_\theta(\tilde{\mathbf{x}}) d\tilde{\mathbf{x}}$$

// $$= \int q_\sigma(\tilde{\mathbf{x}}) \left(\frac{\int p_{\text{data}}(\mathbf{x}) q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) \nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) d\mathbf{x}}{q_\sigma(\tilde{\mathbf{x}})}\right)^{\top} s_\theta(\tilde{\mathbf{x}}) d\tilde{\mathbf{x}}$$

// The $q_\sigma(\tilde{\mathbf{x}})$ in the numerator and denominator cancel:
// $$= \int \left(\int p_{\text{data}}(\mathbf{x}) q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) \nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) d\mathbf{x}\right)^{\top} s_\theta(\tilde{\mathbf{x}}) d\tilde{\mathbf{x}}$$

// Using the linearity of the transpose operation:
// $$= \int \left(\int p_{\text{data}}(\mathbf{x}) q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) \nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}}|\mathbf{x})^{\top} d\mathbf{x}\right) s_\theta(\tilde{\mathbf{x}}) d\tilde{\mathbf{x}}$$

// By Fubini's theorem, we can interchange the order of integration:
// $$= \int p_{\text{data}}(\mathbf{x}) \left(\int q_\sigma(\tilde{\mathbf{x}}|\mathbf{x}) \nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}}|\mathbf{x})^{\top} s_\theta(\tilde{\mathbf{x}}) d\tilde{\mathbf{x}}\right) d\mathbf{x}$$

// This is exactly the expectation in equation (12):
// $$= E_{\mathbf{x}\sim p_{\text{data}}(\mathbf{x}), \tilde{\mathbf{x}}\sim q_\sigma(\tilde{\mathbf{x}}|\mathbf{x})}[\nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}}|\mathbf{x})^{\top} s_\theta(\tilde{\mathbf{x}})]$$

// Therefore, we have proved that the objective in equation (11) can be rewritten as equation (12).
== Problem 5
The diffusion process in DDPM can be used to approximate the score function in NCSN through their mathematical equivalence. Here's how:

In DDPM, the forward diffusion process gradually adds Gaussian noise to data:
$
  x_t = sqrt(alpha_t)x_0 + sqrt(1-alpha_t)epsilon, "where" epsilon ~ cal(N)(0, I)
$
$
  alpha_t = product_(i=1)^t (1-beta_i)
$
with $beta_t$ being the noise schedule

The score function of the perturbed data distribution $p(x_t)$ can be expressed as:
$
  nabla_(x_t) log p(x_t) = -1/sqrt(1-alpha_t) dot epsilon
$

DDPM's reverse process learns to predict the noise $epsilon$ added to obtain $x_t$. The denoising model $epsilon_theta (x_t,t)$ essentially approximates this noise.

Therefore, the score function can be approximated as:
$
  s_theta (x_t,t) approx -1/sqrt(1-alpha_t) dot epsilon_theta (x_t,t)
$

This means DDPM's noise prediction objective directly translates to score estimation in NCSN. The time-dependent noise levels in DDPM's diffusion process correspond to different noise scales in NCSN, allowing for consistent score estimation across various perturbation magnitudes.
== Acknowledgement

- _Tutorial on Diffusion Models for Imaging and Vision_ by Stanley Chan
- Jonathan Ho, Ajay Jain, and Pieter Abbeel. _Denoising diffusion probabilistic models_, 2020.
