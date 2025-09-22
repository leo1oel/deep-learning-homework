#import "template.typ": *

// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Deep Learning: Homework 3",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= Q & A
== Problem 5
Let's prove that the given optimization process is equivalent to the standard Expectation-Maximization algorithm.

=== Analysis of the E-step
We need to find $q^t = arg max_q F(theta^t, q)$. Let's expand $F(theta^t, q)$:

$
F(theta^t, q) &= EE_(z ~ q)[log p_(theta^t)(x, z)] + H(q) \
&= EE_(z ~ q)[log p_(theta^t)(x, z)] - EE_(z ~ q)[log q(z)] \
&= EE_(z ~ q)[log p_(theta^t)(x, z) - log q(z)] \
&= EE_(z ~ q)[log (p_(theta^t)(x, z))/q(z)]
$

To maximize $F(theta^t, q)$, we need to find the optimal distribution $q$. Using the method of Lagrange multipliers:

$
L(q, lambda) &= EE_(z ~ q)[log (p_(theta^t)(x, z))/q(z)] - lambda(EE_(z ~ q)[q(z)] - 1) \
$
Taking the derivative with respect to $q(z)$ and setting it to zero:

$
(partial L)/(partial q(z)) &= log (p_(theta^t)(x, z))/q(z) - 1 - lambda = 0 \
$
Solving for $q(z)$:

$
q(z) &= (p_(theta^t)(x, z))/e^(1+lambda) \
$

Since $sum_z q(z) = 1$, we can determine:

$
e^(1+lambda) = sum_z p_(theta^t)(x, z) = p_(theta^t)(x)
$

Therefore:

$
q^t (z) = (p_(theta^t)(x, z))/(p_(theta^t)(x)) = p(z|x, theta^t)
$

This shows that the optimal distribution $q^t$ obtained in the E-step is precisely the posterior distribution of the latent variables $z$ given the current parameter estimates $theta^t$, which aligns with the standard EM algorithm's E-step.

=== Analysis of the M-step

In the M-step, we fix $q = q^t = p(z|x, theta^t)$ and maximize $F(theta, q^t)$ with respect to $theta$:

$
F(theta, q^t) = EE_(z ~ q^t)[log p_(theta)(x, z)] + H(q^t)
$

Since $H(q^t)$ is independent of $theta$, it can be treated as a constant during the maximization. Therefore, the M-step simplifies to:

$
theta^(t+1) = arg max_theta EE_(z ~ p(z|x, theta^t))[log p_(theta)(x, z)]
$

This is exactly the same as the M-step in the standard EM algorithm, which maximizes the Q-function:

$
theta^(t+1) = arg max_theta Q(theta, theta^t)
$

Therefore, the optimization process described in the problem is indeed equivalent to the EM algorithm.

== Problem 6
=== 1
The Kullback-Leibler divergence between two probability distributions with densities $p_0(x)$ and $p_1(x)$ is defined as:

$
text("KL")(cal(N)_0 | cal(N)_1) = integral p_0(x) log (p_0(x))/(p_1(x)) d x
$

// ## The Gaussian Probability Density Functions

// For a d-dimensional Gaussian with mean $\mu$ and covariance matrix $\Sigma$, the probability density function is:

// $$p(x) = \frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}} \exp\left(-\frac{1}{2}(x-\mu)^T\Sigma^{-1}(x-\mu)\right)$$

// So for our two distributions $\mathcal{N}_0(\mu_0, \Sigma_0)$ and $\mathcal{N}_1(\mu_1, \Sigma_1)$:

// $$p_0(x) = \frac{1}{(2\pi)^{d/2}|\Sigma_0|^{1/2}} \exp\left(-\frac{1}{2}(x-\mu_0)^T\Sigma_0^{-1}(x-\mu_0)\right)$$

// $$p_1(x) = \frac{1}{(2\pi)^{d/2}|\Sigma_1|^{1/2}} \exp\left(-\frac{1}{2}(x-\mu_1)^T\Sigma_1^{-1}(x-\mu_1)\right)$$

// ## Computing the Log Ratio

// Taking the logarithm of the ratio:

// $$\log \frac{p_0(x)}{p_1(x)} = \log p_0(x) - \log p_1(x)$$

// Substituting and simplifying:

// $$\log \frac{p_0(x)}{p_1(x)} = \frac{1}{2}\log\frac{|\Sigma_1|}{|\Sigma_0|} - \frac{1}{2}(x-\mu_0)^T\Sigma_0^{-1}(x-\mu_0) + \frac{1}{2}(x-\mu_1)^T\Sigma_1^{-1}(x-\mu_1)$$

// ## Taking the Expected Value

// Now we need to compute the expected value of this expression with respect to $p_0(x)$:

// $$\text{KL}(\mathcal{N}_0 \| \mathcal{N}_1) = \mathbb{E}_{x \sim p_0} \left[ \log \frac{p_0(x)}{p_1(x)} \right]$$

// Let's tackle each term:

// 1. The first term $\frac{1}{2}\log\frac{|\Sigma_1|}{|\Sigma_0|}$ is constant, so its expectation is itself.

// 2. For the second term, we know that if $x \sim \mathcal{N}(\mu, \Sigma)$, then $\mathbb{E}[(x-\mu)^T\Sigma^{-1}(x-\mu)] = d$. Therefore:
//    $$\mathbb{E}_{x \sim p_0}[(x-\mu_0)^T\Sigma_0^{-1}(x-\mu_0)] = d$$
//    So the contribution of this term is $-\frac{d}{2}$.

// 3. For the third term, let's expand $(x-\mu_1)$ as $(x-\mu_0) + (\mu_0-\mu_1)$:
//    $$(x-\mu_1)^T\Sigma_1^{-1}(x-\mu_1) = ((x-\mu_0) + (\mu_0-\mu_1))^T\Sigma_1^{-1}((x-\mu_0) + (\mu_0-\mu_1))$$

//    Expanding this expression:
//    $$(x-\mu_1)^T\Sigma_1^{-1}(x-\mu_1) = (x-\mu_0)^T\Sigma_1^{-1}(x-\mu_0) + 2(x-\mu_0)^T\Sigma_1^{-1}(\mu_0-\mu_1) + (\mu_0-\mu_1)^T\Sigma_1^{-1}(\mu_0-\mu_1)$$

//    Taking the expectation term by term:
   
//    - $\mathbb{E}_{x \sim p_0}[(x-\mu_0)^T\Sigma_1^{-1}(x-\mu_0)] = \text{tr}(\Sigma_1^{-1}\Sigma_0)$, using the property that $\mathbb{E}[(x-\mu)^T A (x-\mu)] = \text{tr}(A\Sigma)$ for $x \sim \mathcal{N}(\mu, \Sigma)$.
   
//    - $\mathbb{E}_{x \sim p_0}[(x-\mu_0)^T\Sigma_1^{-1}(\mu_0-\mu_1)] = 0$, since $\mathbb{E}_{x \sim p_0}[x-\mu_0] = 0$.
   
//    - $(\mu_0-\mu_1)^T\Sigma_1^{-1}(\mu_0-\mu_1)$ is constant, so its expectation is itself.

//    So the contribution of the third term is $\frac{1}{2}\text{tr}(\Sigma_1^{-1}\Sigma_0) + \frac{1}{2}(\mu_0-\mu_1)^T\Sigma_1^{-1}(\mu_0-\mu_1)$.

// ## Combining All Terms

// Combining all three terms:

// $$\text{KL}(\mathcal{N}_0 \| \mathcal{N}_1) = \frac{1}{2}\log\frac{|\Sigma_1|}{|\Sigma_0|} - \frac{d}{2} + \frac{1}{2}\text{tr}(\Sigma_1^{-1}\Sigma_0) + \frac{1}{2}(\mu_0-\mu_1)^T\Sigma_1^{-1}(\mu_0-\mu_1)$$

// Rearranging:

// $$\text{KL}(\mathcal{N}_0 \| \mathcal{N}_1) = \frac{1}{2} \left\{ \text{tr}(\Sigma_1^{-1}\Sigma_0) + (\mu_0-\mu_1)^T\Sigma_1^{-1}(\mu_0-\mu_1) - d + \log\frac{|\Sigma_1|}{|\Sigma_0|} \right\}$$

// Finally, note that for any symmetric matrix $A$ and vectors $u,v$:
// $$(-u)^T A (-v) = u^T A v$$

// Therefore:
// $$(\mu_0-\mu_1)^T\Sigma_1^{-1}(\mu_0-\mu_1) = (\mu_1-\mu_0)^T\Sigma_1^{-1}(\mu_1-\mu_0)$$

// This gives us our final result:

// $$\text{KL}(\mathcal{N}_0 \| \mathcal{N}_1) = \frac{1}{2} \left\{ \text{tr} \left(\Sigma_1^{-1}\Sigma_0\right) + (\mu_1 - \mu_0)^T\Sigma_1^{-1}(\mu_1 - \mu_0) - d + \log \frac{|\Sigma_1|}{|\Sigma_0|} \right\}$$

// Which matches the expression we wanted to prove.
=== 2

=== 3

=== 4

== Problem 7
