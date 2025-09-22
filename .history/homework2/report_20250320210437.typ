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
cal(L)(q, lambda) &= EE_(z ~ q)[log (p_(theta^t)(x, z))/q(z)] - lambda(EE_(z ~ q)[q(z)] - 1) \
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

For a d-dimensional Gaussian with mean $mu$ and covariance matrix $Sigma$, the probability density function is:

$
p(x) = 1/((2pi)^(d/2)|Sigma|^(1/2)) exp(-1/2(x-mu)^T Sigma^(-1)(x-mu))
$

So for our two distributions $cal(N)_0(mu_0, Sigma_0)$ and $cal(N)_1(mu_1, Sigma_1)$:

$
p_0(x) = 1/((2pi)^(d/2)|Sigma_0|^(1/2)) exp(-1/2(x-mu_0)^T Sigma_0^(-1)(x-mu_0))
$

$
p_1(x) = 1/((2pi)^(d/2)|Sigma_1|^(1/2)) exp(-1/2(x-mu_1)^T Sigma_1^(-1)(x-mu_1))
$

Substituting and simplifying:

$
log (p_0(x))/(p_1(x)) = 1/2 log (|Sigma_1|)/(|Sigma_0|) - 1/2 (x-mu_0)^T Sigma_0^(-1)(x-mu_0) + 1/2 (x-mu_1)^T Sigma_1^(-1)(x-mu_1)
$

Now we need to compute the expected value of this expression with respect to $p_0(x)$:

$
text("KL")(cal(N)_0 | cal(N)_1) = EE_(x ~ p_0)[log (p_0(x))/(p_1(x))]
$
We prove a lemma first:

$
EE_(x ~ cal(N)(mu, Sigma))[(x-m)^T A(x-m)] = (mu - m)^T A(mu - m) + tr(A Sigma)
$

Proof:
$
EE_(x ~ cal(N)(mu, Sigma))[(x-m)^T A(x-m)] = EE_(x ~ cal(N)(mu, Sigma))[tr((x-m)^T A(x-m))] \
= EE_(x ~ cal(N)(mu, Sigma))[tr(A (x-m)(x-m)^T)] \
= tr(A EE_(x ~ cal(N)(mu, Sigma))[(x-m)(x-m)^T]) \
= tr(A EE_(x ~ cal(N)(mu - m, Sigma))[x x^T])
$
Since $"Cov"(x, x^T) = EE[x x^T] - EE[x] EE[x^T]$, we have:
$
tr(A EE_(x ~ cal(N)(mu - m, Sigma))[x x^T]) = tr(A (Sigma + (mu - m)(mu - m)^T)) \
= tr(A Sigma) + tr(A (mu - m)(mu - m)^T) \
= tr(A Sigma) + (mu - m)^T A (mu - m)
$

Back to the original problem, we have:

$
text("KL")(cal(N)_0 | cal(N)_1) = 1/2 log (|Sigma_1|)/(|Sigma_0|) - 1/2 (tr(Sigma_0^(-1) Sigma_0) + 0) + 1/2 (tr(Sigma_1^(-1) Sigma_0) + (mu_0 - mu_1)^T Sigma_1^(-1) (mu_0 - mu_1)) \
= 1/2 (log (|Sigma_1|)/(|Sigma_0|) + tr(Sigma_1^(-1) Sigma_0) + (mu_1 - mu_0)^T Sigma_1^(-1) (mu_1 - mu_0) - d)
$
=== 2
Let's denote the convex combinations as:
- $p_lambda = lambda p_1 + (1 - lambda) p_2$
- $q_lambda = lambda q_1 + (1 - lambda) q_2$

The core of this proof involves showing that the function $r(p,q) = p log(p/q)$ is jointly convex in $(p,q)$ for $p,q > 0$.

Consider the function $phi(t) = t log(t)$ for $t > 0$.
The function $r(p,q)$ can be written as:
$
r(p,q) = p log(p/q) = q  phi(p/q)
$

// ## Step 4: Using the perspective transformation

// I'll use the perspective transformation approach. Consider the function $\phi(t) = t \log(t)$ for $t > 0$.

// The function $r(p,q)$ can be written as:
// $$r(p,q) = p \log\left(\frac{p}{q}\right) = q \cdot \phi\left(\frac{p}{q}\right)$$

// This is the perspective transformation of $\phi$.

// ## Step 5: Verifying convexity of $\phi(t)$

// The function $\phi(t) = t \log(t)$ is strictly convex for $t > 0$. We can verify this by calculating its second derivative:
// $$\phi'(t) = \log(t) + 1$$
// $$\phi''(t) = \frac{1}{t} > 0 \text{ for } t > 0$$

// Since $\phi''(t) > 0$ for all $t > 0$, the function $\phi(t)$ is strictly convex.

// ## Step 6: Applying the perspective principle

// A fundamental result in convex analysis states that if $\phi$ is convex, then its perspective function $q \cdot \phi\left(\frac{p}{q}\right)$ is jointly convex in $(p,q)$ for $q > 0$.

// Therefore, $r(p,q) = p \log\left(\frac{p}{q}\right)$ is jointly convex in $(p,q)$.

// ## Step 7: Proving the main inequality

// Given the joint convexity of $r(p,q)$, for any $i$ and any $\lambda \in [0, 1]$:

// $$r(\lambda p_1(i) + (1 - \lambda)p_2(i), \lambda q_1(i) + (1 - \lambda)q_2(i)) \leq \lambda r(p_1(i), q_1(i)) + (1 - \lambda)r(p_2(i), q_2(i))$$

// Expanding this in terms of our function:

// $$(\lambda p_1(i) + (1 - \lambda)p_2(i)) \log\left(\frac{\lambda p_1(i) + (1 - \lambda)p_2(i)}{\lambda q_1(i) + (1 - \lambda)q_2(i)}\right)$$
// $$\leq \lambda p_1(i) \log\left(\frac{p_1(i)}{q_1(i)}\right) + (1 - \lambda)p_2(i) \log\left(\frac{p_2(i)}{q_2(i)}\right)$$

// ## Step 8: Summing over all elements

// Summing the inequality from Step 7 over all $i$ from 1 to $n$:

// $$\sum_{i=1}^{n} (\lambda p_1(i) + (1 - \lambda)p_2(i)) \log\left(\frac{\lambda p_1(i) + (1 - \lambda)p_2(i)}{\lambda q_1(i) + (1 - \lambda)q_2(i)}\right)$$
// $$\leq \lambda \sum_{i=1}^{n} p_1(i) \log\left(\frac{p_1(i)}{q_1(i)}\right) + (1 - \lambda) \sum_{i=1}^{n} p_2(i) \log\left(\frac{p_2(i)}{q_2(i)}\right)$$

// By the definition of KL divergence, this is precisely:

// $$\text{KL}(\lambda p_1 + (1 - \lambda)p_2 \parallel \lambda q_1 + (1 - \lambda)q_2) \leq \lambda \text{KL}(p_1 \parallel q_1) + (1 - \lambda) \text{KL}(p_2 \parallel q_2)$$

// Which is what we wanted to prove.

// This property demonstrates that the KL divergence is jointly convex in its arguments, an important result in information theory with applications in optimization, statistical inference, and machine learning.
=== 3

=== 4

== Problem 7
