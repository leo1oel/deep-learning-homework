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
Proof: Equivalence of the Optimization Process to the EM Algorithm

Let's prove that the given optimization process is equivalent to the standard Expectation-Maximization algorithm. This proof will provide insight into the variational interpretation of EM.

// ## The Standard EM Algorithm

// The standard EM algorithm consists of two iterative steps:

// **E-step**: Compute the Q-function, which is the expected value of the complete-data log-likelihood with respect to the posterior distribution of the latent variables given the current parameter estimates:
// $$Q(\theta, \theta^{(t)}) = \mathbb{E}_{z \sim p(z|x, \theta^{(t)})}[\log p_\theta(x, z)]$$

// **M-step**: Find the parameter values that maximize the Q-function:
// $$\theta^{(t+1)} = \arg\max_\theta Q(\theta, \theta^{(t)})$$

// ## The Given Optimization Process

// The problem presents the following function:
// $$F(\theta, q) = \mathbb{E}_{z \sim q}[\log p_\theta(x, z)] + H(q)$$

// where $H(q)$ is the Shannon entropy of distribution $q$:
// $$H(q) = -\mathbb{E}_{z \sim q}[\log q(z)]$$

// The optimization process alternates between:

// **E-step**: $q^{(t)} = \arg\max_q F(\theta^{(t)}, q)$

// **M-step**: $\theta^{(t+1)} = \arg\max_\theta F(\theta, q^{(t)})$

// ## Proof of Equivalence

// ### Analysis of the E-step

// We need to find $q^{(t)} = \arg\max_q F(\theta^{(t)}, q)$. Let's expand $F(\theta^{(t)}, q)$:

// $$F(\theta^{(t)}, q) = \mathbb{E}_{z \sim q}[\log p_{\theta^{(t)}}(x, z)] + H(q)$$
// $$= \mathbb{E}_{z \sim q}[\log p_{\theta^{(t)}}(x, z)] - \mathbb{E}_{z \sim q}[\log q(z)]$$
// $$= \mathbb{E}_{z \sim q}\left[\log p_{\theta^{(t)}}(x, z) - \log q(z)\right]$$
// $$= \mathbb{E}_{z \sim q}\left[\log \frac{p_{\theta^{(t)}}(x, z)}{q(z)}\right]$$

// To maximize $F(\theta^{(t)}, q)$, we need to find the optimal distribution $q$. This is a variational problem where we maximize the above expression subject to the constraint $\sum_z q(z) = 1$. Using the method of Lagrange multipliers:

// $$\mathcal{L}(q, \lambda) = \mathbb{E}_{z \sim q}\left[\log \frac{p_{\theta^{(t)}}(x, z)}{q(z)}\right] - \lambda\left(\sum_z q(z) - 1\right)$$

// Taking the derivative with respect to $q(z)$ and setting it to zero:

// $$\frac{\partial \mathcal{L}}{\partial q(z)} = \log \frac{p_{\theta^{(t)}}(x, z)}{q(z)} - 1 - \lambda = 0$$

// Solving for $q(z)$:

// $$q(z) = \frac{p_{\theta^{(t)}}(x, z)}{e^{1+\lambda}}$$

// Since $\sum_z q(z) = 1$, we can determine:

// $$e^{1+\lambda} = \sum_z p_{\theta^{(t)}}(x, z) = p_{\theta^{(t)}}(x)$$

// Therefore:

// $$q^{(t)}(z) = \frac{p_{\theta^{(t)}}(x, z)}{p_{\theta^{(t)}}(x)} = p(z|x, \theta^{(t)})$$

// This shows that the optimal distribution $q^{(t)}$ obtained in the E-step is precisely the posterior distribution of the latent variables $z$ given the current parameter estimates $\theta^{(t)}$, which aligns with the standard EM algorithm's E-step.

// ### Analysis of the M-step

// In the M-step, we fix $q = q^{(t)} = p(z|x, \theta^{(t)})$ and maximize $F(\theta, q^{(t)})$ with respect to $\theta$:

// $$F(\theta, q^{(t)}) = \mathbb{E}_{z \sim q^{(t)}}[\log p_\theta(x, z)] + H(q^{(t)})$$

// Since $H(q^{(t)})$ is independent of $\theta$, it can be treated as a constant during the maximization. Therefore, the M-step simplifies to:

// $$\theta^{(t+1)} = \arg\max_\theta \mathbb{E}_{z \sim p(z|x, \theta^{(t)})}[\log p_\theta(x, z)]$$

// This is exactly the same as the M-step in the standard EM algorithm, which maximizes the Q-function:

// $$\theta^{(t+1)} = \arg\max_\theta Q(\theta, \theta^{(t)})$$

// ## Conclusion

// We have proven that:

// 1. In the E-step, $q^{(t)} = \arg\max_q F(\theta^{(t)}, q) = p(z|x, \theta^{(t)})$, which corresponds to computing the posterior distribution of latent variables in the standard EM.

// 2. In the M-step, $\theta^{(t+1)} = \arg\max_\theta F(\theta, q^{(t)}) = \arg\max_\theta \mathbb{E}_{z \sim p(z|x, \theta^{(t)})}[\log p_\theta(x, z)]$, which is equivalent to the M-step in the standard EM.

// Therefore, the optimization process described in the problem is indeed equivalent to the EM algorithm.

// ## Deeper Insight: The Variational Interpretation

// This proof reveals the variational interpretation of the EM algorithm: EM can be viewed as coordinate ascent optimization of the function $F(\theta, q)$, which is a lower bound on the log-likelihood.

// The function $F(\theta, q)$ can be rewritten as:

// $$F(\theta, q) = \log p_\theta(x) - KL(q(z) \| p(z|x, \theta))$$

// where $KL$ is the Kullback-Leibler divergence. Since KL divergence is always non-negative, $F(\theta, q)$ provides a lower bound on the log-likelihood $\log p_\theta(x)$, and this bound is tight if and only if $q(z) = p(z|x, \theta)$.

// This interpretation helps us understand why the EM algorithm guarantees monotonic increase in the log-likelihood and how it relates to other methods such as variational Bayes.