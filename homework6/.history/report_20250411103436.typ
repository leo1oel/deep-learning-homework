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
I'll solve this problem by proving the inequality $\mathcal{L}(\theta) \leq \mathbb{E}_{x\sim p_{\text{data}}(x)} [\log p(x)]$.

## Proof

Starting with the training objective:
$$\mathcal{L}(\theta) = \mathbb{E}_{x'} [\log \hat{p}(x')]$$

Since $x' = x + u$ where $x \sim p_{\text{data}}(x)$ and $u \sim \text{Uniform}([0,1]^d)$, we can rewrite this as:
$$\mathcal{L}(\theta) = \mathbb{E}_{x \sim p_{\text{data}}(x)} \mathbb{E}_{u \sim \text{Uniform}([0,1]^d)} [\log \hat{p}(x + u)]$$

Now, looking at the definition of $p(x)$:
$$p(x) = \int_{[0,1]^d} \hat{p}(x + u) du$$

This can be rewritten as an expectation:
$$p(x) = \mathbb{E}_{u \sim \text{Uniform}([0,1]^d)} [\hat{p}(x + u)]$$

Taking the logarithm of both sides:
$$\log p(x) = \log\left(\mathbb{E}_{u \sim \text{Uniform}([0,1]^d)} [\hat{p}(x + u)]\right)$$

Since the logarithm is a concave function, we can apply Jensen's inequality:
$$\log\left(\mathbb{E}_{u \sim \text{Uniform}([0,1]^d)} [\hat{p}(x + u)]\right) \geq \mathbb{E}_{u \sim \text{Uniform}([0,1]^d)} [\log \hat{p}(x + u)]$$

Therefore:
$$\log p(x) \geq \mathbb{E}_{u \sim \text{Uniform}([0,1]^d)} [\log \hat{p}(x + u)]$$

Taking the expectation with respect to $p_{\text{data}}(x)$ on both sides:
$$\mathbb{E}_{x \sim p_{\text{data}}(x)} [\log p(x)] \geq \mathbb{E}_{x \sim p_{\text{data}}(x)} \mathbb{E}_{u \sim \text{Uniform}([0,1]^d)} [\log \hat{p}(x + u)]$$

The right side is exactly our training objective $\mathcal{L}(\theta)$, so:
$$\mathbb{E}_{x \sim p_{\text{data}}(x)} [\log p(x)] \geq \mathcal{L}(\theta)$$

Thus, we have proven:
$$\mathcal{L}(\theta) \leq \mathbb{E}_{x \sim p_{\text{data}}(x)} [\log p(x)]$$

The key insight is that Jensen's inequality, when applied to the concave logarithm function, shows that the expected log-likelihood of the augmented data is bounded above by the expected log-likelihood of the original data under the smoothed model.
