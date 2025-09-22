#import "template.typ": *
// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Deep Learning: Homework 8",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= Q & A
== Problem 1
We prove that when $epsilon_i ~ Q(0,1)$ are i.i.d. Gumbel random variables, the random variable $bb(k) = arg max_i(x_i + epsilon_i)$ follows the softmax distribution with logits $x_i$.

// ## Approach
// First, let me establish what we know:
// - $\epsilon_i \sim Q(0,1)$ with density $p(\epsilon_i) = \exp(-\epsilon_i - \exp(-\epsilon_i))$
// - $x_i$ are known constants for $0 \leq i \leq K-1$
// - $\mathbf{k} = \text{argmax}_i(x_i + \epsilon_i)$

// ## Proof
// The probability that $\mathbf{k} = i$ is:

// $\mathbb{P}(\mathbf{k} = i) = \mathbb{P}(x_i + \epsilon_i > x_j + \epsilon_j \text{ for all } j \neq i)$

// This is equivalent to:

// $\mathbb{P}(\mathbf{k} = i) = \int_{-\infty}^{\infty} p(\epsilon_i) \cdot \mathbb{P}(\epsilon_i > (x_j - x_i) + \epsilon_j \text{ for all } j \neq i \mid \epsilon_i) \, d\epsilon_i$

// Since the $\epsilon_j$ are independent with CDF $F(\epsilon_j) = \exp(-\exp(-\epsilon_j))$:

// $\mathbb{P}(\epsilon_i > (x_j - x_i) + \epsilon_j \text{ for all } j \neq i \mid \epsilon_i) = \prod_{j \neq i} \exp(-\exp(-\epsilon_i + (x_j - x_i)))$

// $= \exp\left(-\sum_{j \neq i} \exp(-\epsilon_i + (x_j - x_i))\right)$

// Substituting into our integral:

// $\mathbb{P}(\mathbf{k} = i) = \int_{-\infty}^{\infty} \exp(-\epsilon_i - \exp(-\epsilon_i)) \cdot \exp\left(-\sum_{j \neq i} \exp(-\epsilon_i + (x_j - x_i))\right) \, d\epsilon_i$

// $= \int_{-\infty}^{\infty} \exp\left(-\epsilon_i - \exp(-\epsilon_i) \cdot \left(1 + \sum_{j \neq i} \exp(x_j - x_i)\right)\right) \, d\epsilon_i$

// $= \int_{-\infty}^{\infty} \exp\left(-\epsilon_i - \exp(-\epsilon_i) \cdot \frac{\sum_{j=0}^{K-1} \exp(x_j)}{\exp(x_i)}\right) \, d\epsilon_i$

// Using the substitution $u = \exp(-\epsilon_i)$, we get:
// - $\epsilon_i = -\ln(u)$
// - $d\epsilon_i = -\frac{1}{u} \, du$

// This transforms our integral:

// $\mathbb{P}(\mathbf{k} = i) = \int_{0}^{\infty} \exp\left(\ln(u) - u \cdot \frac{\sum_{j=0}^{K-1} \exp(x_j)}{\exp(x_i)}\right) \cdot \frac{1}{u} \, du$

// With another substitution $v = u \cdot \frac{\sum_{j=0}^{K-1} \exp(x_j)}{\exp(x_i)}$:

// $\mathbb{P}(\mathbf{k} = i) = \frac{\exp(x_i)}{\sum_{j=0}^{K-1} \exp(x_j)} \cdot \int_{0}^{\infty} \exp(-v) \, dv$

// $= \frac{\exp(x_i)}{\sum_{j=0}^{K-1} \exp(x_j)} \cdot 1$

// $= \frac{\exp(x_i)}{\sum_{j=0}^{K-1} \exp(x_j)}$

// Therefore, we've proven that $\mathbf{k}$ follows the softmax distribution with logits $x_i$.