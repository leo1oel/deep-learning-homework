#import "template.typ": *

// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Deep Learning: Homework 2",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= Q & A
== Problem 4
=== 1
For Noisy Images (Top Row):

1. Initialize the network with the noisy image as the starting state
2. Apply full asynchronous updates where all neurons are free to change
3. Run until convergence - let the network iterate through states until it stabilizes
4. No constraints - since we don't know which pixels are correct, we don't restrict any updates

This works because the Hopfield network's dynamics will naturally push the state toward the nearest energy minimum (stored pattern), and noise tends to distribute the initial state somewhat evenly around the attractor basin.


For Masked Images (Bottom Row):

1. Initialize the network with the partially masked image
2. Apply constrained updates - only allow neurons corresponding to the masked (unknown) regions to update
3. Fix the known pixels - clamp the neurons corresponding to unmasked regions to their known values
4. Run until convergence with these constraints

This approach leverages the fact that the unmasked portions provide reliable information, so we use them as anchors to reconstruct the missing parts.
=== 2
Let's consider a pattern $z$ constructed as a linear combination of the original patterns:
$
z = ∑_p α_p y_p
$
Where each $α_p$ is either $+1$ or $-1$. There are $2^N$ such possible combinations.

For $z$ to be a local minimum of the energy function, it must be stable under the update rule. The update rule for neuron $i$ is:
$
z_i = "sign"(∑_j W_(i j) z_j)
$
Let's compute the weighted input to neuron $i$:
$
h_i = ∑_j W_(i j) z_j = (1/N)∑_j∑_p y_(p,i) y_(p,j) z_j
$
Rearranging:
$
h_i = (1/N)∑_p y_(p,i) ∑_j y_(p,j) z_j = (1/N)∑_p y_(p,i) (y_p^T z)
$
For our pattern $z = ∑_q α_q y_q$, we have:
$
y_p^T z = y_p^T (∑_q α_q y_q) = ∑_q α_q (y_p^T y_q)
$
Due to orthogonality, $y_p^T y_q = 0$ for $p ≠ q$ and $y_p^T y_p = N$, so:
$
y_p^T z = α_p N
$
Therefore:
$
h_i = (1/N)∑_p y_(p,i) (α_p N) = ∑_p α_p y_(p,i) = z_i
$
Since $h_i = z_i$, the neuron is already in its stable state, and this holds for all neurons. Therefore, $z$ is a fixed point of the dynamics and a local minimum of the energy function.
Since we can create $2^N$ different patterns by choosing different combinations of $α_p$ values (±1), the Hopfield network effectively memorizes all $2^N$ patterns as local minima.
== Problem 5

Let's denote the partition function as $Z = sum_y' exp(y'^T W y')$, then:

$
P(v) = sum_h exp(y^T W y)/Z = 1/Z sum_h exp(y^T W y)
$

Taking the logarithm:
$
log P(v) = log (1/Z sum_h exp(y^T W y)) = log (sum_h exp(y^T W y)) - log Z
$

$
nabla_W log P(v) = nabla_W log (sum_h exp(y^T W y)) - nabla_W log Z
$
$
nabla_W log(sum_h exp(y^T W y)) = (nabla_W sum_h exp(y^T W y)) / (sum_h exp(y^T W y)) = (sum_h nabla_W exp(y^T W y)) / (sum_h exp(y^T W y))
$
Using the chain rule:
$
nabla_W exp(y^T W y) = exp(y^T W y) nabla_W (y^T W y)
$

To find $nabla_W (y^T W y)$, I'll calculate the derivative with respect to a single element $W_(i j)$:
$
partial(y^T W y) / partial(W_(i j)) = partial(sum_k sum_l y_k W_(k l) y_l) / partial(W_(i j)) = y_i y_j
$

This means $nabla_W (y^T W y) = y y^T$, so:
$
nabla_W exp(y^T W y) = exp(y^T W y) dot y y^T
$

Continuing:
$
nabla_W log(sum_h exp(y^T W y)) =  = (sum_h exp(y^T W y) dot y y^T) / (sum_h exp(y^T W y)) = sum_h (exp(y^T W y) / (sum_h exp(y^T W y))) dot y y^T = sum_h P(h|v) dot y y^T = E_(h|v)[y y^T]
$
$
nabla_W log Z = (nabla_W Z) / Z = (nabla_W sum_y' exp(y'^T W y')) / Z = (sum_y' nabla_W exp(y'^T W y')) / Z
$

Similar to before:
$
nabla_W exp(y'^T W y') = exp(y'^T W y') dot y'y'^T
$

Therefore:
$
nabla_W log Z = (sum_y' exp(y'^T W y') dot y'y'^T) / Z = sum_y' (exp(y'^T W y') / Z) dot y'y'^T = sum_y' P(y') dot y'y'^T = E_(y')[y'y'^T]
$

Putting everything together:
$
nabla_W log P(v) = E_(h|v)[y y^T] - E_(y')[y'y'^T]
$

And finally, the gradient of the loss function:
$
nabla_W L(W) = -1/(|P|) sum_(v in P) nabla_W log P(v) = -1/(|P|) sum_(v in P) (E_(h|v)[y y^T] - E_(y')[y'y'^T])
$

== Problem 6
=== 1
To find P(v|h), I'll start with the given energy function:

$
E_(W,b)(v, h) = 1/2 (v - b)^T (v - b) - v^T W h
$

In a Boltzmann machine, the joint probability distribution is related to the energy function by:
$
P(v, h) = 1/Z exp(-E_(W,b)(v, h))
$

// The conditional probability P(v|h) is:
// $$P(v|h) = \frac{P(v, h)}{P(h)} = \frac{P(v, h)}{\sum_v P(v, h)}$$

// Substituting the energy function:
// $$P(v|h) \propto \exp(-\mathcal{E}_{W,b}(v, h)) = \exp\left(-\frac{1}{2}(v - b)^T(v - b) + v^T W h\right)$$

// Let's expand the quadratic term:
// $$\frac{1}{2}(v - b)^T(v - b) = \frac{1}{2}(v^T v - 2v^T b + b^T b)$$

// So the conditional distribution becomes:
// $$P(v|h) \propto \exp\left(-\frac{1}{2}v^T v + v^T b - \frac{1}{2}b^T b + v^T W h\right)$$

// Grouping terms with v:
// $$P(v|h) \propto \exp\left(-\frac{1}{2}v^T v + v^T(b + W h) - \frac{1}{2}b^T b\right)$$

// Now I'll complete the square for the v terms:
// $$-\frac{1}{2}v^T v + v^T(b + W h) = -\frac{1}{2}(v^T v - 2v^T(b + W h))$$
// $$= -\frac{1}{2}(v - (b + W h))^T(v - (b + W h)) + \frac{1}{2}(b + W h)^T(b + W h)$$

// Therefore:
// $$P(v|h) \propto \exp\left(-\frac{1}{2}(v - (b + W h))^T(v - (b + W h))\right)$$

// This is a multivariate Gaussian distribution with mean μ = b + Wh and covariance matrix Σ = I (identity matrix). The properly normalized distribution is:

// $$P(v|h) = \frac{1}{(2\pi)^{N_v/2}}\exp\left(-\frac{1}{2}(v - (b + W h))^T(v - (b + W h))\right)$$

// Or more compactly: **P(v|h) = N(v; b + Wh, I)**

// ## Part 2: Deriving the gradient of b for maximum log-likelihood

// The log-likelihood function we want to maximize is:
// $$L = \log P(v) = \log\left(\sum_h P(v, h)\right)$$

// I need to find ∇_b L. Using the chain rule:
// $$\nabla_b L = \frac{1}{P(v)}\nabla_b P(v) = \frac{1}{P(v)}\nabla_b\left(\sum_h P(v, h)\right)$$

// First, I'll find ∇_b P(v,h):
// $$\nabla_b P(v,h) = \nabla_b\left[\frac{1}{Z}\exp(-\mathcal{E}_{W,b}(v,h))\right]$$

// This involves both the derivative of the energy function and the partition function. For the energy function:
// $$\nabla_b \mathcal{E}_{W,b}(v, h) = \nabla_b\left[\frac{1}{2}(v - b)^T(v - b) - v^T W h\right]$$
// $$= \nabla_b\left[\frac{1}{2}(v^T v - 2v^T b + b^T b)\right] = -v + b$$

// Therefore:
// $$\nabla_b P(v,h) = P(v,h)((v-b) - \mathbb{E}_{\text{model}}[v'-b])$$

// Where the expectation is taken over the model distribution P(v',h').

// Continuing with the gradient of the log-likelihood:
// $$\nabla_b L = \frac{1}{P(v)}\sum_h P(v,h)((v-b) - \mathbb{E}_{\text{model}}[v'-b])$$
// $$= \sum_h P(h|v)((v-b) - \mathbb{E}_{\text{model}}[v'-b])$$
// $$= \mathbb{E}_{h|v}[(v-b) - \mathbb{E}_{\text{model}}[v'-b]]$$

// Since v is fixed when conditioning on it, we have:
// $$\nabla_b L = (v-b) - \mathbb{E}_{\text{model}}[v'-b]$$
// $$= v - b - \mathbb{E}_{\text{model}}[v'] + b$$
// $$= v - \mathbb{E}_{\text{model}}[v']$$

// Therefore, the gradient of b with respect to the log-likelihood is:

// **∇_b log P(v) = v - E_model[v]**

// This has the form of an expectation as hinted in the problem, specifically the difference between the observed data v and the expected value of v under the model distribution.
== Problem 7
== Problem 8
== Problem 9
