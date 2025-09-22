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
# Proving the Gradient of the Boltzmann Machine Loss Function

I'll solve this problem step-by-step to prove that the gradient of the loss function has the given form.

## Understanding the Problem

We have a Boltzmann machine with:
- Visible units $v$
- Hidden units $h$
- All units combined as $y = (v, h)$

The joint probability is defined as:
$$\mathbb{P}(v, h) = \frac{\exp(y^T W y)}{\sum_{y'} \exp(y'^T W y')}$$

The marginal probability of visible units is:
$$\mathbb{P}(v) = \sum_{h} \mathbb{P}(v, h)$$

And our loss function is:
$$L(W) = -\frac{1}{|P|} \sum_{v \in P} \log \mathbb{P}(v)$$

We need to prove that the gradient of this loss has the form:
$$\nabla_W \text{loss}(W) = -\frac{1}{|P|} \sum_{v \in P} \left( \mathbb{E}_{h|v} \left[ yy^T \right] - \mathbb{E}_{y'} \left[ y'y'^T \right] \right)$$

## Step 1: Express $\log \mathbb{P}(v)$ more explicitly

Let's denote the partition function as $Z = \sum_{y'} \exp(y'^T W y')$, then:

$$\mathbb{P}(v) = \sum_h \frac{\exp(y^T W y)}{Z} = \frac{1}{Z} \sum_h \exp(y^T W y)$$

Taking the logarithm:
$$\log \mathbb{P}(v) = \log \left( \frac{1}{Z} \sum_h \exp(y^T W y) \right) = \log \left( \sum_h \exp(y^T W y) \right) - \log Z$$

## Step 2: Compute the gradient of $\log \mathbb{P}(v)$

$$\nabla_W \log \mathbb{P}(v) = \nabla_W \log \left( \sum_h \exp(y^T W y) \right) - \nabla_W \log Z$$

### Part 1: Finding $\nabla_W \log \left( \sum_h \exp(y^T W y) \right)$

$$\nabla_W \log \left( \sum_h \exp(y^T W y) \right) = \frac{\nabla_W \sum_h \exp(y^T W y)}{\sum_h \exp(y^T W y)} = \frac{\sum_h \nabla_W \exp(y^T W y)}{\sum_h \exp(y^T W y)}$$

Using the chain rule:
$$\nabla_W \exp(y^T W y) = \exp(y^T W y) \nabla_W (y^T W y)$$

To find $\nabla_W (y^T W y)$, I'll calculate the derivative with respect to a single element $W_{ij}$:

$$\frac{\partial}{\partial W_{ij}} (y^T W y) = \frac{\partial}{\partial W_{ij}} \sum_{k,l} y_k W_{kl} y_l = \sum_{k,l} y_k \frac{\partial W_{kl}}{\partial W_{ij}} y_l = y_i y_j$$

Since $\frac{\partial W_{kl}}{\partial W_{ij}} = 1$ only when $k=i$ and $l=j$, and 0 otherwise.

This means $\nabla_W (y^T W y) = yy^T$, so:
$$\nabla_W \exp(y^T W y) = \exp(y^T W y) \cdot yy^T$$

Continuing:
$$\nabla_W \log \left( \sum_h \exp(y^T W y) \right) = \frac{\sum_h \exp(y^T W y) \cdot yy^T}{\sum_h \exp(y^T W y)} = \sum_h \frac{\exp(y^T W y)}{\sum_h \exp(y^T W y)} \cdot yy^T$$

Since $\mathbb{P}(h|v) = \frac{\exp(y^T W y)}{\sum_h \exp(y^T W y)}$, we have:
$$\nabla_W \log \left( \sum_h \exp(y^T W y) \right) = \sum_h \mathbb{P}(h|v) \cdot yy^T = \mathbb{E}_{h|v}[yy^T]$$

### Part 2: Finding $\nabla_W \log Z$

$$\nabla_W \log Z = \frac{\nabla_W Z}{Z} = \frac{\nabla_W \sum_{y'} \exp(y'^T W y')}{Z} = \frac{\sum_{y'} \nabla_W \exp(y'^T W y')}{Z}$$

Similar to before:
$$\nabla_W \exp(y'^T W y') = \exp(y'^T W y') \cdot y'y'^T$$

Therefore:
$$\nabla_W \log Z = \frac{\sum_{y'} \exp(y'^T W y') \cdot y'y'^T}{Z} = \sum_{y'} \frac{\exp(y'^T W y')}{Z} \cdot y'y'^T = \sum_{y'} \mathbb{P}(y') \cdot y'y'^T = \mathbb{E}_{y'}[y'y'^T]$$

## Step 3: Combining the results

Putting everything together:
$$\nabla_W \log \mathbb{P}(v) = \mathbb{E}_{h|v}[yy^T] - \mathbb{E}_{y'}[y'y'^T]$$

And finally, the gradient of the loss function:
$$\nabla_W L(W) = -\frac{1}{|P|} \sum_{v \in P} \nabla_W \log \mathbb{P}(v) = -\frac{1}{|P|} \sum_{v \in P} \left( \mathbb{E}_{h|v}[yy^T] - \mathbb{E}_{y'}[y'y'^T] \right)$$

This matches the given form, which completes our proof.
== Problem 6
== Problem 7
== Problem 8
== Problem 9
