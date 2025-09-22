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
Since we can create $2^N$ different patterns by choosing different combinations of $α_p$ values (±1), the Hopfield network effectively memorizes all $2^N$ patterns as local minima, demonstrating its remarkable capacity for redundant storage despite explicitly storing only $N$ patterns.
== Problem 5
== Problem 6
== Problem 7
== Problem 8
== Problem 9
