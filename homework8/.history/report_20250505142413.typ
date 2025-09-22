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
We prove that when $epsilon_i ~ Q(0,1)$ are i.i.d. Gumbel random variables, the random variable $k = arg max_i (x_i + epsilon_i)$ follows the softmax distribution with logits $x_i$.

The probability that $k = i$ is:

$
P(k = i) = P(x_i + epsilon_i > x_j + epsilon_j "for all" j != i)
$

This is equivalent to:

$
P(k = i) = integral_(-infinity)^(infinity) p(epsilon_i)  P(epsilon_i > (x_j - x_i) + epsilon_j "for all" j != i | epsilon_i) d epsilon_i
$

Since the $epsilon_j$ are independent with CDF, $F(epsilon_j) = exp(-exp(-epsilon_j))$:

$
P(epsilon_i > (x_j - x_i) + epsilon_j "for all" j != i | epsilon_i) &= product_(j != i) exp(-exp(-epsilon_i + (x_j - x_i)))\
&= exp(-sum_(j != i) exp(-epsilon_i + (x_j - x_i)))
$

Substituting into our integral:

$
P(k = i) = integral_(-infinity)^(infinity) exp(-epsilon_i - exp(-epsilon_i)) exp(-sum_(j != i) exp(-epsilon_i + (x_j - x_i))) d epsilon_i \
= integral_(-infinity)^(infinity) exp(-epsilon_i - exp(-epsilon_i) (1 + sum_(j != i) exp(x_j - x_i))) d epsilon_i
$

Using the substitution $u = exp(-epsilon_i)$, we get:
- $epsilon_i = -ln(u)$
- $d epsilon_i = -1/u d u$

This transforms our integral:

$
P(k = i) = integral_0^infinity exp(ln(u) - u ((sum_(j=0)^(K-1) exp(x_j)) / exp(x_i))) 1/u d u
$

With another substitution $v = u (sum_(j=0)^(K-1) exp(x_j)) / exp(x_i)$:

$
P(k = i) = exp(x_i) / (sum_(j=0)^(K-1) exp(x_j)) integral_0^infinity exp(-v) d v
= exp(x_i) / (sum_(j=0)^(K-1) exp(x_j))
$

Therefore, we've proven that $k$ follows the softmax distribution with logits $x_i$.

== Problem 2
=== 1
To solve this problem, we can use an Identity-aware Graph Neural Network (ID-GNN) approach. This method works by inductively considering node identities during message passing. There are two main implementations:

==== A. Heterogeneous Message Passing (ID-GNN-Full):
In this approach, to embed a given node, we first extract the ego network centered at that node, then conduct rounds of heterogeneous message passing. Different sets of parameters are applied to the center node versus the surrounding nodes in the ego network. This creates distinct computational graphs for nodes in different cycle structures.
==== B. Feature Augmentation (ID-GNN-Fast):
A simplified but effective version involves injecting node identity information as augmented node features. Specifically, we can use cycle counts originating from each node as features. For the 3-cycle vs. 4-cycle problem, the nodes would have different cycle count features since $v_1$ is part of a triangle while $v_2$ is part of a square.

Either approach would make these graphs identifiable by a GCN while maintaining inductive capabilities.

=== 2
Yes, this solution generalizes well to more complex scenarios:

==== Expressiveness Power:
ID-GNNs have greater expressive power than the 1-Weisfeiler-Lehman (1-WL) test, which is the upper bound for traditional GNNs. This means they can solve problems that traditional GNNs fundamentally cannot.
==== Assumptions:
- The approach assumes we can extract ego networks for each node

- For ID-GNN-Fast, we assume efficient computation of cycle counts (which can be done via adjacency matrix operations)

==== Evidence of Generalization:
The paper demonstrates that ID-GNNs can differentiate random d-regular graphs (where each node has exactly $d$ connections), which traditional GNNs cannot do regardless of their depth. This is a more general and challenging case than just distinguishing between different cycle lengths.
==== Limitations:

- Computational Overhead: ID-GNN-Full requires extracting ego networks, which can be computationally expensive for large graphs, though the runtime complexity is comparable to mini-batch GNN implementations.
- Bounded Expressiveness: While more expressive than traditional GNNs, ID-GNNs still have theoretical limitations and cannot solve all graph isomorphism problems.
- Feature Engineering: For ID-GNN-Fast, we need to precompute the cycle counts, and the choice of which cycles to count (up to what length) affects performance.

== Problem 3
=== 1
==== Generation Process (X and A)

1. VAE-based Model for Fixed Number of Nodes
Model Architecture and Generation Process
Based on the Variational Graph Auto-Encoder (VGAE) approach by Kipf and Welling, we can design a model that generates graphs with a fixed number of nodes:
Encoder (Inference Model)

Input: Node features X ∈ ℝ^(N×D) and adjacency matrix A ∈ {0,1}^(N×N)
Architecture: A two-layer Graph Convolutional Network (GCN)
Output: Parameters of a multivariate Gaussian distribution in latent space (μ, σ)
Formulation: q(Z|X,A) = ∏ᵢ q(zᵢ|X,A), where q(zᵢ|X,A) = N(zᵢ|μᵢ, diag(σᵢ²))
Implementation: μ = GCNᵤ(X,A) and log σ = GCNσ(X,A)

Decoder (Generative Model)

Input: Latent variables Z sampled from the encoder's distribution
Architecture: Inner product decoder for reconstructing the adjacency matrix
Output: Reconstructed adjacency matrix Â
Formulation: p(A|Z) = ∏ᵢ∏ⱼ p(Aᵢⱼ|zᵢ,zⱼ), where p(Aᵢⱼ=1|zᵢ,zⱼ) = σ(zᵢᵀzⱼ)
The node features X can be generated using an additional decoder network if needed

Training Procedure

Objective Function: Maximize the variational lower bound:
L = E[log p(A|Z)] - KL[q(Z|X,A)||p(Z)]
Training Steps:

Forward pass: Encode (X,A) to get latent distribution parameters
Sample Z using the reparameterization trick
Decode Z to reconstruct A
Compute the loss (reconstruction error + KL divergence)
Backpropagate and update parameters


Handling Sparsity: For sparse graphs, reweight terms with Aᵢⱼ = 1 in the loss function
Inference for Generation:

Sample Z from the prior distribution p(Z) (typically N(0,I))
Generate adjacency matrix using the decoder p(A|Z)
If node features are needed, generate them using an additional decoder



2. Generative Model for Varying Number of Nodes
For graphs with varying numbers of nodes, I'll design a model based on the Graph Recurrent Attention Network (GRAN) approach:
Model Architecture and Generation Process
Auto-regressive Generation

Generate the graph sequentially, one block of nodes at a time
At each step t, generate a block of B rows of the adjacency matrix
This allows generating graphs of different sizes by controlling the number of steps

Node Representation

For each generation step t, compute initial node representations for already generated nodes
For the current block, initialize representations as zeros
Use a linear mapping: h⁰ᵢ = WLᵢ + b, where Lᵢ is the i-th row of the adjacency matrix

Graph Neural Network with Attention

Apply multiple layers of graph attention to update node representations
Use attention to capture dependencies between existing nodes and the new block
Message passing: mʳᵢⱼ = f(hʳᵢ - hʳⱼ)
Attention weights: aʳᵢⱼ = sigmoid(g(h̃ʳᵢ - h̃ʳⱼ))
Node update: hʳ⁺¹ᵢ = GRU(hʳᵢ, ∑ⱼ∈N(i) aʳᵢⱼmʳᵢⱼ)

Output Distribution

Model edge probabilities using a mixture of Bernoulli distributions
This captures correlations between edges within the same block
p(Lₜ|L₁,...,Lₜ₋₁) = ∑ₖαₖ∏ᵢ∈ₜ∏₁≤ⱼ≤ᵢθₖ,ᵢ,ⱼ

Training Procedure

Handling Node Ordering:

Train on multiple canonical orderings (DFS, BFS, k-core, etc.)
Marginalize over these orderings during training
This reduces dependency on specific orderings


Objective Function:

Maximize log-likelihood over a family of canonical orderings
log p(G) ≥ log ∑π∈Q p(G,π)


Training Steps:

Sample a canonical ordering π from Q
Generate the graph auto-regressively under this ordering
Compute loss as negative log-likelihood
Backpropagate and update parameters


Inference for Generation:

Choose a desired graph size N
Sample one block at a time for T = ⌈N/B⌉ steps
At each step, use the GNN with attention to condition on previously generated parts
Control generation stride to trade off quality vs. efficiency