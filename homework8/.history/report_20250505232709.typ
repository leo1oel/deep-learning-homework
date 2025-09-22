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
To solve this problem, we can use an Identity-aware Graph Neural Network (ID-GNN) approach from Jiaxuan You's paper. This method works by inductively considering node identities during message passing. There are two main implementations:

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
The original paper demonstrates that ID-GNNs can differentiate random d-regular graphs (where each node has exactly $d$ connections), which traditional GNNs cannot do regardless of their depth. This is a more general and challenging case than just distinguishing between different cycle lengths.
==== Limitations:

- Computational Overhead: ID-GNN-Full requires extracting ego networks, which can be computationally expensive for large graphs, though the runtime complexity is comparable to mini-batch GNN implementations.
- Bounded Expressiveness: While more expressive than traditional GNNs, ID-GNNs still have theoretical limitations and cannot solve all graph isomorphism problems.
- Feature Engineering: For ID-GNN-Fast, we need to precompute the cycle counts, and the choice of which cycles to count (up to what length) affects performance.

== Problem 3
=== 1

==== Encoder (Inference Model)

Input: Node features $X ∈ ℝ^(N×D)$ and adjacency matrix $A ∈ {0,1}^(N×N)$

Architecture: A two-layer Graph Convolutional Network (GCN)

Output: Parameters of a multivariate Gaussian distribution in latent space $(μ, σ)$

Formulation: $q(Z|X,A) = ∏_(i = 1)^N q(z_i|X,A)$, where $q(z_i|X,A) = N(z_i|μ_i, "diag"(σ_i^2))$

Implementation: $μ = "GCN"_u(X,A)$ and $"log" σ = "GCN"_σ(X,A)$

==== Decoder (Generative Model)
Input: Latent variables $Z$ sampled from the encoder's distribution

Architecture: Two parallel decoders - one for structure and one for features

Output: Reconstructed adjacency matrix $hat(A)$ and node features $hat(X)$

1. Structure Decoder:
   - Reconstructs adjacency matrix using inner product: $p(A|Z) = ∏_(i = 1)^N ∏_(j = 1)^N p(A_(i j)|z_i,z_j)$
   - Edge probability: $p(A_(i j)=1|z_i,z_j) = σ(z_i^T z_j)$

2. Feature Decoder:
   - Reconstructs node features: $p(X|Z) = ∏_(i=1)^N p(x_i|z_i)$
   - For continuous features: $p(x_i|z_i) = N(x_i|"MLP"_μ (z_i), "diag"("MLP"_σ (z_i)^2))$
   - For categorical features: $p(x_i|z_i) = "Cat"(x_i|"Softmax"("MLP"(z_i)))$
   - Implementation: Multi-layer perceptron that maps each $z_i$ to corresponding $x_i$

==== Training Procedure
Objective Function: Maximize the variational lower bound:
$
L = E_(q(Z|X, A))[log p(A|Z) + log p(X|Z)] - "KL"[q(Z|X,A)||p(Z)]
$

Training Steps:
- Forward pass: Encode $(X,A)$ to get latent distribution parameters
- Sample $Z$ using the reparameterization trick
- Decode $Z$ to reconstruct both $A$ and $X$
- Compute the loss (reconstruction error for both $A$ and $X$ + KL divergence)
- Backpropagate and update parameters

==== Generation Process
1. Sample latent variables $Z$ from the prior distribution $p(Z) = N(0,I)$
2. Generate adjacency matrix $A$ using the structure decoder
3. Generate node features $X$ using the feature decoder
4. The complete graph is represented by both $A$ and $X$

// ==== Decoder (Generative Model)

// Input: Latent variables $Z$ sampled from the encoder's distribution

// Architecture: Inner product decoder for reconstructing the adjacency matrix

// Output: Reconstructed adjacency matrix $hat(A)$

// Formulation: $p(A|Z) = ∏_(i = 1)^N ∏_(j = 1)^N p(A_(i j)|z_i,z_j)$, where $p(A_(i j)=1|z_i,z_j) = σ(z_i^T z_j)$

// The node features $X$ can be generated using an additional decoder network if needed

// ==== Training Procedure

// Objective Function: Maximize the variational lower bound:
// $
// L = E_q(Z|X, A)[log p(A|Z)] - "KL"[q(Z|X,A)||p(Z)]
// $
// Training Steps:

// - Forward pass: Encode $(X,A)$ to get latent distribution parameters
// - Sample $Z$ using the reparameterization trick
// - Decode $Z$ to reconstruct $A$
// - Compute the loss (reconstruction error + KL divergence)
// - Backpropagate and update parameters

=== 2
For graphs with varying numbers of nodes, we can design a model based on the Graph Recurrent Attention Network (GRAN) approach:

==== Model Architecture and Generation Process
Auto-regressive Generation
- Generate the graph sequentially, one block of nodes at a time
- At each step $t$, generate a block of $B$ rows of the adjacency matrix and corresponding node features
- This allows generating graphs of different sizes by controlling the number of steps

==== Node Representation
- For each generation step $t$, compute initial node representations for already generated nodes
- For the current block, initialize representations as zeros
- Use a linear mapping: $h_0^i = W L_i + b$, where $L_i$ is the $i$-th row of the adjacency matrix

==== Graph Neural Network with Attention
- Apply multiple layers of graph attention to update node representations
- Use attention to capture dependencies between existing nodes and the new block
- Message passing: $m_i^j = f(h_i^j - h_j^j)$
- Attention weights: $a_i^j = "sigmoid"(g(h_i^j - h_j^j))$
- Node update: $h_(t+1)^i = "GRU"(h_t^i, ∑_(j ∈ N(i)) a_i^j m_i^j)$

==== Output Distribution
1. Structure Generation:
  - Model edge probabilities using a mixture of Bernoulli distributions
  - This captures correlations between edges within the same block
  - $p(L_t|L_1,...,L_(t-1)) = ∑_k α_k ∏_(i ∈ t) ∏_(1 ≤ j ≤ i) θ_(k,i,j)$

2. Feature Generation:
  - Generate node features for each new block of nodes at step $t$
  - Use the final node representations from the GNN: $h_R^i$ for nodes $i$ in block $t$
  - Feature generation model: $p(X_t|L_1,...,L_t) = ∏_(i ∈ t) p(x_i|h_R^i)$
  - For continuous features: $p(x_i|h_R^i) = N(x_i|"MLP"_μ (h_R^i), "diag"("MLP"_σ (h_R^i)^2))$
  - For categorical features: $p(x_i|h_R^i) = "Cat"(x_i|"Softmax"("MLP"(h_R^i)))$

==== Training Procedure
1. Handling Node Ordering:
  - Train on multiple canonical orderings (DFS, BFS, k-core, etc.)
  - Marginalize over these orderings during training
  - This reduces dependency on specific orderings

2. Objective Function:
  - Maximize log-likelihood over a family of canonical orderings
  - Include both structure and feature generation in the objective
  - $log p(G) ≥ log ∑_(π ∈ Q) p(A_π, X_π)$

3. Training Steps:
  - Sample a canonical ordering $π$ from $Q$
  - Generate the graph auto-regressively under this ordering
  - At each step, generate both adjacency matrix entries and node features
  - Compute loss as negative log-likelihood for both components
  - Backpropagate and update parameters

==== Inference for Generation
- Choose a desired graph size $N$
- Sample one block at a time for $T = ⌈N/B⌉$ steps
- At each step:
  - Generate adjacency matrix entries for the new block
  - Generate node features for the new nodes
  - Use the GNN with attention to condition on previously generated parts
- Control generation stride to trade off quality vs. efficiency

== Reference:
[GraphRNN: Generating Realistic Graphs with Deep Auto-regressive Models](https://arxiv.org/pdf/1802.08773.pdf)

[Efficient Graph Generation with Graph Recurrent Attention Networks](https://arxiv.org/pdf/1910.00760.pdf)

[Variational Graph Auto-Encoders](https://arxiv.org/pdf/1611.07308.pdf)

[Identity-aware Graph Neural Networks](https://arxiv.org/pdf/2101.10320.pdf)

[Position-aware Graph Neural Networks](https://arxiv.org/pdf/1906.04817.pdf)