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
1. VAE-based Model for Fixed Number of Nodes
Based on Kipf & Welling's Variational Graph Auto-Encoders, we can develop a model that generates graphs with a fixed number of nodes.
Generation Process (X and A)

Latent Variable Encoding:

// Represent a graph using an adjacency matrix A and node features X
// Use a Graph Convolutional Network (GCN) encoder to map the graph to latent variables Z
// The encoder parameterizes a Gaussian distribution q(Z|X,A) = ∏q(z_i|X,A), where q(z_i|X,A) is normal distribution with mean μ_i and variance σ²_i


// Generation:

// Sample latent variables Z from the learned distribution
// Use a simple decoder (often an inner product decoder) to generate the adjacency matrix: p(A|Z) = ∏∏p(A_ij|z_i,z_j)
// Each edge probability is modeled as p(A_ij=1|z_i,z_j) = σ(z_i^T z_j), where σ is the sigmoid function
// Generate node features X through an additional decoder network if needed



// Training Process

// Optimize the variational lower bound:

// L = E[log p(A|Z)] - KL[q(Z|X,A)||p(Z)]
// p(Z) is typically a standard normal prior
// For sparse adjacency matrices, reweight terms or subsample


// The model can incorporate node features naturally, which improves performance on link prediction tasks compared to feature-agnostic methods

// 2. Generative Model for Varying Numbers of Nodes
// Drawing from GraphRNN (You et al.) and GRAN (Liao et al.), we can design models that handle varying node counts.
// Generation Process (X and A)

// GraphRNN Approach:

// Decompose graph generation into a sequence of node and edge formations
// Use a graph-level RNN to generate new nodes and maintain graph state
// Use an edge-level RNN to generate edges for each newly added node
// Continue generation until a special end token is produced or maximum size is reached


// GRAN Approach (more efficient):

// Generate graphs one block of nodes and associated edges at a time
// Use Graph Neural Networks with attention to model dependencies between existing graph and new nodes
// Parameterize output distribution using mixture of Bernoulli to capture edge correlations
// Varying block size and stride allows trade-off between efficiency and quality



// Training Process

// Handling Node Ordering:

// Use canonical node orderings (e.g., BFS, DFS, or k-core ordering)
// GRAN proposes marginalizing over a family of canonical orderings
// This formulation has a variational interpretation as adaptively choosing optimal ordering


// Sequential Learning:

// Train the model to generate new nodes/edges conditioned on previously generated parts
// For GraphRNN: optimize p(G) = ∏p(S_i|S_<i) where S is a sequence representing the graph
// For GRAN: factorize p(L^π) = ∏p(L^π_b_t|L^π_b_1,...,L^π_b_{t-1}) where L^π is the lower triangular part of adjacency matrix



// Both approaches can scale to generate larger graphs than non-autoregressive models, with GRAN being particularly efficient and capable of generating graphs with up to 5K nodes.