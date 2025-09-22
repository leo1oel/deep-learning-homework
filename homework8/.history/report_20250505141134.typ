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

==== (1) Generating X and A

For a graph with fixed |V| nodes, we propose a VAE architecture with the following components:

Encoder:
- Input: Feature matrix $X ∈ ℝ^(|V|×D)$ and adjacency matrix $A ∈ {0,1}^(|V|×|V|)$
- Process: Use Graph Convolutional Networks (GCNs) to encode both matrices into latent space
- Output: Mean vector $μ$ and log-variance vector $log(σ²)$ defining a multivariate Gaussian distribution

Latent Sampling:
- Sample latent vector $z$ using the reparameterization trick: $z = μ + σ ⊙ ε$ where $ε ~ N(0,I)$

Decoder:
- For features: Use MLP layers to transform $z$ into node features $X' ∈ ℝ^(|V|×D)$
- For adjacency: Use separate MLP layers to output edge probabilities $P ∈ [0,1]^(|V|×|V|)$
- Ensure symmetry by using: $A' = (P + P^T)/2$
- During inference, threshold $A'$ or sample from Bernoulli($A'$) to get binary adjacency matrix

==== (2) Training Procedure

Loss Function:
- Reconstruction loss:
  - Feature reconstruction: MSE(X, X')
  - Structure reconstruction: BCE(A, A')
- KL divergence: $"KL"(N(μ,σ²) || N(0,I))$
- Total loss: $L = α dot "MSE"(X, X') + β dot "BCE"(A, A') + γ dot "KL"$

Training Algorithm:
1. Forward pass through encoder to get μ and σ
2. Sample z using reparameterization trick
3. Decode z to get X' and A'
4. Compute total loss
5. Backpropagate and update parameters

Generation:
1. Sample z ~ N(0,I)
2. Decode z into X' and A'
3. Apply threshold to A' to get binary adjacency matrix
4. Ensure symmetry and remove self-loops if needed

=== 2
==== (1) Generating X and A

I propose an autoregressive approach with a two-phase generation process:

Phase 1: Node Count Generation
- Use a categorical distribution to model P(|V|)
- Sample the number of nodes n from this distribution

Phase 2: Graph Structure Generation
- Initialize an empty graph
- For each step t = 1 to n:
  - Generate features for node t: $x_t = f_"node" (z, t)$
  - Generate edge probabilities between node t and all previous nodes:
    $p(i,t) = f_"edge" (z, x_i, x_t) "for" i < t$
  - Sample edges from Bernoulli($p(i,t)$)
  - Update the graph state

This approach uses a recurrent neural network with hidden state $h_t$ updated at each step:
- $h_t = "RNN"(h_(t-1), x_(t-1), e_(t-1))$
- Where $e_(t-1)$ represents the edges connected to node $t-1$

==== (2) Training Procedure

Preprocessing:
- Define canonical node ordering for all graphs in training data
- Convert graphs to sequences of node additions and edge formations

Loss Function:
- Node count loss: Categorical cross-entropy for P(|V|)
- Node feature loss: MSE for node features
- Edge prediction loss: BCE for edge probabilities
- Total loss: $L = α dot "node_count_loss" + β dot "node_feature_loss" + γ dot "edge_loss"$

Training Algorithm:
1. Encode each graph into a sequence of node and edge additions
2. Train using teacher forcing (provide ground truth at each step)
3. For each node t:
    - Generate features $x_t$
    - Predict edges to nodes 1 to t-1
    - Compute losses and update model
4. Predict whether to continue or stop adding nodes

Generation:
1. Sample number of nodes n
2. Initialize empty graph
3. Autoregressively generate nodes and edges until n nodes are created
4. Return the complete graph with feature matrix X and adjacency matrix A

This approach allows for generating graphs with varying sizes while maintaining the structural integrity and feature coherence across different scales.