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
Since vanilla GCNs struggle with this structural distinction, here are effective approaches:

We can augment each node with structural features that capture cycle information:
- Add a feature that represents the length of the shortest cycle each node participates in
- For Graph A nodes: this value would be 3
- For Graph B nodes: this value would be 4

Implementation approaches:
1. Preprocessing step: Before applying the GCN, compute these cycle-based features
2. Enhanced message passing: Modify the GCN to track path information during message passing, allowing it to detect when messages return to the source node (indicating a cycle)
3. Higher-order graph convolution: Use k-hop neighborhood information (where k $>=$ diameter of the graph)

=== 2
This solution generalizes to broader settings with some considerations:

Assumptions:
- The cycle structure is a discriminative feature for the task
- Computing cycle information is feasible for the graph size

Expressiveness Power:
- This approach increases the expressive power of GNNs beyond the limitations of 1-WL test
- It enables distinguishing structures that standard GCNs find indistinguishable
- For more complex structures, subgraph-based GNNs that explicitly model k-node subgraphs would provide even greater expressiveness

Limitations:
1. Computational complexity: Finding all cycles becomes expensive for larger graphs (O(n³) for basic cycle enumeration)
2. Feature engineering dependence: Requires domain knowledge to determine which structural features are relevant
3. Scalability issues: For very large graphs, exact cycle enumeration may be prohibitive
4. Generalization challenges: While effective for cycles, may require different structural features for other graph patterns

For very general graph classification problems, approaches like Graph Isomorphism Networks (GIN) or subgraph-based GNNs that are more expressive than standard GCNs would be more appropriate as they can automatically learn to distinguish complex topological structures.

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