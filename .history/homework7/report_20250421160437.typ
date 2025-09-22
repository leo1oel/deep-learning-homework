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
=== Most Computationally Expensive Part of Vanilla Transformer

In a vanilla transformer, the self-attention mechanism is the most computationally expensive component. This is because its complexity is $O(L^2 d)$, where $L$ is the sequence length and $d$ is the embedding dimension. The quadratic dependency on sequence length becomes particularly problematic for long sequences.

The self-attention operation requires:
- Computing attention scores between every pair of tokens (query-key multiplication)
- Applying softmax normalization
- Computing weighted sums of values

This quadratic complexity is the main bottleneck that limits transformers' ability to process long sequences efficiently.

=== Segment-Level Recurrence for Transformers

Based on the Transformer-XL paper, we can design an algorithm that applies truncated BPTT-like training to transformers:

```python
def transformer_with_segment_recurrence(corpus, segment_length=L, memory_length=M):
    # Initialize model parameters
    initialize_parameters()

    # Split corpus into segments
    segments = split_corpus_into_segments(corpus, segment_length)

    # Initialize memory to empty
    memory = None

    for epoch in range(num_epochs):
        total_loss = 0

        for i, segment in enumerate(segments):
          # Step 1: Create extended context by concatenating cached memory and current segment
            if memory is not None:
                # SG means stop-gradient - no backpropagation through memory
                extended_context = concatenate(SG(memory), segment)
            else:
                extended_context = segment

            # Step 2: Forward pass with relative positional encoding
            # (important for handling the concatenated context correctly)
            outputs = transformer_forward(extended_context, relative_pos_encoding=True)

            # Step 3: Only compute loss on the current segment (not the memory part)
            segment_outputs = outputs[-segment_length:]
            loss = compute_loss(segment_outputs, segment)

            # Step 4: Backward pass (gradients only flow through the current segment)
            update_parameters(loss)

            # Step 5: Cache hidden states for next segment
            memory = get_hidden_states(outputs)[-memory_length:]

            total_loss += loss

        print(f"Epoch {epoch}, Loss: {total_loss/len(segments)}")
```
== Problem 2
We'll construct the Parallel WaveNet generation process as a normalizing flow with $L$ layers, showing how each layer transforms a single latent variable.

In a normalizing flow, we transform a simple distribution into a complex one through a sequence of invertible transformations. For Parallel WaveNet:

For the $i$-th layer ($i = 1$ to $L$):

1. Input: Latent variable $z_i ~ cal(N)(0, 1)$
2. Transformation function: $f_i (z_i; z_(1:i-1)) = mu_theta (z_(1:i-1)) + z_i dot.c exp(alpha_theta (z_(1:i-1)))$
3. Output: $x_i = f_i (z_i; z_(1:i-1))$

This transformation is:
- Invertible: $z_i = f_i^(-1)(x_i; z_(1:i-1)) = (x_i - mu_theta (z_(1:i-1))) / exp(alpha_theta (z_(1:i-1)))$
- Has a tractable Jacobian: $((partial x_i) / (partial z_i)) = exp(alpha_theta (z_(1:i-1)))$


The complete flow $F: R^L -> R^L$ is defined as:

$F(z) = (f_1(z_1), f_2(z_2; z_1), dots.c, f_L (z_L; z_(1:L-1)))$

Each layer transforms exactly one dimension of the latent space in an autoregressive manner.

Now we prove that this is a valid flow.

1. Triangular Jacobian: The Jacobian matrix is lower triangular because $x_i$ depends only on $z_1, z_2, dots.c, z_i$

$
J = mat(
    (partial x_1) / (partial z_1), 0 , dots.c , 0;
    (partial x_2) / (partial z_1) , (partial x_2) / (partial z_2) , dots.c , 0;
    dots.v , dots.v , dots.v , dots.v;
    (partial x_L) / (partial z_1) , (partial x_L) / (partial z_2) , dots.c , (partial x_L) / (partial z_L)
)
$

2. Determinant calculation: The determinant is the product of diagonal elements

$
det(J) = product_(i = 1)^L (partial x_i) / (partial z_i) = product_(i = 1)^L exp(alpha_theta (z_(1:i-1))) = exp(sum_(i = 1)^L alpha_theta (z_(1:i-1)))
$

3. Log-likelihood computation: For a base distribution $z ~ cal(N)(0, I)$, the log-likelihood is

$
log p(x) = log p(z) - log|det(J)| = log p(z) - sum_(i = 1)^L alpha_theta (z_(1:i-1))
$

This flow falls into the category of autoregressive flows, where each transformation depends on previous variables, enabling complex distributions while maintaining tractable inference.
== Problem 3

// Let me start by understanding the speculative decoding procedure:

// 1. The draft model $q$ proposes a candidate sequence $y_{1:k}$.
// 2. For each token position $i$, we compute an acceptance probability:
//    $a_i = \min\left(1, \frac{p(y_i | y_{1:i-1}, x)}{q(y_i | y_{1:i-1}, x)}\right)$
// 3. We accept tokens sequentially until a rejection occurs, then sample from the target model.

// I'll approach this proof by considering how we generate tokens position by position.

// ## Step 1: Token-level probability analysis

// For any position $i$, the probability of token $y_i$ appearing in the final sequence is:

// $$P(y_i | y_{1:i-1}, x) = q(y_i | y_{1:i-1}, x) \cdot a_i + \sum_{y'_i \neq y_i} q(y'_i | y_{1:i-1}, x) \cdot (1-a_{y'_i}) \cdot p(y_i | y_{1:i-1}, x)$$

// This represents:
// - Either the draft model proposes $y_i$ and it's accepted
// - Or the draft model proposes some other token $y'_i$ which is rejected, then the target model generates $y_i$

// ## Step 2: Case analysis

// Case 1: When $p(y_i | y_{1:i-1}, x) \leq q(y_i | y_{1:i-1}, x)$
// - $a_i = \frac{p(y_i | y_{1:i-1}, x)}{q(y_i | y_{1:i-1}, x)}$
// - First term: $q(y_i | y_{1:i-1}, x) \cdot a_i = p(y_i | y_{1:i-1}, x)$

// Case 2: When $p(y_i | y_{1:i-1}, x) > q(y_i | y_{1:i-1}, x)$
// - $a_i = 1$
// - First term: $q(y_i | y_{1:i-1}, x)$
// - The second term accounts for the remaining probability: $(p(y_i | y_{1:i-1}, x) - q(y_i | y_{1:i-1}, x))$

// ## Step 3: Proving token-level equivalence

// Let's define $R = \sum_{y'_i} q(y'_i | y_{1:i-1}, x) \cdot (1-a_{y'_i})$, the probability of rejection.

// For all tokens $y_i$, we can show:
// $$P(y_i | y_{1:i-1}, x) = p(y_i | y_{1:i-1}, x)$$

// This is because our acceptance probability $a_i$ is specifically designed to ensure this property through rejection sampling at each step.

// ## Step 4: Joint probability

// Since we've shown that at each position $i$, the token distribution matches the target model:
// $$P(y_i | y_{1:i-1}, x) = p(y_i | y_{1:i-1}, x)$$

// By the chain rule of probability, the joint distribution of the entire sequence is:
// $$\pi(y_{1:k} | x) = P(y_1 | x) \cdot P(y_2 | y_1, x) \cdot \ldots \cdot P(y_k | y_{1:k-1}, x)$$
// $$\pi(y_{1:k} | x) = p(y_1 | x) \cdot p(y_2 | y_1, x) \cdot \ldots \cdot p(y_k | y_{1:k-1}, x) = p(y_{1:k} | x)$$

// Therefore, $\pi(y_{1:k} | x) = p(y_{1:k} | x)$, which proves that speculative decoding preserves the target model's distribution.