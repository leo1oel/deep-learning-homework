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

In a vanilla transformer, the self-attention mechanism is the most computationally expensive component. This is because its complexity is $O(L^2 d)$, where L is the sequence length and d is the embedding dimension. The quadratic dependency on sequence length becomes particularly problematic for long sequences.

// The self-attention operation requires:
// - Computing attention scores between every pair of tokens (query-key multiplication)
// - Applying softmax normalization
// - Computing weighted sums of values

// This quadratic complexity is the main bottleneck that limits transformers' ability to process long sequences efficiently.

// # Segment-Level Recurrence for Transformers

// Based on the Transformer-XL paper, we can design an algorithm that applies truncated BPTT-like training to transformers:

// ```python
// def train_transformer_with_segment_recurrence(corpus, segment_length=L, memory_length=M):
//     # Initialize model parameters
//     initialize_parameters()

//     # Split corpus into segments
//     segments = split_corpus_into_segments(corpus, segment_length)

//     # Initialize memory to empty
//     memory = None

//     for epoch in range(num_epochs):
//         total_loss = 0

//         for i, segment in enumerate(segments):
//             # Step 1: Create extended context by concatenating cached memory and current segment
//             if memory is not None:
//                 # SG means stop-gradient - no backpropagation through memory
//                 extended_context = concatenate(SG(memory), segment)
//             else:
//                 extended_context = segment

//             # Step 2: Forward pass with relative positional encoding
//             # (important for handling the concatenated context correctly)
//             outputs = transformer_forward(extended_context, use_relative_pos_encoding=True)

//             # Step 3: Only compute loss on the current segment (not the memory part)
//             segment_outputs = outputs[-segment_length:]
//             loss = compute_loss(segment_outputs, segment)

//             # Step 4: Backward pass (gradients only flow through the current segment)
//             update_parameters(loss)

//             # Step 5: Cache hidden states for next segment
//             memory = get_hidden_states(outputs)[-memory_length:]

//             total_loss += loss

//         print(f"Epoch {epoch}, Loss: {total_loss/len(segments)}")
// ```

// ## Key features of this approach:

// 1. **Segment-level processing**: Instead of processing the entire sequence at once, we break it into manageable segments.

// 2. **State reuse with stop-gradient**: We reuse hidden states from previous segments, but apply stop-gradient to prevent backpropagation through them.

// 3. **Relative positional encoding**: This enables the model to maintain correct positional information when processing concatenated segments.

// 4. **Memory caching**: By caching hidden states from previous segments, we allow information to flow across segment boundaries.

// This approach significantly reduces memory requirements during training while still enabling the model to capture long-range dependencies, similar to how truncated BPTT works for RNNs.
== Problem 2
== Problem 3