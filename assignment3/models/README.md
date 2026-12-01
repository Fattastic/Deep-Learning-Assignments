# Model components
- baseline.py: embedding, pooling and classifier.
- attention.py: simple self-attention; extend with full multi-head attention without breaking the existing interface.
- transformer.py (to be added): position embeddings, transformer blocks, classification stack.
- autoregressive.py (to be added): causal transformer with vocabulary projection at every position.

Prefer shared layers over duplicated models. Later components are assigned to the respective group members.
