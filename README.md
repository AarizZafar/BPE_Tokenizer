# Tokenizer

This folder contains a small Byte Pair Encoding (BPE) tokenizer implementation.

BPE is a tokenization technique that starts with very small pieces of text, usually
individual bytes or characters, and repeatedly merges the most common neighboring
pairs. Over time, common text patterns become single tokens. For example, frequent
pieces like `th`, `ing`, or common word parts can be represented more compactly.

The main idea is:

1. Start with basic text units.
2. Count which adjacent pairs appear most often.
3. Merge the most frequent pair into a new token.
4. Repeat until the tokenizer has learned the desired number of tokens.

BPE is useful because it can handle both common words and unfamiliar words. Common
text gets compressed into larger tokens, while rare or new words can still be
represented using smaller pieces.

In this project, the `minbpe` package contains the tokenizer code, and the
`tests` folder contains pytest tests for checking that the tokenizer behavior is
working correctly.
