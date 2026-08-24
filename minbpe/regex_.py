import regex as re
from .base import Tokenizer, get_stats, merge
import os

GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""


class RegexTokenizer(Tokenizer):

    def __init__(self, pattern=None):
        super().__init__()
        self.pattern                = GPT4_SPLIT_PATTERN if pattern is None else pattern
        self.compiled_pattern       = re.compile(self.pattern)
        self.special_tokens         = {}
        self.inverse_special_tokens = {}

    def train(self, text, vocab_size, verbose=False):
        '''
        STEP 1 — regex splits text into chunks:

            "hello world dog. dog!"
                     ↓
            ["hello", " world", " dog", ".", " dog", "!"]

        STEP 2 — each chunk encoded to bytes separately:

            "hello" → [104, 101, 108, 108, 111]
            " world"→ [32, 119, 111, 114, 108, 100]
            " dog"  → [32, 100, 111, 103]
            "."     → [46]
            " dog"  → [32, 100, 111, 103]
            "!"     → [33]

            ids = [
                [104, 101, 108, 108, 111],      ← chunk 1
                [32, 119, 111, 114, 108, 100],  ← chunk 2
                [32, 100, 111, 103],            ← chunk 3
                [46],                           ← chunk 4
                [32, 100, 111, 103],            ← chunk 5
                [33],                           ← chunk 6
            ]

        KEY POINT:
            "dog" and "." are in separate chunks
            so g+. pair is NEVER considered → no dirty merges
            but "dog" appears in chunk 3 AND chunk 5
            so their pairs both contribute to stats correctly
        '''

        assert vocab_size >= 256
        num_merges = vocab_size - 256

        text_chunks = re.findall(self.compiled_pattern, text)    # split text into chunks using regex "hehe dog.dog" → ["hehe", " dog", ".", "dog"]
        ids = [list(ch.encode("utf-8")) for ch in text_chunks]   # encode each chunk into bytes separately ["hehe",.. . .] → [[104, 101, 104, 101], . . ...] 

        vocab  = {idx: bytes([idx]) for idx in range(256)}   # int : bytes                      = {0: b'\x00', 1: b'\x01', ... . .}
        merges = {}                                          # (int, int) : int                 = {(104, 101): 256, (32, 116):  257 .... . . }

        for i in range(num_merges):
            # -------------------------------------------------------------------
            # collect pair statistics across ALL chunks into one stats dict
            # -------------------------------------------------------------------
            # we pass the same stats dict to get_stats each time
            # so counts accumulate across all chunks
            #
            # example after all chunks processed:
            # stats = {
            #     (104, 101): 2,    ← h+e, found in chunk 1 twice
            #     (101, 104): 1,    ← e+h
            #     (32,  100): 1,    ← space+d
            #     (100, 111): 2,    ← d+o, found in chunk 2 AND chunk 4
            #     (111, 103): 2,    ← o+g, found in chunk 2 AND chunk 4
            # }
            # NOTE: g+. pair is NEVER here because "g" and "." are in separate chunks
            stats = {}
            for chunk_ids in ids:
                get_stats(chunk_ids, stats)  # updates same stats dict each time

            pair = max(stats, key=stats.get)                # key = use the values to get the max occuring pair number
            idx = 256 + i
            ids = [merge(chunk_ids, pair, idx) for chunk_ids in ids]
            merges[pair] = idx                              # (104, 101) → 256
            vocab[idx]   = vocab[pair[0]] + vocab[pair[1]]  # vocab[256] = b'h' + b'e' = b'he'

            if verbose:
                print(f"merge {i+1:>3}/{num_merges}: {str(pair):>12} -> {idx:>5} ({vocab[idx]!r:>10}) had {stats[pair]:>5} occurrences")

        self.merges = merges  # used in encode()
        self.vocab  = vocab   # used in decode()

    def load(self, model_file):
        super().load(model_file)
        self.compiled_pattern = re.compile(self.pattern)
        self.inverse_special_tokens = {
            idx: token for token, idx in self.special_tokens.items()
        }

    def register_special_tokens(self, special_tokens):
        # special_tokens is a dictionary of str -> int
        # example: {"<|endoftext|>": 100257}
        self.special_tokens = special_tokens
        self.inverse_special_tokens = {v: k for k, v in special_tokens.items()} # inverse flips it around → {100257: "<|endoftext|>"} so we can look up by id during decode


    def decode(self, ids, verbose=False):                             # ids = [257, 108, 111, 50256]
        part_bytes = []                                               # collect bytes for each token

        for idx in ids:
            if idx in self.vocab:                                     # 257 in self.vocab → YES
                part_bytes.append(self.vocab[idx])                    # self.vocab[257] = b'hel'  part_bytes = [b'hel']

            elif idx in self.inverse_special_tokens:                  # special token — not in vocab, stored separately, self.inverse_special_tokens = {50256: '<|endoftext|>'} - part_bytes = [b'hel', b'l', b'o', b'<|endoftext|>']
                part_bytes.append(self.inverse_special_tokens[idx].encode('utf-8'))

            else:
                raise ValueError(f"invalid token id: {idx}")

        text_bytes = b"".join(part_bytes)                             # b"".join([b'hel', b'l', b'o', b'<|endoftext|>']) = b'hello<|endoftext|>'
        text       = text_bytes.decode('utf-8', errors='replace')     # 'hello<|endoftext|>'

        if verbose:
            print('ids        :', ids)
            for idx in ids: 
                if (idx in self.vocab) and (len(self.vocab[idx]) > 1): print(f"{idx:<11}: {list(self.vocab[idx])}")
                elif (idx in self.inverse_special_tokens) and (len(self.inverse_special_tokens[idx]) > 1): print(f"{idx:<11}: {self.inverse_special_tokens[idx].encode('utf-8')}")
            print('text_bytes : ',list(text_bytes))

        return text                                                   # → 'hello<|endoftext|>'

    def _encode_chunk(self, text_bytes, verbose=False):               # text_bytes       = b'hello' 
        tokens = list(text_bytes)                                     # list(text_bytes) = [104, 101, 108, 108, 111]

        while True:
            stats = get_stats(tokens)                                 # get all pairs and their counts
            best_pair = None                                          # find the best pair to merge
            best_idx  = float('inf')

            # looping is done so that we do earlier merges first and then move on to the later merges
            # Why Earlier First? - Because later merges were built on top of earlier merges.
            for pair in stats:
                if pair in self.merges:
                    if self.merges[pair] < best_idx:
                        best_idx  = self.merges[pair]
                        best_pair = pair

            if best_pair is None:
                break
            idx = self.merges[best_pair]                              # idx = 256

            if verbose:             
                print(f"  best pair      : {str(best_pair):<10} → {idx}")

            tokens = merge(tokens, best_pair, idx)                    # [104, 101, 108, 108, 111] → [256, 108, 108, 111]

        return tokens

    def encode_ordinary(self, text, verbose=False):   # text = 'dog.cat<|endoftext|>'
        '''
            special tokens treated as plain text in this function.
        '''
        text_chunk = re.findall(self.compiled_pattern, text)  # ["dog", ".", "cat", "<|", "endoftext", "|>"]  , <|endoftext|> is NOT treated as a special token here ignoring special tokens and just treats everything as plain text.

        if verbose:
            print('text_chunk       :', text_chunk)
            print(f'Bytes original   : {list(text.encode("utf-8"))}')

        ids = []
        for chunk in text_chunk:
            chunk_bytes = chunk.encode('utf-8')               # "dog".encode("utf-8") - b'dog' = [100, 111, 103]
            chunk_ids   = self._encode_chunk(chunk_bytes,verbose)
            ids.extend(chunk_ids)
        return ids                                            # [257, 46, 259, 60, 124, 101, 110, 100, 111, 102, 116, 101, 120, 116, 124, 62]

    def encode(self, text, allowed_special="none_raise", verbose=False):
        '''
        SETUP:
            self.special_tokens = {"<|endoftext|>": 50256, "<|im_start|>": 50257}
            self.merges = {
                (100, 111): 256,   # d + o  = "do"
                (256, 103): 257,   # do + g = "dog"
                (99,  97):  258,   # c + a  = "ca"
                (258, 116): 259,   # ca + t = "cat"
            }

            text            = "dog<|endoftext|>cat"
            allowed_special = "all"

        WHY THIS FUNCTION EXISTS:
            encode_ordinary() always treats special-token strings as ordinary text.
            
            encode() can instead recognize registered special tokens and
            map them directly to their dedicated token IDs.

            Example:
                "<|endoftext|>" → 50256

        allowed_special OPTIONS:
            "all"        → treat ALL special tokens as special
            "none"       → ignore ALL special tokens, treat as plain text
            "none_raise" → CRASH if any special token found in text (default)
            a set        → only treat SPECIFIC special tokens as special
        '''

        special = None
        if allowed_special == 'all':
            special = self.special_tokens  # special = {"<|endoftext|>": 50256, "<|im_start|>": 50257} all special tokens will be handled properly

        elif allowed_special == 'none':
            special = {}                   # no special tokens → everything treated as plain text

        elif allowed_special == 'none_raise':
            # check every special token is NOT in the text
            # if any special token IS found → AssertionError → crash
            # example: text = "dog<|endoftext|>cat"
            #     "<|endoftext|>" in text → True → assert fails → CRASH
            special = {}
            assert all(token not in text for token in self.special_tokens)

        elif isinstance(allowed_special, set):
            special = {k: v for k, v in self.special_tokens.items() if k in allowed_special}
            # only keep special tokens that are in the allowed set
            # example: allowed_special = {"<|endoftext|>"}
            #     special = {"<|endoftext|>": 50256}   ← only this one
            #     <|im_start|> ignored

        else:
            raise ValueError(f"allowed_special={allowed_special} not understood")

        if not special:
            return self.encode_ordinary(text,verbose)  # special is empty dict {} → nothing special to handle - use encode_ordinary

        special_pattern = "(" + "|".join(re.escape(k) for k in special) + ")"   # build regex pattern from special tokens
        # re.escape("<|endoftext|>") → r"\<\|endoftext\|\>"
        # re.escape("<|im_start|>")  → r"\<\|im_start\|\>"
        # "|".join(...)              → r"\<\|endoftext\|\>|\<\|im_start\|\>"
        # wrap in ()                 → r"(\<\|endoftext\|\>|\<\|im_start\|\>)"
        #
        # WHY () CAPTURING GROUP:
        #     WITHOUT () → re.split throws away the delimiter
        #         re.split(r"\<\|endoftext\|\>", "dog<|endoftext|>cat")  → ["dog", "cat"]   ← <|endoftext|> is GONE
        #
        #     WITH () → re.split keeps the delimiter
        #         re.split(r"(\<\|endoftext\|\>)", "dog<|endoftext|>cat") → ["dog", "<|endoftext|>", "cat"]   ← kept 
        
        special_chunks = re.split(special_pattern, text)                        # text = "dog<|endoftext|>cat" → ["dog", "<|endoftext|>", "cat"]
        ids = []
        for part in special_chunks:
            if part in special:  # "<|endoftext|>" - special token = 50256 | look up its id directly - no BPE needed
                ids.append(special[part])
            else:                # chunk is plain text, run encode_ordinary on it - "dog" → [257] , "cat" → [259]
                ids.extend(self.encode_ordinary(part,verbose))
        return ids

        # FINAL OUTPUT:
        # chunk "dog"           → encode_ordinary → [257]
        # chunk "<|endoftext|>" → special dict    → [50256]
        # chunk "cat"           → encode_ordinary → [259]
        # → [257, 50256, 259]

if __name__ == "__main__":

    text = """
        hello world hello world hello
        the cat sat on the mat
        the dog ran in the park
        he said hello to the cat
        she said hello to the dog
        dog. dog! dog? cat. cat!
    """

    # -----------------------------------------------------------------------
    # train
    # -----------------------------------------------------------------------
    print("-" * 60)
    print("TRAINING:")
    tokenizer = RegexTokenizer()                         
    tokenizer.train(text, vocab_size=276, verbose=True)
    print()

    # -----------------------------------------------------------------------
    # encode ordinary
    # -----------------------------------------------------------------------
    print("-" * 60)
    print("ENCODE ORDINARY:")
    test_strings = ["hello<|endoftext|>cat"]

    for s in test_strings:
        print(f"encode({s!r})")
        encoded = tokenizer.encode_ordinary(s,True)
        print(f"  encoded        → {encoded}")
        print(f"                 → {len(s.encode('utf-8'))} bytes → {len(encoded)} tokens")
        print()

    # -----------------------------------------------------------------------
    # regex boundary demo
    # -----------------------------------------------------------------------
    print("-" * 60)
    print("REGEX BOUNDARY DEMO:")

    test_strings = ["dog.", "dog!", "dog?", "cat.", "cat!"]

    for s in test_strings:
        chunks = re.findall(tokenizer.compiled_pattern, s)
        encoded = tokenizer.encode_ordinary(s)

        print("-" * 30)
        print(f"  text    : {s!r}")
        print(f"  chunks  : {chunks}")
        print(f"  tokens  : {encoded}")

        if len(chunks) > 1:
            print("  ✓ regex created separate chunks; BPE cannot merge across them")
        else:
            print("  → text was kept in a single regex chunk")

    # -----------------------------------------------------------------------
    # register special tokens
    # -----------------------------------------------------------------------
    print("-" * 60)
    print("REGISTERING SPECIAL TOKENS:")
    tokenizer.register_special_tokens({
        "<|endoftext|>": 50256,
        "<|im_start|>":  50257,
    })
    print(f"  special_tokens         : {tokenizer.special_tokens}")
    print(f"  inverse_special_tokens : {tokenizer.inverse_special_tokens}")
    print()

    # -----------------------------------------------------------------------
    # encode with special tokens
    # -----------------------------------------------------------------------
    print("-" * 60)
    print("ENCODE WITH SPECIAL TOKENS:")

    special_test_strings = [
        ("dog<|endoftext|>cat",   "all"),
        ("dog cat",               "all"),
        ("dog cat",               "none"),
        ("dog<|endoftext|>cat",   "none"),
    ]
    for s, mode in special_test_strings:
        encoded = tokenizer.encode(s, allowed_special=mode)
        print(f"  encode({s!r}, allowed_special={mode!r})")
        print(f"    → {encoded}")
        print()

    # -----------------------------------------------------------------------
    # none_raise crash demo
    # -----------------------------------------------------------------------
    print("-" * 60)
    print("NONE_RAISE CRASH DEMO:")
    try:
        tokenizer.encode("dog<|endoftext|>cat", allowed_special="none_raise")
        print("  ❌ should have crashed but did not")
    except AssertionError:
        print("  ✅ correctly crashed — special token found in text")
    print()

    # -----------------------------------------------------------------------
    # decode
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("DECODING:")
    for s in test_strings:
        encoded = tokenizer.encode_ordinary(s)
        decoded = tokenizer.decode(encoded, True)
        match   = "✅" if decoded == s else "❌"
        print(f"  {match}  '{s}' → encode → decode → '{decoded}'")
    print()

    # -----------------------------------------------------------------------
    # roundtrip check
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("ROUNDTRIP CHECK:")
    encoded      = tokenizer.encode_ordinary(text)
    decoded      = tokenizer.decode(encoded)
    roundtrip_ok = decoded == text
    print(f"  original : {len(text)} characters")
    print(f"  encoded  : {len(encoded)} tokens")
    print(f"  decoded  : {len(decoded)} characters")
    print(f"  match    : {'✅ YES' if roundtrip_ok else '❌ NO'}")
    print()

    # -----------------------------------------------------------------------
    # compression ratio
    # NOTE : BPE cannot merge across that boundary. hence the compression ration may reduce compared to basic.py compression
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("COMPRESSION:")
    original_bytes = len(text.encode('utf-8'))
    token_count    = len(tokenizer.encode_ordinary(text))
    ratio          = original_bytes / token_count
    print(f"  original bytes : {original_bytes}")
    print(f"  token count    : {token_count}")
    print(f"  compression    : {ratio:.2f}x")
    print()

    # -----------------------------------------------------------------------
    # save and load
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("SAVE AND LOAD:")

    os.makedirs("models", exist_ok=True)
    tokenizer.save("models/regex_test")
    print("  saved → models/regex_test.model")
    print("  saved → models/regex_test.vocab")

    tokenizer2 = RegexTokenizer()
    tokenizer2.load("models/regex_test.model")
    tokenizer2.register_special_tokens({
        "<|endoftext|>": 50256,
        "<|im_start|>":  50257,
    })
    print("  loaded → models/regex_test.model")

    print()
    print("  verifying loaded tokenizer matches original:")
    for s in test_strings:
        enc1  = tokenizer.encode_ordinary(s)
        enc2  = tokenizer2.encode_ordinary(s)
        match = "✅" if enc1 == enc2 else "❌"
        print(f"  {match}  '{s}' → original: {enc1}  loaded: {enc2}")
    print()

    print("=" * 60)
    print("DONE")
