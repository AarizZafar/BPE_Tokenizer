import unicodedata

def get_stats(ids, counts=None):
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]): 
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, idx):
    newids = []
    i = 0
    while i < len(ids):
        if ids[i] == pair[0] and i < len(ids) - 1 and ids[i+1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids


def replace_control_characters(s: str) -> str:
    r"""
    Replace invisible Unicode control-like characters with visible escapes.
    Examples:
        >>> replace_control_characters("hi\nbye")
        'hi\\u000abye'

        >>> replace_control_characters("hello world")
        'hello world'
    """
    chars: list[str] = []       # Store each printable or converted character separately.

    for ch in s:
        # Get the Unicode category of the current character.
        #   "h"  -> "Ll"  (lowercase letter)
        #   "1"  -> "Nd"  (decimal number)
        #   "\n" -> "Cc"  (control character)
        category = unicodedata.category(ch)

        # Unicode categories beginning with "C" represent control-like
        # characters. If this character is not control-like, preserve it.
        if not category.startswith("C"):
            chars.append(ch)

        else:
            code_point = ord(ch)             # Convert the character into its integer Unicode code point. #   ord("\n")   -> 10
            visible_escape = f"\\u{code_point:04x}" # Convert the code point to lowercase hexadecimal with at least #   10 -> "000a" -> "\u000a"
            chars.append(visible_escape)
    return "".join(chars)
                                                

def render_token(t:bytes) -> str:                    # t = b'hello\n'   # a bytes object
    s = t.decode('utf-8', errors='replace')          # b'hello\n'  →  'hello\n'
    s = replace_control_characters(s)                # 'hello\n'  →  'hello\u000a'
    return s                                         # → 'hello\u000a'


class Tokenizer:
    def __init__(self):
        self.merges = {}                    # (int, int) -> int
        self.pattern = ""                   # str
        self.special_tokens = {}            # str -> int {'<|endoftext|>' : 100257}
        self.vocab = self._build_vocab()    # int -> bytes

    def train(self, text, vocab_size, verbose=True):
        ...

    def encode(self, text):
        ...

    def _build_vocab(self):
        '''
        (104, 101) → 256
        vocab[256] = vocab[104] + vocab[101]
                   = b'h'       + b'e'

        special = "<|endoftext|>", idx = 50256
        vocab[50256] = "<|endoftext|>".encode('utf-8')
             = b'<|endoftext|>'

        return vocab = {
            0:     b'\x00'          ← raw byte
            ...
            97:    b'a'             ← raw byte
            ...
            255:   b'\xff'          ← raw byte
            256:   b'he'            ← merged token
            257:   b'hel'           ← merged token
            258:   b'hell'          ← merged token
            ...
            50256: b'<|endoftext|>' ← special token
            50257: b'<|im_start|>'  ← special token
        }
        '''
        vocab = {idx:bytes([idx]) for idx in range(256)}  # BUG 2 FIXED - range(250) → range(256)
        for (p0, p1), idx in self.merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]
        for special, idx in self.special_tokens.items():
            vocab[idx] = special.encode('utf-8')
        return vocab

    def save(self, file_prefix):
        """
        Saves two files: file_prefix.model and file_prefix.vocab

        model file (critical):
        ----------------------
        - used by load() to reconstruct the tokenizer
        - contains everything needed to rebuild the tokenizer
        - format:
            minbpe v1                   (1) version
            ?\p{L}+| ?\p{N}+|...        (2) regex pattern
            2                           (3) number of special tokens
            <|endoftext|> 256           (4) special tokens
            <|im_start|>  257
            104 101                     (5) merges
            258 108

        vocab file (human readable):
        ----------------------------
        - just for human inspection, NOT used by load()
        - shows the merge tree visually
        - format:
            [h] 104                     raw byte token  (leaf)          (6)
            [e] 101                     raw byte token  (leaf)
            ... (all 256 raw byte tokens)
            [h][e] -> [he] 258          merged token    (parent)
            [he][l] -> [hel] 259        merged token    (parent)
        """

        # -------------------------------------------------------------------------
        # PART 1 — write the model file
        # -------------------------------------------------------------------------
        # example setup:
        # self.pattern        = r" ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+"
        # self.special_tokens = {"<|endoftext|>": 256, "<|im_start|>": 257}
        # self.merges         = {(104, 101): 258, (258, 108): 259}
        #                         h + e = 258    he + l = 259

        model_file = file_prefix + '.model'

        with open(model_file, 'w') as f:
            f.write('minbpe v1\n')                                 # (1) write version
            f.write(f'{self.pattern}\n')                           # (2) write regex pattern
            f.write(f'{len(self.special_tokens)}\n')               # (3) write number of special tokens

            for special, idx in self.special_tokens.items():       # (4) write each special token and its id
                f.write(f'{special} {idx}\n')

            for idx1, idx2 in self.merges:                         # (5) write each merge pair
                f.write(f'{idx1} {idx2}\n')

        # model file contents completed:

        # -------------------------------------------------------------------------
        # PART 2 — write the vocab file (separate block)
        # -------------------------------------------------------------------------

        vocab_file = file_prefix + '.vocab'
        inverted_merges = {idx: pair for pair, idx in self.merges.items()}   # before: {(104, 101): 258, (258, 108): 259}   after:  {258: (104, 101), 259: (258, 108)} now we can ask: given token id 258, what two tokens made it?

        with open(vocab_file, 'w', encoding='utf-8') as f:
            for idx, token in self.vocab.items():
                s = render_token(token)

                if idx in inverted_merges:                     # (6)
                    idx0, idx1 = inverted_merges[idx]          # find the two children of this merged token
                    s0 = render_token(self.vocab[idx0])        # render child 1  e.g. [h]
                    s1 = render_token(self.vocab[idx1])        # render child 2  e.g. [e]
                    f.write(f"[{s0}][{s1}] -> [{s}] {idx}\n")  # e.g. "[h][e] -> [he] 258"
                else:
                    f.write(f"[{s}] {idx}\n")                 # leaf token, raw byte or special e.g. "[h] 104"

    def load(self, model_file):
        assert model_file.endswith('.model')         # checking loading the right file type
        merges = {}                                  # filled with merge pairs
        special_tokens = {}                          # filled with special tokens
        idx = 256
        with open(model_file, 'r', encoding='utf-8') as f:
            version = f.readline().strip()
            assert version == "minbpe v1"
            self.pattern = f.readline().strip()      # reads second line → " ?\p{L}+| ?\p{N}+|..."
            num_special = int(f.readline().strip())  # reads third line , num_special = 2

            for _ in range(num_special):
                special, special_idx = f.readline().strip().split()
                special_tokens[special] = int(special_idx)

            for line in f:
                idx1, idx2 = map(int, line.split())
                merges[(idx1, idx2)] = idx
                idx += 1

        self.merges = merges
        self.special_tokens = special_tokens
        self.vocab = self._build_vocab()