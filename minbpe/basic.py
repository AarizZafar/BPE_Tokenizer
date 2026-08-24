from .base import Tokenizer, get_stats, merge
import os

class BasicTokenizer(Tokenizer):
    def __init__(self):
        super().__init__()

    def train(self, text, vocab_size, verbose=False):
        '''
            vocab_size - the final vocabulary size we want after training.

            BASIC TOKENIZER — one flat list, no regex splitting
            "hello world dog. dog!"
                    ↓  encode entire text as one flat byte sequence
            [104, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100, 32, 100, 111, 103, 46, ...]

            PROBLEM:
                "dog." → d, o, g, . all sitting next to each other in the same list
                BPE sees g+. as a valid pair → might merge into dirty token
                this is why RegexTokenizer exists — to prevent this
        '''
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        text_bytes = text.encode('utf-8')                   # raw bytes - b'hello'             = b'\x68\x65\x6c\x6c\x6f' 
        ids = list(text_bytes)                              # list of integers in range 0..255 = [104, 101, 108, 108, 111]
        vocab = {idx: bytes([idx]) for idx in range(256)}   # int : bytes - 104 : b'h'                     = {0: b'\x00', 1: b'\x01', ... . .}
        merges = {}                                         # (int, int) : int                 = {(104, 101): 256, (32, 116):  257 .... . . }

        for i in range(num_merges):
            stats = get_stats(ids)
            pair  = max(stats, key=stats.get)               # key = use the values to get the max occuring pair number
            idx   = 256 + i
            ids   = merge(ids, pair, idx)
            merges[pair] = idx                              
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]   
            if verbose:
                print(f"merge {i+1:>3}/{num_merges}: {str(pair):>12} -> {idx:>5} ({vocab[idx]!r:>10}) had {stats[pair]:>5} occurrences")

        self.merges = merges   # used in encode()
        self.vocab  = vocab    # used in decode()

    def decode(self, ids, verbose=False):                                     # [266, 111]       
        '''        
            given ids (list of integers), return Python string
        '''           
        text_bytes = b"".join(self.vocab[idx] for idx in ids)  # ['0x68', '0x65', '0x6c', '0x6c', '0x6f'] = [104, 101, 108, 108, 111]
        text = text_bytes.decode("utf-8", errors="replace")    # hello
        if verbose:
            print('ids        : ', ids)
            for idx in ids: 
                if idx in self.vocab and len(self.vocab[idx]) > 1:
                    print(f'{idx}        :  {list(self.vocab[idx])}')
            print('text_bytes : ',list(text_bytes))
        return text

    def encode(self, text, verbose=False):         # text = hello
        tokens = list(text.encode('utf-8'))        # list(text.encode('utf-8')) = [104, 101, 108, 108, 111]

        while True:
            stats = get_stats(tokens)              # get all pairs and their counts
            best_pair = None                       # find the best pair to merge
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
            idx    = self.merges[best_pair]        # idx = 256

            if verbose:             
                print(f"  best pair    : {str(best_pair):<10} → {idx}")
            
            tokens = merge(tokens, best_pair, idx)

        return tokens                               # [104, 101, 108, 108, 111] → [256, 108, 108, 111]

if __name__ == "__main__":

    text = """
        hello world hello world hello
        the cat sat on the mat
        the dog ran in the park
        he said hello to the cat
        she said hello to the dog
        dog. dog! dog? cat. cat!
    """

    print("-" * 60)
    print("TRAINING:")
    tokenizer = BasicTokenizer()
    tokenizer.train(text, vocab_size=276, verbose=True)
    print()

    # -----------------------------------------------------------------------
    # encode
    # -----------------------------------------------------------------------
    print("-" * 60)
    print("ENCODING:")
    # test_strings = ["hello", "the cat", "hello world", "dog.", "dog!"]
    test_strings = ["hello"]

    for s in test_strings:
        print(f"encode({s!r})")
        print(f'Bytes original : {list(s.encode("utf-8"))}')
        encoded = tokenizer.encode(s, True)
        print(f"  encoded      → {encoded}")
        print(f"               → {len(s.encode('utf-8'))} bytes → {len(encoded)} bytes")
        print()

    # -----------------------------------------------------------------------
    # decode
    # -----------------------------------------------------------------------
    print("-" * 60)
    print("DECODING:")
    for s in test_strings:
        encoded = tokenizer.encode(s)
        decoded = tokenizer.decode(encoded, True)
        print(f"'{s}' → encode → decode → '{decoded}'")
    print()

    # -----------------------------------------------------------------------
    # roundtrip check
    # -----------------------------------------------------------------------
    print("-" * 60)
    print("ROUNDTRIP CHECK:")
    encoded      = tokenizer.encode(text)
    decoded      = tokenizer.decode(encoded)
    roundtrip_ok = decoded == text
    print(f"  original : {len(text)} characters")
    print(f"  encoded  : {len(encoded)} tokens")
    print(f"  decoded  : {len(decoded)} characters")
    print(f"  match    : {'YES' if roundtrip_ok else 'NO'}")
    print()

    # -----------------------------------------------------------------------
    # compression ratio
    # -----------------------------------------------------------------------
    print("-" * 60)
    print("COMPRESSION:")
    original_bytes = len(text.encode('utf-8'))
    token_count    = len(tokenizer.encode(text))
    ratio          = original_bytes / token_count
    print(f"  original bytes : {original_bytes}")
    print(f"  token count    : {token_count}")
    print(f"  compression    : {ratio:.2f}x")
    print()


    '''
        Dirty merges don't happen because ('dog.') -> (g, .) (BOUNDARY PAIRING PROBLEM)
        was too rare in training to earn a merge slot and at encode time, anything without 
        a matching merge rule just stays as individual bytes.
    '''
    # -----------------------------------------------------------------------
    # Dirty merge check
    # -----------------------------------------------------------------------
    print('-'*60)
    print('DIRTY MERGE CHECK')
    dirty_strings = ["dog.", "dog!", "dog?", "cat.", "cat!cat"]
    for s in dirty_strings:
        encoded = tokenizer.encode(s)
        decoded_tokens = [tokenizer.decode([t]) for t in encoded]
        print(f"  '{s}' → {encoded}")
        print(f"         → {decoded_tokens}")
        for token in decoded_tokens:
            if len(token) > 1 and any(p in token for p in ['.', '!', '?']):
                print(f" dirty merge — '{token}' has letter+punctuation in one token")
            else:
                print(f" clean")
        print()

    # -----------------------------------------------------------------------
    # save and load
    # -----------------------------------------------------------------------
    print("-" * 60)
    print("SAVE AND LOAD:")

    os.makedirs("models", exist_ok=True)
    tokenizer.save("models/basic_test")
    print("  saved → models/basic_test.model")
    print("  saved → models/basic_test.vocab")

    tokenizer2 = BasicTokenizer()
    tokenizer2.load("models/basic_test.model")
    print("  loaded → models/basic_test.model")

    print()
    print("  verifying loaded tokenizer matches original:")
    for s in test_strings:
        enc1  = tokenizer.encode(s)
        enc2  = tokenizer2.encode(s)
        match = "✅" if enc1 == enc2 else "❌"
        print(f"  {match}  '{s}' → original: {enc1}  loaded: {enc2}")
    print()

    print("=" * 60)
    print("DONE")