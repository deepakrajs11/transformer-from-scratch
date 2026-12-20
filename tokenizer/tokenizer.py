class CharacterTokenizer:

    def __init__(self, text):

        # Extract unique characters
        self.vocab = sorted(set(text))

        # Character to integer
        self.stoi = {
            ch: i for i, ch in enumerate(self.vocab)
        }

        # Integer to character
        self.itos = {
            i: ch for i, ch in enumerate(self.vocab)
        }

    def encode(self, text):

        return [self.stoi[ch] for ch in text]

    def decode(self, token_ids):

        return ''.join(
            self.itos[token_id] for token_id in token_ids
        )

    def vocab_size(self):

        return len(self.vocab)