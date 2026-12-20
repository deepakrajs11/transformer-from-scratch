from tokenizer.tokenizer import CharacterTokenizer

text = "I deposited money in the bank."

tokenizer = CharacterTokenizer(text)

encoded = tokenizer.encode(text)

decoded = tokenizer.decode(encoded)

print("Vocabulary:", tokenizer.vocab)
print("Vocabulary size:", tokenizer.vocab_size())
print("Encoded:", encoded)
print("Decoded:", decoded)