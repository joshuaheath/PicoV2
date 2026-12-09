from helpers import *
import json
from Vocab import *


def main():

    data = load_data(BASE_DIR / "training_data.csv")
    print(type(data))
    print(len(data))      # 52

    tokens, slots, intents = data[1]
    print("Tokens: ",tokens)
    print(type(tokens))

    print("Slot: ",slots)
    print(type(slots))

    print("Intent: ",intents)
    print(type(intents))

    exit()

    # 
    v = Vocab()
    print (v.id_to_word)                # should be ["<PAD>", "<UNK>"]
    v.build(tokens)                 # gives each word a unique id, adds to the vocab
    print(len(v))                      # how many unique words + 2?

    # Get the ids for the first sentence
    sentence1 = v.encode(tokens[0])       # makes ids a list of the ids for each word in the first sentence
    sentence2 = v.encode(tokens[1])       
    sentence3 = v.encode(tokens[2])       

    
    v.save("vocab.json")               # saves the vocab to a file, so you can load it later
    v2 = Vocab.load("vocab.json")      # makes a new vocab object witht the same words and ids as v
    print(v2.encode(tokens[0]) == tokens)   # compares the ides of the first sentence in theh new vocab with the old
    print (v2.decode(sentence1))
    print (v2.decode(sentence2))
    print (v2.decode(sentence3))

    return 0
if __name__ == "__main__":
    main()