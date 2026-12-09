from helpers import *
import json
from Vocab import *


def main():
    sentences = [tokenize(normalize(s)) for s in [
    "set a timer for 30 minutes",
    "play doubt by twenty one pilots on spotify",
    "remind me to take the dog out at 8pm",
    ]]

    
    v = Vocab()
    print (v.id_to_word)                # should be ["<PAD>", "<UNK>"]
    v.build(sentences)                 # gives each word a unique id, adds to the vocab
    print(len(v))                      # how many unique words + 2?

    # Get the ids for the first sentence
    sentence1 = v.encode(sentences[0])       # makes ids a list of the ids for each word in the first sentence
    sentence2 = v.encode(sentences[1])       
    sentence3 = v.encode(sentences[2])       

    
    v.save("vocab.json")               # saves the vocab to a file, so you can load it later
    v2 = Vocab.load("vocab.json")      # makes a new vocab object witht the same words and ids as v
    print(v2.encode(sentences[0]) == sentence1)   # compares the ides of the first sentence in theh new vocab with the old
    print (v2.decode(sentence1))
    print (v2.decode(sentence2))
    print (v2.decode(sentence3))

    return 0
if __name__ == "__main__":
    main()