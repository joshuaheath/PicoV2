"""
Write a normalize(text) function — lowercases and handles whatever punctuation decision you land on.
Write a tokenize(text) function that takes normalized text and returns a list of word-strings (not IDs yet).
"""


"""
"8pm"    -> should produce "8 pm"
"4:30pm"  -> should produce "4 30 pm"
"6am"    -> should produce "6 am"
"""

import json
import re
# lowercases and handles whatever punctuation
def normalize(text):

    # Make a table to remove punctuation from the text
    table = str.maketrans("", "", ",.!?'`&$#@%^*()[]{}<>/\\|~_+=;\"")

    # Remove punctuation and lowercase the text
    text = text.translate(table).lower()

    # Uses regex to add a space between the number and am/pm
    text = re.sub(r"(\d)(am|pm)", r"\1 \2", text)

    # Replace colons and hyphens with spaces
    return text.replace(":", " ").replace("-", " ")


#takes normalized text and returns a list of word-strings
def tokenize(text):
    return text.split()


# Padding is for the longest sentence in a batch, unknown is for words not in the vocab
# Anything in <> is a special token, and should be in the vocab

# This is an example of what the vocab should look like after adding words from the training data
# word_to_id = {"<PAD>": 0, "<UNK>": 1, "set": 2, "a": 3, "timer": 4}
# id_to_word = ["<PAD>", "<UNK>", "set", "a", "timer"]
# 
class Vocab:
    PAD = "<PAD>"
    UNK = "<UNK>"

    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = []
        self.add_word(self.PAD)
        self.add_word(self.UNK)

    def add_word(self, word):

        if word not in self.word_to_id:
            # if the word is not in dictiorary of known words, add it to the dictionary
            idx = len(self.word_to_id)
            self.word_to_id[word] = idx
            self.id_to_word.append(word)

        # Returns the ID of the word, if it is not in the dictionary, returns the ID of UNK    
        return self.word_to_id[word]

    # Adds all the words in the sentences to the vocab (add_word makes sure there are no duplicates)
    def build(self, sentences):
        # sentences is a list of token lists, e.g. [["set","a","timer"], [...]]
        for sentence in sentences:
            for word in sentence:
                self.add_word(word)

    # Returns a list of Ids, unknown words -> the UNK id
    # tokens example: ['set', 'a', 'timer', 'for', '6', 'am', 'to', 'wake', 'me', 'up']
    # Encoding is the process of converting words into their corresponding IDs based on the vocabulary.
    def encode(self, tokens):
        ids = []
        for token in tokens:
            # check if the token is in the word_to_id dictionary
            if token in self.word_to_id:
                # append its corresponding ID to the ids list
                ids.append(self.word_to_id[token])
            else:
                # if the token is not in the dictionary, append the ID for UNK
                ids.append(self.word_to_id[self.UNK])
        return ids

    # ids example: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    # Decoding is the process of converting IDs back into their corresponding words based on the vocabulary
    def decode(self, ids):
        words = []
        for idx in ids:
            # Makes sure that the ID is within the range of the id_to_word list to avoid index errors
            if not 0 <= idx < len(self.id_to_word):
                raise ValueError(f"ID {idx} is out of range for the vocabulary.")
            
            # gets the word at that ids index and appends it to the words list
            words.append(self.id_to_word[idx])
        
        return words

    # returns the number of unique words in the vocabulary, including special tokens like <PAD> and <UNK>
    def __len__(self):
        return len(self.word_to_id)

    # Saves the vocabulary to a file AKA the list of known words
    # You only need to save the id_to_word list, since the word_to_id dictionary can be reconstructed from it
    def save (self, path):
        with open(path, "w") as f:
            json.dump(self.id_to_word, f)

    # Loads the vocabulary from a file
    @classmethod
    def load(cls, path):
        v = cls() # cls runs the __init__ method, so v is a new instance of Vocab
        with open(path, "r") as f:
            v.id_to_word = json.load(f)

        # Reconstruct the word_to_id dictionary from the id_to_word list
        v.word_to_id = {}

        # idx is the index of the word in the id_to_word list, and word is the actual word
        # ie: if id_to_word = ["<PAD>", "<UNK>", "set", "a", "timer"], then the loop will iterate as follows:
        # idx = 0, word = "<PAD>"
        for idx, word in enumerate(v.id_to_word):
            v.word_to_id[word] = idx
        return v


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