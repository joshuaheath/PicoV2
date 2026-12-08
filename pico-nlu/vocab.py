"""
Write a normalize(text) function — lowercases and handles whatever punctuation decision you land on.
Write a tokenize(text) function that takes normalized text and returns a list of word-strings (not IDs yet).
"""


"""
"8pm"    -> should produce "8 pm"
"4:30pm"  -> should produce "4 30 pm"
"6am"    -> should produce "6 am"
"""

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
# Anything in <> is a special token, and should not be in the vocab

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

def main():
    test1 = "remind me to take the dog sam out at 8 30pm"
    test2 = "set a rEmindER at 5:30Pm saying do your as`s'ignment."
    test3 = "play doubt by twenty one pilots on spotify"
    test4 = "set a timer# for 6am to w&ake #me u$p"

    normaled1 = normalize(test1)
    normaled2 = normalize(test2)
    normaled3 = normalize(test3)
    normaled4 = normalize(test4)

    final1 = tokenize(normaled1)
    final2 = tokenize(normaled2)
    final3 = tokenize(normaled3)
    final4 = tokenize(normaled4)

    print(final1)
    print(final2)
    print(final3)
    print(final4)
    
    return 0
if __name__ == "__main__":
    main()