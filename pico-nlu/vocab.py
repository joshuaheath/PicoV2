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
    table = str.maketrans("", "", ",.!?'`")
    noPunctuation = text.translate(table).lower()
    text = re.sub(r"(\d)(am|pm)", r"\1 \2", noPunctuation)


    return text.replace(":", " ")


#takes normalized text and returns a list of word-strings
def tokenize(text):
    return text.split()

def main():
    test1 = "remind me to take the dog sam out at 8 30pm"
    test2 = "set a rEmindER at 5:30Pm saying do your as`s'ignment."
    test3 = "play doubt by twenty one pilots on spotify"





    normaled1 = normalize(test1)
    normaled2 = normalize(test2)
    normaled3 = normalize(test3)

    final1 = tokenize(normaled1)
    final2 = tokenize(normaled2)
    final3 = tokenize(normaled3)

    print(final1)
    print(final2)
    print(final3)
    
    return 0
main()