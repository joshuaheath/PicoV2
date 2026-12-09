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

# returns tokens and tags
# set_alarm,wake me up at [TIME noon]
def parse_example(text):
    tokens = []
    tags = []

    # Split inside from outside of brackets
    chunks = re.split(r"(\[[A-Z]+ [^\]]+\])", text)

    for chunk in chunks:
        if chunk.startswith("["):
            # Remove the opening and closing brackets
            table = str.maketrans("", "", "[]")
            chunk = chunk.translate(table)

            # Get the slot (TIME or MESSAGE) and the inner words
            # Ie "MESSAGE time to wake up".split(" ", 1)  # ['MESSAGE', 'time to wake up']
            slotName, innerWords = chunk.split(" ", 1)

            tokenizedList = tokenize(normalize(innerWords))
            if not tokenizedList:
                raise ValueError("No tokens found when creating tags")

            # build the tags with the slot and the tokenized list
            # Ie. 4 words → 1 × "B-MESSAGE"  +  3 × "I-MESSAGE"
            tags.append("B-" + slotName)

            # ensures that the B (Begginer) and I(Inner Tags are added properly) 
            tags.extend(["I-" + slotName] * (len(tokenizedList)-1))
            tokens.extend(tokenizedList)
            
        # For outside chunks (Not in square brackets)
        else:
            tokenWords = tokenize(normalize(chunk))
            tokenLen = len(tokenWords)

            # add tokens and tags to list
            tokens.extend(tokenWords)
            tags.extend((["O"] * tokenLen))

    return tokens, tags

parse_example("set a reminder for [DATE monday] at [TIME 9:00] saying [MESSAGE team meeting]")
parse_example("start a [DURATION 25 minute] timer")