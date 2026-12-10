from helpers import *
import json
from Vocab import *


def get_intent_map(data):
    intent_map = Vocab(specials=False)
    for row in data:
        intent_map.add_word(row[2])

    return intent_map
        # print(len(intent_map))          # 4
        # print(intent_map.id_to_word)    # the 4 intents, in the order they first appear in the CSV

# Builds Tags from known slots 
#  tag_map.id_to_word = ['O',
#  'B-TIME', 'I-TIME',
#  'B-DATE', 'I-DATE',
#  'B-LABEL', 'I-LABEL',
#  'B-SONG', 'I-SONG',
#  'B-ARTIST', 'I-ARTIST',
#  'B-MESSAGE', 'I-MESSAGE',
#  'B-DURATION', 'I-DURATION']
def get_tag_map(SLOTS):
    tag_map = Vocab(specials=False)
    tag_map.add_word("O")


    for slot in SLOTS:
        tag_map.add_word("B-" + slot)            
        tag_map.add_word("I-" + slot)

    return tag_map
    
        # print(len(tag_map))                     # 15
        # print(tag_map.id_to_word)               # matches the list above
        # print(tag_map.encode(["O", "B-TIME"]))  # [0, 1]

def main():

    data = load_data(BASE_DIR / "training_data.csv")
    # print(data)
    print("Training Data Rows: ", len(data))
    print("First Row Sample: ",data[0])
    print("===========================================")

    v = Vocab()

    # Get all the token list from data
    allRowTexts = []
    for row in data:
        allRowTexts.append(row[0])

    # Builds it into the Model
    v.build(allRowTexts)

    # Get all the Ids
    allIds = []
    for rowText in allRowTexts:
        allIds.append(v.encode(rowText))

    # Build an intent map
    SLOTS = ["TIME", "DATE", "LABEL", "SONG", "ARTIST", "MESSAGE", "DURATION"]    

    intent_map = get_intent_map(data)

    tag_map = get_tag_map(SLOTS)

    # print("==========================================================================================")
    # print("Amount of Ids: ", len(v))
    # print("DICONARY OF ALL IDS TO WORDS: ", v.word_to_id)
    # print("==========================================================================================")
    # print(allIds)
    
    return 0
if __name__ == "__main__":
    main()