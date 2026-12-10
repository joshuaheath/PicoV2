from helpers import *
import json
from Vocab import *


def get_intent_map(data):
    IntentMap = Vocab(specials=False)
    for row in data:
        IntentMap.add_word(row[2])

    return IntentMap
        # print(len(IntentMap))          # 4
        # print(IntentMap.id_to_word)    # the 4 intents, in the order they first appear in the CSV

# Builds Tags from known slots 
#  tag_map.id_to_word = ['O',
#  'B-TIME', 'I-TIME',
#  'B-DATE', 'I-DATE',
#  'B-LABEL', 'I-LABEL',
#  'B-SONG', 'I-SONG',
#  'B-ARTIST', 'I-ARTIST',
#  'B-MESSAGE', 'I-MESSAGE',
#  'B-DURATION', 'I-DURATION']
def get_tag_map(slots):
    TagMap = Vocab(specials=False)
    TagMap.add_word("O")


    for slot in slots:
        TagMap.add_word("B-" + slot)            
        TagMap.add_word("I-" + slot)

    return TagMap
    
        # print(len(TagMap))                     # 15
        # print(TagMap.id_to_word)               # matches the list above
        # print(TagMap.encode(["O", "B-TIME"]))  # [0, 1]

# function that turns one (tokens, tags, intent) example into numbers:
def encode_example(data, WordVocabObj, TagMapObj, IntentMapObj):
    # unpack the example into tokens, tags, intent
    tokens, tags, intent = data

    # word_ids  = encode the tokens with word_vocab
    wordIds = WordVocabObj.encode(tokens)

    # tag_ids   = encode the tags with tag_map
    tagIds = TagMapObj.encode(tags)

    # intent_id = encode the intent with intent_map → but it must be ONE int

    intentIdList = IntentMapObj.encode([intent]) 

    return wordIds, tagIds, intentIdList[0]


def main():

    data = load_data(BASE_DIR / "training_data.csv")
    # print(data)
    print("Training Data Rows: ", len(data))
    print("First Row Sample: ",data[0])
    print("===========================================")

    WordVocabObj = Vocab()

    # Get all the token list from data
    allRowTexts = []
    for row in data:
        allRowTexts.append(row[0])

    # Builds it into the Model
    WordVocabObj.build(allRowTexts)

    # Build an intent map
    IntentMapObj = get_intent_map(data)

    TagMapObj = get_tag_map(SLOTS)

    # Encode each row using the maps and Word Vocab
    encodedData = []
    for row in data:
        encodedData.append(encode_example(row, WordVocabObj, TagMapObj, IntentMapObj))

    WordVocabObj.save(BASE_DIR / "objects\\vocab.json")
    TagMapObj.save(BASE_DIR / "objects\\tags.json")
    IntentMapObj.save(BASE_DIR / "objects\\intents.json")

    # # Get all the Ids
    # allIds = []
    # for rowText in allRowTexts:
    #     allIds.append(v.encode(rowText))
    # print("==========================================================================================")
    # print("Amount of Ids: ", len(v))
    # print("DICONARY OF ALL IDS TO WORDS: ", v.word_to_id)
    # print("==========================================================================================")
    # print(allIds)
    
    return 0
if __name__ == "__main__":
    main()