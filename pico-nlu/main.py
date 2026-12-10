from helpers import *
import json
from Vocab import *
from model.Model import Model
import numpy as np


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

def get_data_and_model(data,WordVocabObj, TagMapObj, IntentMapObj):
    # Encode each row using the maps and Word Vocab
    encodedData = []
    for row in data:
        # Adds a tuple (tokenId[list], tags[list], intent[string]) of each sentence as encoded data
        encodedData.append(encode_example(row, WordVocabObj, TagMapObj, IntentMapObj))

    model = Model(len(WordVocabObj), len(IntentMapObj), len(TagMapObj))

    return encodedData, model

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

    # get encoded results from maps and model along with it
    encodedData, model = get_data_and_model(data, WordVocabObj, TagMapObj, IntentMapObj)

    sentenceNum = 0
    tokenAmout = (model.embed(encodedData[sentenceNum][0]).shape)[0]
    print("TOKEN AMOUNT",tokenAmout)
    print("INTENT: ", IntentMapObj.decode([encodedData[sentenceNum][2]]))

    probs = model.intent_forward(encodedData[0][0])

    """ TESTS
    print(probs.shape)   # (4,)
    print(probs.sum())   # 1.0
    print("PROBABLILITY: ", probs)         # each roughly 0.25
    """


    tagProbs = model.tag_forward(encodedData[0][0])
    print(tagProbs.shape)         # (8, 15)
    print(tagProbs.sum(axis=1))   # eight 1.0s
    print(tagProbs[0])            # each roughly 0.067

    tagIds = np.argmax(tagProbs, axis=1)
    print(TagMapObj.decode(tagIds.tolist()))   # 8 random tags; untrained, so nonsense


    # Saves the objects
    WordVocabObj.save(BASE_DIR / "objects" / "vocab.json")
    IntentMapObj.save(BASE_DIR / "objects" / "intents.json")
    TagMapObj.save(BASE_DIR / "objects" / "tags.json")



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