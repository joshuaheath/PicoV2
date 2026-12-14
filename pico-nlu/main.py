from helpers import *
import json
from Vocab import *
from model.Model import Model, intent_loss, tag_loss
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

def encode_data(data, WordVocabObj, TagMapObj, IntentMapObj):
    # Encode each row using the maps and Word Vocab
    encodedData = []
    for row in data:
        # Adds a tuple (tokenId[list], tags[list], intent[string]) of each sentence as encoded data
        encodedData.append(encode_example(row, WordVocabObj, TagMapObj, IntentMapObj))
    return encodedData

def get_model(WordVocabObj, TagMapObj, IntentMapObj):
    return Model(len(WordVocabObj), len(IntentMapObj), len(TagMapObj))

def build_maps(data):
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

    return WordVocabObj, TagMapObj, IntentMapObj

def save_maps(TagMapObj, IntentMapObj):
    TagMapObj.save(BASE_DIR / "objects" / "tags.json")
    IntentMapObj.save(BASE_DIR / "objects" / "intents.json")

def show_single_row_data(data, row):
    print("Training Data Rows: ", len(data))
    print("First Row Sample: ",data[row])
    print("First Row Tags", data[row][1])
    print("First Row Intent", data[row][2])
    

def intent_decoding_test(model,encodedData, IntentMapObj, sentenceNum):
    tokenAmout = (model.embed(encodedData[sentenceNum][0]).shape)[0]
    print("TOKEN AMOUNT: ",tokenAmout)
    print("INTENT: ", IntentMapObj.decode([encodedData[sentenceNum][2]]))

def get_model_dictionary(data, WordVocabObj):
    allRowTexts = []
    for row in data:
        allRowTexts.append(row[0])
        
    allIds = []
    for rowText in allRowTexts:
        allIds.append(WordVocabObj.encode(rowText))
    print("==========================================================================================")
    print("Amount of Ids: ", len(WordVocabObj))
    print("DICONARY OF ALL IDS TO WORDS: ", WordVocabObj.word_to_id)
    print("==========================================================================================")
    print(allIds)
    
def main():

    data = load_data(BASE_DIR / "training_data.csv")
    # show_single_row_data(data, row)

    WordVocabObj, TagMapObj, IntentMapObj = build_maps(data)

    # Get encoded data as a list
    encodedData = encode_data(data, WordVocabObj, TagMapObj, IntentMapObj)

    # get model
    model = get_model(WordVocabObj, TagMapObj, IntentMapObj)

    sentenceNum = 0
    # intent_decoding_test(model, encodedData, IntentMapObj, sentenceNum)

    print("===========================================")

    intentProbs, intentCache = model.intent_forward(encodedData[0][0])
    """ INTENT TESTS
    print("Intent loss:", intent_loss(intentProbs, encodedData[0][2]))   # ~1.386
    print(intentProbs.shape)   # (4,)
    print(intentProbs.sum())   # 1.0
    print("PROBABLILITY: ", intentProbs)         # each roughly 0.25
    """

    gradients = model.intent_backward(intentProbs, intentCache, encodedData[0][2])

    learningRate = 0.3
    before = intent_loss(intentProbs, encodedData[0][2])

    for name, g in gradients.items():
        model.params[name] -= learningRate * g

    newProbs, newProbsCache = model.intent_forward(encodedData[0][0])
    after = intent_loss(newProbs, encodedData[0][2])
    print("Loss before:", before, "after:", after)
    """ intent backpropagation tests
    
    """
    tagProbs, tagCache = model.tag_forward(encodedData[0][0])
    tagGrads = model.tag_backward(tagProbs, tagCache, encodedData[0][1])

    for name, g in tagGrads.items():
        print(name, g.shape, model.params[name].shape)

    before = tag_loss(tagProbs, encodedData[0][1])

    for name, g in tagGrads.items():
        model.params[name] -= learningRate * g

    newTagProbs, _ = model.tag_forward(encodedData[0][0])
    after = tag_loss(newTagProbs, encodedData[0][1])
    print("Tag loss before:", before, "after:", after)    

    exit()
    # get a numpy array for probabilities and a dict of values created in the network
    tagProbs, tagCache = model.tag_forward(encodedData[0][0])
    print("Tag loss:", tag_loss(tagProbs, encodedData[0][1]))      # ~2.708

    """TAG TEST
    print("TAG PROBS TYPE:", type(tagProbs[1]))
    print(tagProbs.shape)         # (8, 15)
    print(tagProbs.sum(axis=1))   # eight 1.0s
    print(tagProbs[0])            # each roughly 0.067
    """

    # get the values from the ids along the
    tagIds = np.argmax(tagProbs, axis=1)
    print(TagMapObj.decode(tagIds.tolist()))   # 8 random tags; untrained, so nonsense

    return 0
if __name__ == "__main__":
    main()