from helpers import *
from Vocab import *
from model.Model import Model, intent_loss, tag_loss
import numpy as np

#=================================================== MAP CREATION =================================================== 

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

# builds maps and returns as a tuple to then be used by Model objects
def build_maps(data):
    WordMapObj = Vocab()

    # Get all the token list from data
    allRowTexts = []
    for row in data:
        allRowTexts.append(row[0])

    # Builds it into the Model
    WordMapObj.build(allRowTexts)

    # Build an intent map
    IntentMapObj = get_intent_map(data)

    TagMapObj = get_tag_map(SLOTS)

    return WordMapObj, TagMapObj, IntentMapObj


#=================================================== ENCODING =================================================== 

# function that turns one (tokens, tags, intent) example into numbers:
def encode_example(data, WordMapObj, TagMapObj, IntentMapObj):
    # unpack the example into tokens, tags, intent
    tokens, tags, intent = data

    # word_ids  = encode the tokens with word_vocab
    wordIds = WordMapObj.encode(tokens)

    # tag_ids   = encode the tags with tag_map
    tagIds = TagMapObj.encode(tags)

    # intent_id = encode the intent with intent_map → but it must be ONE int

    intentIdList = IntentMapObj.encode([intent]) 

    return wordIds, tagIds, intentIdList[0]

def encode_data(data, WordMapObj, TagMapObj, IntentMapObj):
    # Encode each row using the maps and Word Vocab
    encodedData = []
    for row in data:
        # Adds a tuple (tokenId[list], tags[list], intent[string]) of each sentence as encoded data
        encodedData.append(encode_example(row, WordMapObj, TagMapObj, IntentMapObj))
    return encodedData

def get_model(WordMapObj, TagMapObj, IntentMapObj):
    return Model(len(WordMapObj), len(IntentMapObj), len(TagMapObj))

#=================================================== FILE IO =================================================== 

def save_maps(WordMapObj, TagMapObj, IntentMapObj):

    (BASE_DIR / "objects").mkdir(exist_ok=True)
    WordMapObj.save(BASE_DIR / "objects" / "vocab.json")
    TagMapObj.save(BASE_DIR / "objects" / "tags.json")
    IntentMapObj.save(BASE_DIR / "objects" / "intents.json")

def load_maps():
    folder = BASE_DIR / "objects"
    WordMapObj = Vocab.load(folder / "vocab.json", specials=True)
    TagMapObj    = Vocab.load(folder / "tags.json", specials=False)
    IntentMapObj = Vocab.load(folder / "intents.json", specials=False)

    return (WordMapObj, TagMapObj, IntentMapObj)

#=================================================== TESTS =================================================== 
def show_single_row_data(data, row):
    print("Training Data Rows: ", len(data))
    print("First Row Sample: ",data[row])
    print("First Row Tags: ", data[row][1])
    print("First Row Intent: ", data[row][2])
    

def intent_decoding_test(model,encodedData, IntentMapObj, sentenceNum):
    tokenAmout = (model.embed(encodedData[sentenceNum][0]).shape)[0]
    print("TOKEN AMOUNT: ",tokenAmout)
    print("INTENT: ", IntentMapObj.decode([encodedData[sentenceNum][2]]))

def print_model_dictionary(data, WordMapObj):
    allRowTexts = []
    for row in data:
        allRowTexts.append(row[0])
        
    allIds = []
    for rowText in allRowTexts:
        allIds.append(WordMapObj.encode(rowText))
    print("==========================================================================================")
    print("Amount of Ids: ", len(WordMapObj))
    print("DICONARY OF ALL IDS TO WORDS: ", WordMapObj.word_to_id)
    print("==========================================================================================")
    print("ALL IDS: ",allIds)

# ========================================== TRAINING ==========================================

def train(model, encodedData, trainingPasses, learningRate):
    for epoch in range(trainingPasses):
        # new random order every pass: an array of shuffled row indexes
        order = model.rng.permutation(len(encodedData)) 
        totalLoss = 0.0

        # train for each sentence
        for idx in order:
            wordIds, tagIds, intentId = encodedData[idx]

            #Total loss for that step
            totalLoss += train_step(model, wordIds, tagIds, intentId, learningRate)

        avgLoss = totalLoss / len(encodedData)
        if epoch % 10 == 0 or epoch == trainingPasses - 1:
            print(f"Epoch {epoch:3d}  avg loss {avgLoss:.4f}")

def train_step(model, wordIds, tagIds, intentId, learningRate):
    # intent head

    # get the 4 probabilities and cache made intent head
    intentProbs, intentCache = model.intent_forward(wordIds) 
    # Go back through the head backwards calculates weights for next pass
    intentGrads = model.intent_backward(intentProbs, intentCache, intentId) 

    # tag head
    tagProbs, tagCache = model.tag_forward(wordIds)
    tagGrads = model.tag_backward(tagProbs, tagCache, tagIds)

    # calculate loss
    totalLoss = tag_loss(tagProbs, tagIds) + intent_loss(intentProbs, intentId) 

    # make a dict for all of the gradients
    grads = {}
    for name, g in intentGrads.items():
        grads[name] = g
    for name, g in tagGrads.items():
       grads[name] = g

    # Embeds is used by both heads, so it gets blame from both:
    # the second loop overwrote it, so set it to the sum
    grads["Embeds"] = intentGrads["Embeds"] + tagGrads["Embeds"]

    #move each param a little opposite its gradient times it gradient
    for name, g in grads.items():
        model.params[name] -= learningRate * g

    return totalLoss

# Does a set amount of retraining on an tuple representing a single sentence
def retrain_on_phrase(model, example, steps, learningRate):
    wordIds, tagIds, intentIds = example
    for step in range(steps):
        loss = train_step(model, wordIds, tagIds, intentIds, learningRate)
        print(f" - step {step} loss {loss:.4f}")

# used to provide and get users formmated phrase
def get_user_phrase():
    print("Retype your sentence in one of the following format:\n" \
    "- play [SONG thunderstruck] by [ARTIST acdc]\n" \
    "- set a timer for [DURATION one hour] saying [MESSAGE foods ready]\n" \
    "- set a reminder to [MESSAGE do the laundry] in [DURATION an hour]\n" \
    "- set my alarm for [TIME 9pm] [DATE tonight]")
    print("=======================================================")
    userText = input("Formatted sentence: ")
                
    # raises on an empty slot like [SONG ]
    try:
        tokens, tags = parse_example(userText)
    except ValueError as e:
        print(f'Cannot parse that: {e}')
        print("Ending program...")
        exit()
    return tokens, tags

def get_user_intent(IntentMapObj):
    print("Input one of the following numbers to set as your sentences intent: ")
    for i in range(len(IntentMapObj.id_to_word)):
        print(IntentMapObj.id_to_word[i], f'<- {i}')
    print("=======================================================")
    try:
        userIntentId = int(input("Sentence Intent Id: "))
    except ValueError as e:
        print(f'Cannot parse that: {e}')
        print("Ending program...")
        exit()

    intentName = IntentMapObj.id_to_word[userIntentId]

    # Check for out of range input
    if not 0 <= userIntentId < len(IntentMapObj.id_to_word):
        print("Invalid Id. Ending program...")
        exit()

    return intentName
# ========================================== AFTER MODEL CREATION ==========================================

# Scores the model on its own training setences
def evaluate(model, encodedData):
    intentCorrect = 0
    tagsCorrect = 0
    tagTotal = 0

    # done for each sentence in encodedData
    for wordIds, tagIds, intentId in encodedData:
        # intent: one guess persentence
        intentProbs, _ = model.intent_forward(wordIds)
        if np.argmax(intentProbs) == intentId: # checks if the highest value tag matches with the correct intentId
            intentCorrect += 1 

        # tags: one guess per word
        tagProbs, _ = model.tag_forward(wordIds)

        # get indexes of highest likelyhood tags
        predictedTags = np.argmax(tagProbs, axis=1) # get biggest number in each row

        # gives an array of True/False, one per word. np.sum counts the Trues.
        tagsCorrect += np.sum(predictedTags == np.array(tagIds)) # count matching word
        tagTotal += len(predictedTags)

    print(f"Intent accuracy: {intentCorrect}/{len(encodedData)}")
    print(f"Tag accuracy:    {tagsCorrect}/{tagTotal}")

# returns predicted tokens and tags and prints prediction for intent and tags
def predict(model, sentence, WordMapObj, TagMapObj, IntentMapObj):
    tokens = tokenize(normalize(sentence))
    wordsIds = WordMapObj.encode(tokens)

    # Get probablilities for itent and tags
    intentProbs, _ = model.intent_forward(wordsIds)
    tagProbs, _ = model.tag_forward(wordsIds)

    # Get the intent with the highest probablility
    intentId = int(np.argmax(intentProbs))
    # get clean encoded list of tagIds
    tagIdList = np.argmax(tagProbs, axis=1).tolist()

    # decode the intent based off of assigned id in "IntentMapObj" 
    intent = IntentMapObj.decode([intentId])[0]

    # get list of decoded tags
    tags = TagMapObj.decode(tagIdList)

    # print(f'"{sentence}" -> {intent} ({intentProbs[intentId]:.0%} sure)')
    print(f'INPUT SENTENCE: {sentence}')

    # Print each intents probablility
    for i in range(len(intentProbs)):
        intent = IntentMapObj.decode([i])[0]
        print(f'{intent} \t,{intentProbs[i]:.0%}')

    print("\nTOKEN AND TAGS")
    for token, tag in zip(tokens, tags):
        print(f"{token:12} {tag}")
    return tokens, tags


#=================================================== PARSING DATA =================================================== 

# return dict with key being slots and string for slot. ie {"SONG": "bohemian rhapsody", "ARTIST": "queen"}
def extract_slots(tokens, tags):
    infoDict = {}
    for token, tag in zip(tokens, tags):
        if tag == "O": continue

        # get prefix and slot name (B or I) and (SONG)
        prefix, slotName = tag.split("-", 1)
        if slotName not in infoDict:
            infoDict[slotName] = token
        else:
            infoDict[slotName] += f" {token}"
    return infoDict             

#====================================================================================================== 

def main():

    modelPath = BASE_DIR / "objects" / "model.npz"
    if modelPath.exists():

        # Loads maps c
        WordMapObj,TagMapObj, IntentMapObj = load_maps()
        
        # initilizes model with random weights
        model = get_model(WordMapObj, TagMapObj, IntentMapObj) 
        
        model.load(modelPath) # loads or "Overwrites" model from objects directory

    # If no model was found, make and train new one
    else:
        print("No saved model found, training from CSV...")
        data = load_data(BASE_DIR / "training_data.csv")
        
        WordMapObj, TagMapObj, IntentMapObj = build_maps(data)
        
        # Get encoded data as a list
        encodedData = encode_data(data, WordMapObj, TagMapObj, IntentMapObj)
        
        # get model
        model = get_model(WordMapObj, TagMapObj, IntentMapObj)

        # Train newly made model
        train(model, encodedData, trainingPasses=100, learningRate=0.1)

        # Save maps created from training
        save_maps(WordMapObj ,TagMapObj, IntentMapObj)

        # Save model itself
        model.save(modelPath)

        # UNCOMMENT THIS TO SEE A SINGLE ROW BEFORE IT GETS ENCODED
        # sentenceNum = 0
        # show_single_row_data(data, sentenceNum)
        # intent_decoding_test(model, encodedData, IntentMapObj, sentenceNum)

        # UNCOMMENT THIS TO GET THE ENTIRE DICTIONARY
        # print_model_dictionary(data, WordMapObj)

    # Testing loop after model is trained
    isTesting = True
    while isTesting:
        print("=======================================================")
        userSentence = input("Enter a sentence (type 'exit' to end testing): ")

        #Gets a non-empty phrase from user
        if not (userSentence or userSentence.strip()):
            print("Invalid Input...")
            continue
        if userSentence == "exit":
            isTesting = False
            break

        tokens, tags = predict(model, userSentence, WordMapObj, TagMapObj, IntentMapObj)
        isCorrectYN = input("Correct? (y/n): ")
        if isCorrectYN.lower() == "y":
            print("Extracted: ", extract_slots(tokens, tags))
            continue
        else:
            print("======================== RE-TRAIN ========================")
            tokens, tags = get_user_phrase()

            intentName = get_user_intent(IntentMapObj)

            phrase = encode_example((tokens, tags, intentName), WordMapObj, TagMapObj, IntentMapObj)

            userResponse = input("Enter 'r' to retrain on this phrase, anything else to skip: ")
            if userResponse == "r":
                print("RETRAINING")
                retrain_on_phrase(model, phrase, 10, 0.05) # small learningRate so the model doesnt get worse at old ones  
                model.save(modelPath)
                predict(model, userSentence, WordMapObj, TagMapObj, IntentMapObj)


    # ========================================== DEMO TEST ==========================================
    # sentenceNum = 0
    # show_single_row_data(data, sentenceNum)
    # intent_decoding_test(model, encodedData, IntentMapObj, sentenceNum)
    # get_model_dictionary(data, WordMapObj)
    

    return 0
if __name__ == "__main__":
    main()