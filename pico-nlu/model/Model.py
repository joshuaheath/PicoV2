import numpy as np

# [-2, 0, 3] -> [0 0 3]
def relu(values):
    return np.maximum(0, values) # Keeps positives, sets negatives to 0.

def softmax(values):
    shifted = values - np.max(values, axis=-1, keepdims=True) # Stops exp (Below) from overflowing on large scores
    exps = np.exp(shifted) # Makes everything possitive
    
    return exps / np.sum(exps, axis=-1, keepdims=True)



class Model:
    
    def __init__(self, vocabSize, numIntents, numTags, embedDim=32, seed=42, windowSize=2):
        self.numIntents = numIntents
        self.numTags = numTags
        self.rng = np.random.default_rng(seed)
        self.params = {}
        self.params["Embeds"] = self.rng.normal(0, 0.1, size=(vocabSize, embedDim))
        hiddenDim = 64

        self.windowSize = windowSize
        self.windowWidth = 2 * self.windowSize + 1
        # LAYER 1
        # The weights, starts random but training changes the array
        # Weights are how much the input matters (multiplies by the input)
        self.params["W1_intent"] = self.rng.normal(0, 0.1, size=(embedDim, hiddenDim))

        # Bias: are a learned offest to the results of this layer, like a nudge in the right direction (Starts at 0)
        self.params["b1_intent"] = np.zeros(hiddenDim)

        # LAYER 2
        # weights inputs are now 64 hiddent values, each colum is one intents weights
        self.params["W2_intent"] = self.rng.normal(0, 0.1, size=(hiddenDim, numIntents))

        # Bias: one learned offset per intent, added to that intent's score (starts at 0)
        self.params["b2_intent"] = np.zeros(numIntents)

        self.params["W1_tag"] = self.rng.normal(0, 0.1, size=(self.windowWidth * embedDim, hiddenDim))
        self.params["b1_tag"] = np.zeros(hiddenDim)
        self.params["W2_tag"] = self.rng.normal(0, 0.1, size=(hiddenDim, numTags))
        self.params["b2_tag"] = np.zeros(numTags)

    # key	        what it is
    # Embeds	    each word's 32-number meaning
    # W1_intent,    b1_intent	layer 1: sentence → 64 patterns
    # W2_intent,    b2_intent	layer 2: patterns → 4 intent scores
 
    # Think of this as the starting inputs that go through the nurons

    # Turns the ides into values you can do math with and orders them into a row of 32 numbers
    def embed(self,wordIds):
        table = self.params["Embeds"]
        return table[wordIds]

    # Forward pass for intent: takes a list of word IDs (from the word Vocab),
    # runs them through the network, and returns one probability per intent
    # (same order as intents.json).
    def intent_forward(self, wordsIds):
        
        # look up each word's learned vector (its row in Embeds) -> (numWords, 32)
        vectors = self.embed(wordsIds) 

        # average the word vectors into one sentence vector -> (32,)
        # turns sentence into an avarage (because intent is about the whole sentence)
        sentenceVec = np.mean(vectors, axis=0) 

        # 64 weighted sums of the sentence vector plus the learned bias (negatives cut to 0)
        hidden = relu(sentenceVec @ self.params["W1_intent"] + self.params["b1_intent"])

        # combine the 64 patterns into one raw score per intent (can be negative) -> (4,)
        # print("BIAS: ", (self.params["b2_intent"]))
        rawScores = hidden @ self.params["W2_intent"] + self.params["b2_intent"]

        # Makes sure that the final scores add up to 1. Like putting a precent symblo on results/likelyhood
        return softmax(rawScores)

    def tag_forward(self, wordsIds):
        originalLen = len(wordsIds)
        
        padding = [0] * self.windowSize
        vectors = self.embed(padding + wordsIds + padding)

        windows = []
        for i in range(originalLen):
            window = vectors[i:(i + self.windowWidth)]
            
            windows.append(window.flatten())

        windows = np.array(windows)

        # LAYER 1
        hidden = relu(windows @ self.params["W1_tag"] + self.params["b1_tag"])

        # LAYER 2
        rawScores = hidden @ self.params["W2_tag"] + self.params["b2_tag"]

        return softmax(rawScores)

