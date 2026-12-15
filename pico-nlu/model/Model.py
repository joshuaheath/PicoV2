import numpy as np

# [-2, 0, 3] -> [0 0 3]
def relu(values):
    return np.maximum(0, values) # Keeps positives, sets negatives to 0.

def softmax(values):
    shifted = values - np.max(values, axis=-1, keepdims=True) # Stops exp (Below) from overflowing on large scores
    exps = np.exp(shifted) # Makes everything possitive
    
    return exps / np.sum(exps, axis=-1, keepdims=True)

# LOSSES

# calculates loss from the probablility and the correct anwser. 0 being perfect, the higher diffrence more punishment
def intent_loss (probs, correctID):
    # returns the loss of that one probablility vs the correctID
    return -np.log(probs[correctID] + 1e-12) # "1e-12" keeps the log save (log(0) is negative infinity) 

def tag_loss(probs, tagIds):
    rows = np.arange(len(tagIds)) # [0, 1, 2, ..., 7]

    # when you index two lists, numpy pairs them up so you get one number per word
    picked = probs[rows, tagIds]  # probs[0, tagIds[0]], probs[1, tagIds[1]], ...

    return np.mean(-np.log(picked + 1e-12))
class Model:
    # NOTE: self.rng.normal(0, 0.1, size=(x, y))
    # Creates an array of x by y
    # Mean of roughly 0 but not zero
    # 95% of values are within +0.2 or -0.2 of zero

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
        # Start with random weights so each nuron goes on to learn a diffrent pattern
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

    # ===================================== INTENTS ===================================================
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
        hidden = relu(sentenceVec @ self.params["W1_intent"] + self.params["b1_intent"]) # what happens for each nuron

        # combine the 64 patterns into one raw score per intent (can be negative) -> (4,)
        # print("BIAS: ", (self.params["b2_intent"]))
        rawScores = hidden @ self.params["W2_intent"] + self.params["b2_intent"]

        # Makes sure that the final scores add up to 1. Like putting a precent symblo on results/likelyhood
        probs = softmax(rawScores)

        # Maintain values created inside the nuralnetwork
        cache = {
            "wordsIds": wordsIds,       # needed to know which Embeds rows to update
            "vectors": vectors,
            "sentenceVec": sentenceVec,
            "hidden": hidden,   # used to build gradient for W2_intent and as the relu's mask (hidden>0) to tell which nurons were on
        }

        # Returns a numpy array containing probabilities, and cache created in the nural network
        return probs, cache

    # computes and returns gradients using intentCache
    def intent_backward(self, probs, intentCache, correctId):
        grads = {}

        # softmax + cross-entropy, combined.
        # Cross-entropy is a loss function that measures the diffrence between a models predicted prob distrubution and the actual labels
        
        # dRaw is the gradient of the loss with respect to rawScores
        # its done so the correct intent gets a negative value (pushes its score up) and wrong ones gets possitive (gets pushed down)
        dRaw = probs.copy() # d{name} is the gradient loss with respect to {name}
        dRaw[correctId] -= 1 

        """
        probs  = [0.25, 0.25, 0.25, 0.25]
        oneHot = [1,    0,    0,    0   ]
        dRaw   = [-0.75, 0.25, 0.25, 0.25]   ← negative = raise it, positive = lower it
        """

        # Layer 2 (W2_intent, b2_intent)
        # each weight's gradient = how active its hidden neuron was × how much its intent needed to change.
        grads["W2_intent"] = np.outer(intentCache["hidden"], dRaw) # results in a 2d matrix, one gradient per weight
        # updates the bias gradients
        grads["b2_intent"] = dRaw

        # send blame back to hidden (gets and multipes matrix in "W2_intent" by dRaw, thats what @ does)
        dHidden = self.params["W2_intent"] @ dRaw

        # removes the blame from nurons that were off
        # relu passes blame only through neurons that were on (hidden > 0); off neurons get 0
        dPre = dHidden * (intentCache["hidden"] > 0)   

        # Layer 1: same pattern as layer 2 but input=sentenceVec and incoming blame=dPre 
        grads["W1_intent"] = np.outer(intentCache["sentenceVec"], dPre)
        grads["b1_intent"] = dPre
        dSentence = self.params["W1_intent"] @ dPre

        # gives each words embeding row its share of dSentence
        # forward did "mean = sum / num of words" each word was only 1/n of the sentence vector so it only gets 1/n of the blame
        dEmbeds = np.zeros_like(self.params["Embeds"])
        np.add.at(dEmbeds, intentCache["wordsIds"], dSentence / len(intentCache["wordsIds"]))
        grads["Embeds"] = dEmbeds

        return grads

    # ===================================== FILE IO ===================================================
    # Saves model as .npz file to be loaded
    def save(self, path):
        np.savez(path, **self.params)

    # Loads model from .npz file 
    def load(self, path):
        with np.load(path) as data: # data acts like a read-only dict
            for key in data:
                if (data[key].shape != self.params[key].shape):
                    raise ValueError(f"Shape mismatch for {key}: file {data[key].shape} vs model {self.params[key].shape}")
                self.params[key] = data[key]


    # ===================================== TAGS ===================================================

    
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

        probs = softmax(rawScores) 

        # Maintain values created inside the nuralnetwork
        cache = {
            "wordsIds": wordsIds,
            "windows": windows,
            "hidden": hidden
        }
        return probs, cache

    def tag_backward(self, probs, tagCache, tagIds):
        numWords = len(tagIds)
        rows = np.arange(numWords) # word positions [0, 1, ..., n-1] pairedwith tagIds

        # One dRaw row per word, scaled by 1/numWords because tag_loss is a mean
        dRaw = probs.copy()
        dRaw[rows, tagIds] -= 1
        dRaw /= numWords # (n, 15)

        grads = {}
        # Start every gratient at 0
        for name in ["W2_tag", "b2_tag", "W1_tag", "b1_tag"]:
            grads[name] = np.zeros_like(self.params[name])

        # blame for each padded word vector
        embedDim = self.params["Embeds"].shape[1]
        padding = [0] * self.windowSize # get a list representing our padding
        paddedIds = padding + tagCache["wordsIds"] + padding # making a new list of ids with padding
        dVectors = np.zeros((len(paddedIds), embedDim))

        # for each word
        for i in range(numWords):
            dRaw_i = dRaw[i]            # this words score blame

            # blame for hidden, same as intent
            hidden_i = tagCache["hidden"][i]    # (64,)
            window_i = tagCache["windows"][i]    # (160,)

             # Layer 2: same as intent, but += because every word adds its share
            grads["W2_tag"] += np.outer(hidden_i, dRaw_i)
            grads["b2_tag"] += dRaw_i

            dHidden_i = self.params["W2_tag"] @ dRaw_i

            # relu mask: off neurons get no blame
            dPre_i = dHidden_i * (hidden_i > 0)

            # Layer 1: input is this word's window (not sentenceVec)
            grads["W1_tag"] += np.outer(window_i, dPre_i)
            grads["b1_tag"] += dPre_i
            dWindow_i = self.params["W1_tag"] @ dPre_i

            # undo the flatten and hand each piece back to its row
            dVectors[i:i + self.windowWidth] += dWindow_i.reshape(self.windowWidth, embedDim)

        # put it all into embeds
        dEmbeds = np.zeros_like(self.params["Embeds"])
        np.add.at(dEmbeds, paddedIds, dVectors)
        grads["Embeds"] = dEmbeds

        return grads
