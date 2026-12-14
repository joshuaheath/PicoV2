# tests.py: run with `python tests.py`
# Checks that backprop works. Every test uses a brand-new throwaway model,
# so the real model in main.py is never touched.

from helpers import load_data, BASE_DIR
from model.Model import intent_loss, tag_loss
from main import build_maps, encode_data, get_model

LEARNING_RATE = 0.3


def check_shapes(model, grads, label):
    """PASS if every gradient has the same shape as the param it belongs to."""
    ok = True
    for name, g in grads.items():
        if g.shape != model.params[name].shape:
            print(f"  {label}: {name} grad {g.shape} vs param {model.params[name].shape}")
            ok = False
    print(f"{label} shapes:", "PASS" if ok else "FAIL")


def check_loss_drops(before, after, label):
    """PASS if one update step lowered the loss on the same sentence."""
    print(f"{label} loss {before:.4f} -> {after:.4f}:", "PASS" if (after < before) else "FAIL")


def test_intent_backprop(model, example):
    wordIds, tagIds, intentId = example

    probs, cache = model.intent_forward(wordIds)
    print("INTENT PROBS: ", probs)
    grads = model.intent_backward(probs, cache, intentId)
    check_shapes(model, grads, "Intent")

    before = intent_loss(probs, intentId)

    # one update step: move each param a little opposite its gradient
    for name, g in grads.items():
        model.params[name] -= LEARNING_RATE * g

    newProbs, _ = model.intent_forward(wordIds)
    after = intent_loss(newProbs, intentId)
    check_loss_drops(before, after, "Intent")


def test_tag_backprop(model, example):
    wordIds, tagIds, intentId = example

    probs, cache = model.tag_forward(wordIds)
    print("TAGS PROBS: ", probs)
    # print("TAG CHACHE: ", cache)
    grads = model.tag_backward(probs, cache, tagIds)
    check_shapes(model, grads, "Tag")

    before = tag_loss(probs, tagIds)

    # one update step: move each param a little opposite its gradient
    for name, g in grads.items():
        model.params[name] -= LEARNING_RATE * g

    newProbs, _ = model.tag_forward(wordIds)
    after = tag_loss(newProbs, tagIds)
    check_loss_drops(before, after, "Tag")


def main():
    data = load_data(BASE_DIR / "training_data.csv")
    wordVocab, tagMap, intentMap = build_maps(data)
    encodedData = encode_data(data, wordVocab, tagMap, intentMap)

    # a fresh model for each test, so one test's update can't affect the other
    test_intent_backprop(get_model(wordVocab, tagMap, intentMap), encodedData[0])
    test_tag_backprop(get_model(wordVocab, tagMap, intentMap), encodedData[0])


if __name__ == "__main__":
    main()