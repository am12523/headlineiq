import numpy as np, pytest
from predict import predict

H = ["Watch This Man Explain It In 2 Minutes", "Why Does Nobody Care About This?", "Here's What They Saw"]

@pytest.mark.parametrize("model", ["default", "logreg", "tfidf_ridge", "catboost"])
def test_shapes_and_symmetry(model):
    r = predict(H, model=model)
    P = r["p_win"]
    assert P.shape == (3, 3) and np.allclose(P + P.T, 1, atol=1e-3) and np.allclose(np.diag(P), .5)
    assert sorted(r["ranking"]) == [0, 1, 2]
    assert r["scores"][r["ranking"][0]] >= r["scores"][r["ranking"][-1]]

def test_empty_list():
    r = predict([]); assert r["ranking"] == [] and r["p_top1_vs_top2"] is None

def test_single():
    r = predict(["Only One"]); assert r["ranking"] == [0] and r["p_top1_vs_top2"] is None

def test_blank_and_duplicates():
    r = predict(["", "   ", H[0], H[0] + "  ", H[1]])
    assert len(r["headlines"]) == 2 and len(r["warnings"]) == 3

def test_unknown_model():
    with pytest.raises(ValueError): predict(H, model="gpt")

def test_order_invariance():
    a, b = predict(H), predict(H[::-1])
    assert np.isclose(a["p_top1_vs_top2"], b["p_top1_vs_top2"])
