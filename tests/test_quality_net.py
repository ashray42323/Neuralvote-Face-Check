"""The from-scratch network, the training helpers and the switch in the gate check."""
import cv2
import numpy as np
import pytest

from neuralvote.pipeline import load_config
from neuralvote.quality_net import FEATURES, QualityNet, load_if_available, quality_features
from neuralvote.vision import Face, FaceEngine
from train_quality_net import KINDS, compare, cross_validate, damage


def fake_face(size=120, yaw=0.0):
    lm = np.array([[40, 50], [80, 50], [60 + 40 * yaw, 70], [45, 90], [75, 90]], np.float32)
    return Face(np.array([0, 0, size, size], np.float32), lm, 0.95, np.zeros(15, np.float32))


def texture(seed=0):
    img = np.random.default_rng(seed).integers(0, 255, (112, 112, 3), np.uint8)
    return cv2.GaussianBlur(img, (0, 0), 1)


def toy_data(n=600, seed=0):
    X = np.random.default_rng(seed).normal(size=(n, 8))
    return X, 1 / (1 + np.exp(-(X[:, 0] - X[:, 1] * X[:, 2])))


def constant_net(p):
    net = QualityNet()
    for W in net.W:
        W[:] = 0
    net.b[2][:] = np.log(p / (1 - p))
    return net


def test_backpropagation_matches_numerical_gradient():
    """Gradient check: nudge each weight a little and compare the change in loss with backpropagation."""
    net, (X, y), eps = QualityNet(3), toy_data(40), 1e-6
    gW, gb = net.gradients(X, y, l2=0.01)
    for params, grads in ((net.W, gW), (net.b, gb)):
        for P, G in zip(params, grads):
            for i in np.ndindex(P.shape):
                old = P[i]
                P[i] = old + eps; up = net.loss(X, y, 0.01)
                P[i] = old - eps; down = net.loss(X, y, 0.01)
                P[i] = old
                assert G[i] == pytest.approx((up - down) / (2 * eps), abs=1e-6)


def test_network_learns_and_restores_the_best_epoch():
    X, y = toy_data()
    net = QualityNet(0)
    h = net.fit(X[:450], y[:450], X[450:], y[450:], max_epochs=200)
    mse = np.mean((net.predict(X[450:]) - y[450:]) ** 2)
    assert mse < 0.25 * y[450:].var()
    assert mse == pytest.approx(min(h["val"]), abs=1e-5)


def test_early_stopping_stops():
    X, _ = toy_data(200)
    y = np.random.default_rng(1).random(200)              # pure noise: nothing to learn
    h = QualityNet(0).fit(X[:100], y[:100], X[100:], y[100:], lr=0.01, max_epochs=2000, patience=10)
    assert len(h["val"]) < 2000


def test_save_load_and_safe_fallback(tmp_path):
    X, y = toy_data(100)
    net = QualityNet(1); net.fit(X[:80], y[:80], X[80:], y[80:], max_epochs=3)
    net.save(tmp_path / "q.npz")
    assert np.allclose(QualityNet.load(tmp_path / "q.npz").predict(X), net.predict(X))
    (tmp_path / "broken.npz").write_bytes(b"not a model")
    assert load_if_available(tmp_path / "broken.npz") is None
    assert load_if_available(tmp_path / "missing.npz") is None


def test_features_react_in_the_right_direction():
    img, f = texture(), fake_face()
    a = dict(zip(FEATURES, quality_features(f, img)))
    blur = dict(zip(FEATURES, quality_features(f, cv2.GaussianBlur(img, (0, 0), 3))))
    white = dict(zip(FEATURES, quality_features(f, np.full_like(img, 255))))
    assert len(a) == 8 and np.isfinite(list(a.values())).all()
    assert blur["log_sharpness"] < a["log_sharpness"] and blur["noise"] < a["noise"]
    assert white["clipped_share"] == 1.0


@pytest.mark.parametrize("kind", KINDS)
def test_damage_gives_a_valid_image_and_keeps_the_original(kind):
    img = texture(); before = img.copy()
    out = damage(img, kind, np.random.default_rng(0))
    assert out.dtype == np.uint8 and out.ndim == 3
    assert np.array_equal(img, before)


def test_cross_validation_never_trains_on_the_test_group(monkeypatch):
    X, y = toy_data(100)
    X[:, 0] = groups = np.repeat(np.arange(5), 20)        # column 0 carries the group number

    class Spy:
        def __init__(self, seen): self.seen = seen
        def predict(self, T):
            assert not self.seen & set(T[:, 0])
            return np.zeros(len(T))
    monkeypatch.setattr("train_quality_net.train_one", lambda X, y, p, s: (Spy(set(X[:, 0])), {}))
    assert np.isfinite(cross_validate({"X": X, "y": y, "photo": groups}, groups, 5, 0)).all()


def test_compare_counts_errors():
    r = compare(np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool))
    assert r == {"accuracy": 0.5, "bad_let_through": 0.5, "good_rejected": 0.5}


def test_switch_is_off_by_default_and_missing_model_keeps_the_rules():
    cfg = load_config()
    assert cfg["quality"]["use_learned"] is False
    cfg["quality"]["learned_model"] = "models/does_not_exist.npz"
    engine = FaceEngine(cfg)
    f, blurry = fake_face(), np.full((112, 112, 3), 127, np.uint8)
    rules = engine.quality(f, blurry, cfg["quality"]).as_dict()
    cfg["quality"]["use_learned"] = True
    assert engine.quality(f, blurry, cfg["quality"]).as_dict() == rules
    assert "learned_score" not in rules and "blurry" in rules["reasons"][0]


def test_switch_on_replaces_only_sharpness_and_brightness():
    cfg = load_config(); cfg["quality"]["use_learned"] = True
    engine = FaceEngine(cfg)
    black = np.zeros((112, 112, 3), np.uint8)             # fails both old rules
    engine.quality_net = constant_net(0.9)
    assert engine.quality(fake_face(), black, cfg["quality"]).passed
    assert not engine.quality(fake_face(size=20), black, cfg["quality"]).passed        # face size still checked
    assert not engine.quality(fake_face(yaw=0.9), black, cfg["quality"]).passed        # head turn still checked
    engine.quality_net = constant_net(0.2)
    q = engine.quality(fake_face(), texture(), cfg["quality"])
    assert not q.passed and "quality too low" in q.reasons[0] and q.as_dict()["learned_score"] == 0.2
