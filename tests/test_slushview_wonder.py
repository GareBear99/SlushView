import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from PIL import Image

def test_slushview_views_exact_cardinals():
    from slushview.config import VIEWS
    az = sorted(v["azimuth"] for v in VIEWS)
    assert az == [0, 45, 90, 135, 180, 225, 270, 315], az

def test_render_and_proof_model_learns():
    from slushview.render import make_sample
    from slushview.model import SlushViewProof, psnr, _down
    rng = np.random.default_rng(3)
    train = [make_sample(rng) for _ in range(40)]
    m = SlushViewProof(hidden=256)
    for _ in range(30):
        m.train_batch([s["front"] for s in train], [180]*40,
                      [s["views"][180]["colour"] for s in train])
    s = make_sample(np.random.default_rng(4))
    assert psnr(m.predict(s["front"], 180),
                _down(s["views"][180]["colour"])) > 10.5  # measured 11.14

def test_runner_contract_and_manifest():
    from slushai2.multiview import synthesize, build_manifest, consistency, MODELS
    assert MODELS["slushview-v0"]["commercial_ok"] is True
    assert MODELS["wonder3d"]["commercial_ok"] is True
    assert MODELS["zero123plus-v1.2"]["commercial_ok"] is False
    with tempfile.TemporaryDirectory() as d:
        front = os.path.join(d, "front.png")
        Image.new("RGB", (256, 256), (255, 255, 255)).save(front)
        # subject block so consistency signals are non-empty
        im = Image.open(front); px = im.load()
        for y in range(40, 216):
            for x in range(90, 166):
                px[x, y] = (200, 80, 160)
        im.save(front)
        os.environ["SLUSHVIEW_WEIGHTS"] = os.path.join(
            os.path.dirname(__file__), "..", "slushview-proof",
            "slushview-proof-weights.npz")
        os.environ["SLUSHAI_VIEW_CACHE"] = os.path.join(d, "cache")
        views = synthesize(front, os.path.join(d, "mv"),
                           model="slushview-v0")
        az = sorted(v["azimuth"] for v in views)
        assert az == [0, 45, 90, 135, 180, 225, 270, 315], az
        man = build_manifest(front, os.path.join(d, "mv"),
                             synthesized=views, model="slushview-v0")
        assert man["cardinal"]["back"]["exact"] is True
        assert man["cardinal"]["left"]["exact"] is True
        rec = consistency(man, os.path.join(d, "mv"))
        assert rec["action"] in ("fuse", "hold")  # verdict recorded

def test_wonder_domain_classification():
    from slushai2.wonder_runner import save_views, AZIMUTHS
    # 6 colour (warm subject on white) + 6 normal (blue dominant),
    # shuffled domain order: normals first, the old bug case
    colour = [np.ones((32, 32, 3), np.float32) for _ in range(6)]
    for c in colour:
        c[8:24, 8:24] = [0.9, 0.4, 0.3]
    normal = [np.ones((32, 32, 3), np.float32) for _ in range(6)]
    for n in normal:
        n[8:24, 8:24] = [0.5, 0.5, 1.0]
        n[:] = n * [0.85, 0.85, 1.0]
    with tempfile.TemporaryDirectory() as d:
        meta = save_views(normal + colour, d)
        assert meta["colour_idx"] == [6, 7, 8, 9, 10, 11], meta
        for az in AZIMUTHS:
            assert os.path.exists(os.path.join(d, f"view_az{az:03d}.png"))
            assert os.path.exists(os.path.join(d, f"normal_az{az:03d}.png"))
        v = np.asarray(Image.open(os.path.join(d, "view_az180.png")),
                       np.float32)
        assert v[16, 16, 0] > v[16, 16, 2]  # colour, not normal

def test_learning_ledger_gate_and_chain():
    from slushview.learning import LearningLedger, gate
    assert gate("zero123plus-v1.2")["pixels_as_targets"] is False
    assert gate("hunyuan3d-2mv")["pixels_as_targets"] is False
    assert gate("wonder3d")["pixels_as_targets"] is True
    assert gate("own-render")["pixels_as_targets"] is True
    with tempfile.TemporaryDirectory() as d:
        front = os.path.join(d, "f.png")
        Image.new("RGB", (16, 16), "white").save(front)
        led = LearningLedger(os.path.join(d, "ledger.jsonl"))
        led.log_run(front, "zero123plus-v1.2",
                    consistency={"action": "fuse"}, outcome="fuse")
        led.log_run(front, "wonder3d",
                    consistency={"action": "fuse"}, outcome="fuse")
        assert led.verify_chain() is True
        cards = led.training_cards()
        assert len(cards) == 1 and cards[0]["model"] == "wonder3d"

if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("ALL PASS")
