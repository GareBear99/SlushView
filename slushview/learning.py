"""SlushView learning ledger: learn even when generating with others.

Every Zero123++ / Wonder3D / Hunyuan / TRELLIS / TripoSR run logs
reference + views + consistency + inject outcome as a training
signal record for SlushView. License gate is the whole point:

- Zero123++ outputs (CC-BY-NC weights): logged as SIGNAL ONLY
  (consistency scores, failure modes, inject ratios). The view
  pixels are NEVER training targets for the sold SlushView model.
- Wonder3D outputs (MIT): pixels may be training targets, with
  provenance + acknowledgement recorded per record.
- Hunyuan outputs (Tencent, EU/UK/KR excluded): signal only.
- Our own renders / Gary's own assets / uploaded real sides:
  full training targets, commercial-clean.
- TripoSR guide / inject outcome: signal (ratio that fused/held).

Records are memory cards: content-addressed (SHA-256 of reference +
model + outcome), raw pixels folded to hashes + signals, permanent
card kept, deduplicated. Hash-chained append-only ledger, Sanchez
Navi observer-only: the ledger observes runs, never mutates them.
"""
import hashlib, json, os, time

SIGNAL_ONLY = {"zero123plus-v1.2", "hunyuan3d-2mv", "trellis2", "triposr"}
PIXEL_OK = {"wonder3d", "slushview-v0", "own-render", "uploaded"}

def gate(model):
    if model in PIXEL_OK:
        return {"pixels_as_targets": True,
                "reason": f"{model} licence permits training use"}
    if model in SIGNAL_ONLY:
        return {"pixels_as_targets": False,
                "reason": f"{model} outputs are signal-only; pixels "
                          "never train the sold SlushView model"}
    return {"pixels_as_targets": False,
            "reason": f"unknown model {model!r}: hold, signal only"}

class LearningLedger:
    def __init__(self, path=None):
        self.path = path or os.environ.get(
            "SLUSHVIEW_LEDGER",
            os.path.expanduser("~/.cache/slushai/slushview-ledger.jsonl"))
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._last = "genesis"
        if os.path.exists(self.path):
            for line in open(self.path):
                if line.strip():
                    self._last = json.loads(line)["card_hash"]

    def log_run(self, reference_png, model, views=None,
                consistency=None, inject=None, outcome=None):
        ref_hash = hashlib.sha256(
            open(reference_png, "rb").read()).hexdigest()
        view_hashes = {}
        for name, path in (views or {}).items():
            if path and os.path.exists(path):
                view_hashes[name] = hashlib.sha256(
                    open(path, "rb").read()).hexdigest()
        card = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "reference_sha256": ref_hash, "model": model,
                "view_sha256": view_hashes,
                "consistency": consistency, "inject": inject,
                "outcome": outcome, "gate": gate(model),
                "prev": self._last}
        card["card_hash"] = hashlib.sha256(
            json.dumps(card, sort_keys=True).encode()).hexdigest()
        with open(self.path, "a") as f:
            f.write(json.dumps(card) + "\n")
        self._last = card["card_hash"]
        return card

    def training_cards(self):
        """Cards whose pixels may train SlushView. Gate is RE-DERIVED
        from the model name and the chain must verify — a tampered
        stored gate field can never admit NC pixels (audit 2026-12-07)."""
        if not os.path.exists(self.path) or not self.verify_chain():
            return []
        return [c for c in (json.loads(l) for l in open(self.path)
                            if l.strip())
                if gate(c.get("model", ""))["pixels_as_targets"]]

    def verify_chain(self):
        prev = "genesis"
        if not os.path.exists(self.path):
            return True
        for line in open(self.path):
            if not line.strip():
                continue
            c = json.loads(line)
            if c["prev"] != prev:
                return False
            h = c.pop("card_hash")
            if hashlib.sha256(json.dumps(c, sort_keys=True)
                              .encode()).hexdigest() != h:
                return False
            prev = h
        return True
