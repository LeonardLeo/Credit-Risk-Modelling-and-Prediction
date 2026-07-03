# Dependency Reference — AIDE harness environment

Your `train.py` runs inside the AIDE harness image on Python 3.11 with a fixed,
mutually-compatible ML stack. Write against these versions. The safest workflow
is always: pin what you actually ran with, then verify it installs clean on 3.11.

---

## Verify before trusting any number here
The harness pins are mid-migration (engineering ticket #12359 was "pending
review" at last update), so the *base* image may still carry older pins than the
target list below. Do not assume — verify in your real environment:

    pip install -r requirements.txt
    pip check

`pip check` must pass with no conflicts. A pin that does not exist on PyPI (e.g.
`scikit-learn==1.9.0`, `numpy==2.4.6`, `pyarrow==24.0.0`) makes the environment
uninstallable and is an automatic detail-point loss.

Read your real versions from the environment that produced the submission:

    pip freeze
    python -c "import numpy, pandas, sklearn; print(numpy.__version__, pandas.__version__, sklearn.__version__)"

---

## Hard anchors (do NOT exceed — these are frozen)
- **numpy** → 1.26.x (must stay `<2`)
- **torch** → 2.2.0  (torchvision 0.17.0 / torchaudio 2.2.0 / torchtext 0.17.0)
- **tensorflow** → 2.17.0  (tf-keras / keras 3.5.0)

Anything requiring numpy>=2, torch>=2.3, or TF>=2.18 will fail. Do not rely on it.

## Target library pins (write against these)
Reported as the post-#12359 set. Confirm with `pip check` before submitting.

- scikit-learn 1.8.0
- pandas 2.3.3
- scipy 1.17.1
- xgboost 2.1.4
- lightgbm 4.6.0
- catboost 1.2.10
- transformers 4.57.6
- pytorch-lightning 2.6.5
- timm 0.9.16
- sentence-transformers 3.4.1
- spacy 3.8.14

**Caveat:** until #12359 lands, the base may still have older pins —
e.g. scikit-learn 1.5.1, pandas 2.2.2. If your `pip check` shows the older set,
pin to what is actually installed and runs clean, staying within the hard
anchors above.

## Pinning your own
If your bundle ships a `requirements.txt`, it is installed at runtime and
overrides the base for that run. So pin what your solution needs — but stay
inside the anchors (nothing pulling numpy 2.x or a newer torch/TF). The agent env
also re-pins a few (httpx<0.28, anthropic, scikit-learn 1.8.0, numpy<2).

---

## requirements.txt rules (recap)
- Only packages `train.py` imports. No more, no fewer.
- Exact `==` pins, real PyPI versions, no ranges, no bare names, no "latest".
- Must install clean on Python 3.11 and pass `pip check`.
- Stdlib-only solution → say so with a one-line comment instead of an empty file.
