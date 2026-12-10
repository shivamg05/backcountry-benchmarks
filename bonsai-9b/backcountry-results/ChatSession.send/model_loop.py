"""The inference loop the job found. The application's own function, found faster:

    import backcountry
    send = backcountry.faster(send)   # where the app imports /Users/ec2-user/free5/bonsai/chat.py:ChatSession.send

It takes the same arguments and returns the same outputs. On the model it was
made for, with the libraries it was checked with, the found function runs;
anything else runs the original.

model is the model after apply() (or as built, when nothing else was
patched). The outputs match the original's for the same inputs: see README.
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE / "runtime") not in sys.path:
    sys.path.insert(0, str(_HERE / "runtime"))

from backcountry_runtime.model_run import ModelRun, load_loop  # noqa: E402

# run.py as it was checked and timed: other bytes are not loaded (the app then runs its own code)
RUN_SHA256 = 'e3b60fda114091cd2e8ae57de7450f01fe6f4be76b5d2c81e5f45abb5a67a21a'
_source = (_HERE / "run.py").read_bytes()
import hashlib  # noqa: E402
if hashlib.sha256(_source).hexdigest() != RUN_SHA256:
    raise RuntimeError(f"{_HERE / 'run.py'} is not the file that was checked and timed (its sha256 differs)")
_loop = load_loop(_source.decode(), "artifact_run")
ASSETS = []  # the models beside it the loop reads, pinned to the revisions the job checked


def assets():
    """ASSETS with each one's local path, found in the Hugging Face cache by
    its pinned revision (nothing is downloaded)."""
    from backcountry_runtime.model_run import asset_path
    return [{**a, "path": asset_path(a["repo"], a["revision"])} for a in ASSETS]


TOKENIZER = {'repo': 'prism-ml/Ternary-Bonsai-2-9B-mlx-2bit', 'revision': 'f4e28a59531731c41b6dfac88cf271bd58f0a287', 'loader': 'mlx_lm'}  # the model's tokenizer, pinned like ASSETS (a generate_step's setup may read it)


def pinned_tokenizer():
    """The pinned tokenizer, loaded from the Hugging Face cache by the library
    the job's came from (an mlx-vlm app has no MLX-LM), or None."""
    if TOKENIZER is None:
        return None
    from backcountry_runtime.model_run import asset_path
    path = Path(asset_path(TOKENIZER["repo"], TOKENIZER["revision"]))
    # pins made before loaders were named: MLX-LM's where it is installed
    import importlib.util
    loader = TOKENIZER.get("loader") or ("mlx_lm" if importlib.util.find_spec("mlx_lm") else "transformers")
    if loader == "transformers":
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path)
    if loader == "mlx_vlm":
        from mlx_vlm.tokenizer_utils import load_tokenizer
        return load_tokenizer(path)
    from mlx_lm.utils import load_tokenizer
    return load_tokenizer(path)


def model_file_run():
    """The model file's own run(), the loop the search started from, when the
    found loop still calls it (helpers["app_run"]); else None."""
    if "app_run" not in (_HERE / "run.py").read_text():
        return None
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location("_artifact_load", _HERE / "load.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    return getattr(loader._definition(json.loads((_HERE / "bundle.json").read_text())), "run", None)


def model_run(model, *, steps=1, tokenizer=None, app_run=None):
    """The model called through the found loop; call it like the job's model."""
    return ModelRun(model, _loop, {"steps": steps, "tokenizer": tokenizer or pinned_tokenizer(),
                                   "app_run": app_run or model_file_run(),
                                   "conversation": False, "text": False, "assets": assets()})


TARGET = '/Users/ec2-user/free5/bonsai/chat.py:ChatSession.send'  # the function this loop answers for, "module:qualname"


def _answer():
    from backcountry_runtime.functions import drop_in, find_for, resolve
    return drop_in(resolve(TARGET)[2], _loop.function, _loop.setup, made_for='833689b43cd10845151058b7c5c588c27a50260476433d57a4a0b46983ed72a5',
                   helpers={"assets": assets(), "tokenizer": pinned_tokenizer()}, find=find_for(TARGET))


answer = _answer()  # call it as the original is called; backcountry.faster() finds it
