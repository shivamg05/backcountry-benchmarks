"""ChatSession.send as chat.py calls it, marked with @backcountry.tune (written by `backcountry init`).

build() reruns chat.py until it has made the call below, and returns your own
function with the arguments chat.py gave it; the search replays it at each size,
as your app ran it. Re-run `backcountry init` after changing how the app calls it.
"""

SCRIPT = '/Users/ec2-user/long/qwen3/chat.py'
ARGS = []
FUNCTION = ('__main__', 'ChatSession.send')
FILE = '/Users/ec2-user/long/qwen3/chat.py'
CALLS = [   # which of its calls, in the order the app made them
    0,   # user_text=12 tokens (2.69 s)
]
PARTS = [[['arg', 0], [['attr', 'model']]]]   # where it finds its model
ARGUMENTS = ['self=ChatSession, user_text=text (41 characters), on_text=StreamPrinter']   # what each was given: a rerun must match
CWD = '/Users/ec2-user/long/qwen3'   # the folder it ran in
TYPED = ['Hi! What is a hash map, in two sentences?', 'Give a short Python example of using one.', 'Now explain how collisions are handled.', '/quit']   # the lines typed into it, read back on a rerun
LOADS = ['mlx-community/Qwen3-8B-4bit']   # the checkpoints it loaded with MLX-LM

KNOBS = [{'name': 'user_text', 'param': 'user_text', 'path': [], 'kind': 'text', 'unit': 'tokens', 'effect': 'size'}]   # what sets a size in the call's arguments
SIZES = [{'user_text': 256}, {'user_text': 32}, {'user_text': 91}, {'user_text': 724}, {'user_text': 2048}]   # the sizes to search: the call made at each
DIMS = [['user_text', 'user_text', None]]   # each size the job sets: [its name, the knob it sets, which of an image's two]
RANGES = {'user_text': [32, 2048]}   # each size's range ([smallest, largest]) or listed sizes
FIXED = {}   # the knobs with one value


def build():
    import os
    from pathlib import Path
    from backcountry_runtime.tune import request
    project = Path(__file__).resolve().parents[1]   # a path above is read from the project's folder
    if CWD:   # this process is in the folder the app ran in from here on: the call is made again at each size
        os.chdir(str(project / CWD))   # and the function called again, and a file named relative to that folder
        #                                (one it opens, a picture it is passed by name) must be found as it was in the app
    return request(str(project / SCRIPT), ARGS, FUNCTION, CALLS, PARTS, ARGUMENTS, KNOBS, SIZES,
                   cwd=str(project / CWD) if CWD else None, typed=TYPED, dims=DIMS, fixed=FIXED)


def examples():
    import mlx.core as mx
    # one array per size the job sets, as long as that size: the call is made at those sizes
    return [tuple(mx.zeros((size[knob] if which is None else size[knob][which],)) for _, knob, which in DIMS)
            for size in SIZES]


def release():
    """The job is done with chat.py: drop what backcountry still holds of it (its
    function, and through it the app's globals and model), so the model is freed."""
    from backcountry_runtime.tune import forget
    forget()


def run(model, *sizes):
    """One call of the function as the app makes it: what the loop search
    calls a faster version of it through, and checks against the original."""
    return model(*sizes)
STATE_RETAINED = True   # backcountry.yaml's state_retained: True, the function is tested as sessions of back-to-back calls with its state carried
IGNORE = ["result[*]['ttft_s']", "result[*]['gen_tps']", "result[*]['total_s']", "result[*]['peak_mem_gb']"]   # numbers left out of the comparison: they changed between runs of your own code on the same request
