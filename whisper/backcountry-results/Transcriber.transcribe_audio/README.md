# Faster `Transcriber.transcribe_audio`

A faster version of `Transcriber.transcribe_audio` in `engine.py`, from one backcountry job.

## Result

- The result: 1.292x, your app with it against your app without it, each loaded as your app loads it, in fresh processes, on 24 requests neither had seen (5608.3 ms vs 4329.5 ms a request).
- In the job's own comparison, each in a process of its own: 1.291x over 24 requests the search never used (5578.6 ms vs 4314.1 ms a request).
- Outputs checked against the function as written, each in a process of its own, on 24 requests the search never used: every output bit-identical. Before it was stored it was checked again the same way on requests nothing in the search used, loaded as your app loads it.
- Models used beside it: none.

Measured on an Apple M4 under MLX 0.32.5. The original and the faster version were timed on this Mac's one GPU, taking turns and never at the same time: the speedup compares them side by side on this Mac, not on two machines.

## Using it

Nothing to change: `Transcriber.transcribe_audio` is marked with `@backcountry.tune`, and its
first call in your app uses this folder and says so once. To compare,
`BACKCOUNTRY_OFF=1 python engine.py` runs the function as written. Delete this
folder to stop using it.

## Files

- `run.py`: the faster version of the function; its code calls `mx.fast.metal_kernel` at 4 places, each a custom Metal kernel.
- `model_loop.py`: loads `run.py` for the function's first call, only if `run.py` is the file that was checked.
- `bundle.json`: the MLX version, chip and checks this result was made with, and which function it is for.
- `requirements.txt`: the library versions it was checked with: under any other, the function runs as written.
- `pairing.json`: the code it was checked against: the function and the functions of your own code its calls run through. After a change to any of them the function runs as written until `backcountry update`.
- `report.json`: the job's full record.
