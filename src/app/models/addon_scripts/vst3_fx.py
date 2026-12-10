"""Runs one VST3 plugin through Spotify Pedalboard. Usage: python -I vst3_fx.py <job.json>."""

import json
import sys


def main() -> int:
    with open(sys.argv[1], encoding="utf-8") as fh:
        job = json.load(fh)
    import numpy as np
    import soundfile as sf
    from pedalboard import load_plugin

    params = job["params"]
    plugin = load_plugin(params["plugin_path"])
    for key, value in json.loads(params.get("parameters_json") or "{}").items():
        if not hasattr(plugin, key):
            print(f"unknown plugin parameter: {key}", file=sys.stderr)
            return 3
        setattr(plugin, key, value)
    audio, sr = sf.read(job["input"], dtype="float32", always_2d=True)
    wet = plugin(audio.T.copy(), sr).T
    n = min(len(audio), len(wet))
    mix = float(params.get("mix", 1.0))
    out = wet[:n] * mix + audio[:n] * (1.0 - mix)
    sf.write(job["output"], np.asarray(out, dtype=np.float32), sr, subtype="FLOAT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
