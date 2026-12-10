"""AudioSR super-resolution (48 kHz), channel by channel. Usage: python -I audiosr_upscale.py <job.json>."""

import json
import os
import sys
import tempfile


def main() -> int:
    with open(sys.argv[1], encoding="utf-8") as fh:
        job = json.load(fh)
    import audiosr
    import numpy as np
    import soundfile as sf

    params = job["params"]
    audio, sr = sf.read(job["input"], dtype="float32", always_2d=True)
    model = audiosr.build_model(model_name="basic", device="auto")
    channels = []
    with tempfile.TemporaryDirectory() as tmp:
        for ch in range(audio.shape[1]):
            path = os.path.join(tmp, f"ch{ch}.wav")
            sf.write(path, audio[:, ch], sr, subtype="FLOAT")
            wav = audiosr.super_resolution(
                model,
                path,
                seed=int(params.get("seed", 0)),
                guidance_scale=float(params.get("guidance_scale", 3.5)),
                ddim_steps=int(params.get("ddim_steps", 50)),
            )
            channels.append(np.asarray(wav, dtype=np.float32).reshape(-1))
    n = min(len(c) for c in channels)
    out = np.stack([c[:n] for c in channels], axis=1)
    sf.write(job["output"], out, 48000, subtype="FLOAT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
