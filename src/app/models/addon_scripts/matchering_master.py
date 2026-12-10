"""Matchering 2.0 reference master. Usage: python -I matchering_master.py <job.json>."""

import json
import sys


def main() -> int:
    with open(sys.argv[1], encoding="utf-8") as fh:
        job = json.load(fh)
    import matchering as mg

    mg.process(
        target=job["input"],
        reference=job["params"]["reference_path"],
        results=[mg.pcm24(job["output"])],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
