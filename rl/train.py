"""Train a catch task with mjlab's own training script, after registering the tasks in rl/catch_task.

  python rl/train.py Mjlab-Catch-Ball-Iiwa-Pillar --env.scene.num-envs 4096 --agent.max-iterations 10000
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import catch_task  # noqa: E402,F401  registers the tasks
from mjlab.scripts.train import main  # noqa: E402

if __name__ == "__main__":
    main()
