import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from space_guard import check_space


def capacity(attempt, runtime=False):
    settings = json.loads((attempt / "space.json").read_text(encoding="utf-8-sig"))
    return check_space(runtime=runtime, **settings)


if __name__ == "__main__":
    try:
        print("\n".join(capacity(Path(sys.argv[1]))))
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
