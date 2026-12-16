from harness.__main__ import main

from . import installed


if __name__ == "__main__":
    with installed():
        raise SystemExit(main())
