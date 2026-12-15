from harness.__main__ import main

from . import installed

with installed():
    raise SystemExit(main())
