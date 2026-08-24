"""允许 `python -m srtgen` 直接运行。"""

from .main import main

if __name__ == "__main__":
    raise SystemExit(main())
