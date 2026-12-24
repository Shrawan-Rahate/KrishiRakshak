"""Offline structural check. Do not print individual records."""
from backend import config, farmers


if __name__ == "__main__":
    for path in sorted(config.DATA.glob("*.csv")):
        print(path.name, len(farmers.read_csv(path)), "rows")
