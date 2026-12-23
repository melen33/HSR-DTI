from __future__ import annotations

import argparse
from pathlib import Path
import sys

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hsr_dti.radial_angular import install_hsr_dti


def _load_hsr_section(argv: list[str]) -> dict:
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--config", default=None)
    known, _ = probe.parse_known_args(argv)
    if known.config is None:
        return {}
    cfg = OmegaConf.load(Path(known.config))
    if "hsr" not in cfg or cfg.hsr is None:
        return {}
    return OmegaConf.to_container(cfg.hsr, resolve=True)


def main() -> None:
    hsr_cfg = _load_hsr_section(sys.argv[1:])
    install_hsr_dti(hsr_cfg)

    main_path = ROOT / "main.py"
    sys.argv[0] = str(main_path)
    source = main_path.read_text(encoding="utf-8")
    exec(compile(source, str(main_path), "exec"), {"__name__": "__main__", "__file__": str(main_path)})


if __name__ == "__main__":
    main()
