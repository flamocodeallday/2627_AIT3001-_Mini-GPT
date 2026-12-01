"""CLI entrypoint for downloading released binary datasets from Google Drive and verifying hashes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.config import load_data_config
from src.data.quality import verify_processed_dataset


def download_drive_folder(url: str, output_dir: Path) -> None:
    """Download all files from a shared Google Drive folder URL into `output_dir`."""
    try:
        import gdown
    except ImportError as exc:
        raise ImportError(
            "gdown is required to download from Google Drive. Install it with `pip install gdown`."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    gdown.download_folder(url=url, output=str(output_dir), quiet=False, remaining_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download released dataset from Google Drive and verify SHA-256 + binary integrity."
    )
    parser.add_argument(
        "--version",
        type=str,
        default="v1_bpe8192",
        help="Dataset version key in configs/data.yaml releases (default: v1_bpe8192).",
    )
    parser.add_argument("--config", type=str, default="configs/data.yaml", help="Path to data YAML config.")
    parser.add_argument("--url", type=str, default=None, help="Optional Google Drive folder URL override.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Destination directory (default: paths.processed_dir / version).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip downloading and only verify existing local files against meta.json and expected hash.",
    )
    parser.add_argument(
        "--skip-eos-check",
        action="store_true",
        help="Skip verifying exact eos_id count == n_docs - 1.",
    )
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    release_cfg = cfg.get("releases", {}).get(args.version, {})
    url = args.url or release_cfg.get("drive_folder_url")
    expected_hash = release_cfg.get("expected_tokenizer_hash")
    out_dir = Path(args.output_dir or (Path(cfg["paths"]["processed_dir"]) / args.version))

    if not args.verify_only:
        if not url:
            raise ValueError(
                f"No drive_folder_url configured for version={args.version!r}; pass --url explicitly."
            )
        download_drive_folder(url, out_dir)

    report = verify_processed_dataset(
        out_dir,
        expected_tokenizer_hash=expected_hash,
        check_eos=not args.skip_eos_check,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
