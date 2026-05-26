import argparse
import os
import subprocess
import sys


def run(cmd, env=None):
    subprocess.run(cmd, check=True, env=env)

def ensure_deps(requirements_path):
    run([sys.executable, "-m", "pip", "install", "-r", requirements_path])

def detect_dataset(search_terms, src_lang, tgt_lang, limit):
    from datasets import Audio, load_dataset_builder
    from huggingface_hub import list_datasets

    seen = set()
    checked = 0
    for term in search_terms:
        for info in list_datasets(search=term):
            name = info.id
            if name in seen:
                continue
            seen.add(name)
            checked += 1
            if limit and checked > limit:
                break
            configs = [None]
            try:
                builder = load_dataset_builder(name)
                configs = builder.builder_configs or [None]
            except Exception:
                configs = [None]
            for cfg in configs:
                try:
                    builder = load_dataset_builder(name, cfg.name if cfg else None)
                except Exception:
                    continue
                features = builder.info.features
                if not features:
                    continue
                if any(isinstance(f, Audio) for f in features.values()):
                    continue
                if "translation" in features:
                    tr = features["translation"]
                    langs = getattr(tr, "languages", None)
                    if langs and src_lang in langs and tgt_lang in langs:
                        return name, cfg.name if cfg else None, None, None
                if src_lang in features and tgt_lang in features:
                    return name, cfg.name if cfg else None, src_lang, tgt_lang
        if limit and checked > limit:
            break
    raise RuntimeError()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="artifacts")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--src_lang", type=str, default="ru")
    parser.add_argument("--tgt_lang", type=str, default="mdf")
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--dataset_config", type=str, default=None)
    parser.add_argument("--skip_install", action="store_true")
    parser.add_argument("--hf_home", type=str, default=None)
    parser.add_argument("--search_limit", type=int, default=30)
    parser.add_argument("--max_train", type=int, default=500)
    parser.add_argument("--max_valid", type=int, default=100)
    parser.add_argument("--max_test", type=int, default=100)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--auto_search", action="store_true")
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    req_path = os.path.join(repo_root, "requirements.txt")
    hf_home = args.hf_home or os.path.join(repo_root, ".hf_cache")
    os.environ["HF_HOME"] = hf_home
    env = os.environ.copy()

    if not args.skip_install:
        ensure_deps(req_path)

    dataset_name = args.dataset_name
    dataset_config = args.dataset_config
    src_field = None
    tgt_field = None

    if not dataset_name and args.auto_search:
        dataset_name, dataset_config, src_field, tgt_field = detect_dataset(
            ["mdf", "moksha"],
            args.src_lang,
            args.tgt_lang,
            args.search_limit,
        )

    if dataset_name:
        download_cmd = [
            sys.executable,
            "-m",
            "src.download_dataset",
            "--dataset_name",
            dataset_name,
            "--src_lang",
            args.src_lang,
            "--tgt_lang",
            args.tgt_lang,
            "--out_dir",
            args.data_dir,
            "--max_train",
            str(args.max_train),
            "--max_valid",
            str(args.max_valid),
            "--max_test",
            str(args.max_test),
        ]
        if args.streaming:
            download_cmd += ["--streaming"]
        if dataset_config:
            download_cmd += ["--dataset_config", dataset_config]
        if src_field and tgt_field:
            download_cmd += ["--src_field", src_field, "--tgt_field", tgt_field]

        run(download_cmd, env=env)
    else:
        train_path = os.path.join(args.data_dir, "ru_mdf_train.tsv")
        if not os.path.exists(train_path):
            raise FileNotFoundError(
                "No dataset found. Provide --dataset_name or enable --auto_search, or place data/ru_mdf_train.tsv"
            )

    run(
        [
            sys.executable,
            "-m",
            "src.train",
            "--data_dir",
            args.data_dir,
            "--out_dir",
            args.out_dir,
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
        ],
        env=env,
    )

    run(
        [
            sys.executable,
            "-m",
            "src.translate",
            "--text",
            args.text,
            "--checkpoint",
            os.path.join(args.out_dir, "model.pt"),
            "--vocab_dir",
            args.out_dir,
        ],
        env=env,
    )

if __name__ == "__main__":
    main()
