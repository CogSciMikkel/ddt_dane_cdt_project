import sys
from pathlib import Path
from huggingface_hub import hf_hub_download
import shutil

repo_id, out_dir = sys.argv[1], Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
for split in ["train", "dev", "test"]:
    hf_hub_download(repo_id=repo_id, filename=f"default/{split}.spacy",
                repo_type="dataset", local_dir=out_dir)
    path = hf_hub_download(repo_id=repo_id, filename=f"default/{split}.spacy",
                           repo_type="dataset", local_dir=out_dir)
    shutil.move(path, out_dir / f"{split}.spacy")
    print("downloaded", split)