"""umay-100m klasörünü Hugging Face'e yükler: python yukle.py [depo_adı]"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

api = HfApi()
depo = f"{api.whoami()['name']}/{sys.argv[1] if len(sys.argv) > 1 else 'umay-100m'}"
api.create_repo(depo, repo_type="model", private=False, exist_ok=True)
api.upload_folder(repo_id=depo, folder_path=Path(__file__).resolve().parent / "umay-100m",
                  ignore_patterns=["__pycache__/*", "*.pyc"],
                  commit_message="UMAY 100M V0.6 ara kayıt (62.500. adım)")
print("https://huggingface.co/" + depo)
