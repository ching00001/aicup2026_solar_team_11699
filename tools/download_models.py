# -*- coding: utf-8 -*-
"""Download the third-party models that the final pipeline loads, at the revisions the submission was made with.

    python tools/download_models.py

- work/pretrained/vlm/Qwen3-VL-4B-Instruct and work/pretrained/vlm/gemma-4-E4B-it are downloaded at the pinned
  commit (gray-hotspot VLM filter; Qwen3-VL-4B is also the base model of the root-cause LoRA).
- bert-base-chinese (MBR selection of the root-cause sentence, through bert-score) and the timm DINOv2 / ConvNeXt
  weights are loaded by name at run time (revision `main`). They are fetched into the Hugging Face cache, and the
  script reports whether `main` still points to the commit used for the submission.
If google/gemma-4-E4B-it asks for a login, accept its terms on Hugging Face and run `hf auth login` first.
"""
import os

from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VLM = {  # folder under work/pretrained/vlm -> (repository, commit)
    "Qwen3-VL-4B-Instruct": ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
    "gemma-4-E4B-it": ("google/gemma-4-E4B-it", "ee0ef6023621cff504d758262d4e04895a5af4a2"),
}
RUNTIME = {  # repository -> (commit used, files the code loads, what for)
    "bert-base-chinese": ("8f23c25b06e129b6c986331a13d8d025a92cf0ea",
                          ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt"],
                          "inference: MBR of the root-cause text"),
    "timm/vit_base_patch14_reg4_dinov2.lvd142m": ("3b06466a5548c52b8b98822e1390987695fcbf82", ["model.safetensors"],
                                                  "inference: visual types (add_types); training: IR classifiers"),
    "timm/vit_large_patch14_reg4_dinov2.lvd142m": ("f3c408e77602bb412aa65fb03dfa0d5f95cb3832", ["model.safetensors"],
                                                   "training: IR classifiers"),
    "timm/convnext_tiny.fb_in22k_ft_in1k": ("bc48a87f119bae1b06418f5340bfa97ef75d4609", ["model.safetensors"],
                                            "training: EO crack classifier"),
}


def main():
    for name, (repo, rev) in VLM.items():
        out = os.path.join(ROOT, "work", "pretrained", "vlm", name)
        print("%s @ %s -> %s" % (repo, rev[:8], os.path.relpath(out, ROOT)), flush=True)
        snapshot_download(repo, revision=rev, local_dir=out)
    for repo, (rev, files, use) in RUNTIME.items():
        got = os.path.basename(os.path.normpath(snapshot_download(repo, allow_patterns=files)))
        print("%-44s main = %s  %s  (%s)" % (repo, got[:8], "OK" if got == rev else "DIFFERS from %s" % rev[:8], use),
              flush=True)


if __name__ == "__main__":
    main()
