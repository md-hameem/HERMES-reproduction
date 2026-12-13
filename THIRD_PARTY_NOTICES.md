# Third-party notices

The [MIT license](LICENSE) retains the original copyright notice for Haowei Zhang (2026). It covers the repository code where applicable. Separate terms govern the following materials.

| Component | Attribution and scope |
|---|---|
| [HERMES](https://arxiv.org/abs/2601.14724) | Haowei Zhang, Shudong Yang, Jinlan Fu, See-Kiong Ng and Xipeng Qiu. This fork builds on their [streaming implementation](https://github.com/haowei-freesky/HERMES). The upstream README also acknowledges [ReKV](https://github.com/Becomebright/ReKV). The prospective memory analysis is a separate study. |
| [LLaVA-OneVision](https://github.com/LLaVA-VL/LLaVA-NeXT) | External model dependencies. Consult the [0.5B](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf) and [7B](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf) cards and underlying Qwen2 and SigLIP terms before use. Weights are excluded from the deposit. |
| [Transformers](https://github.com/huggingface/transformers/blob/66bc4def9505fa7c7fe4aa7a248c34a026bb552b/LICENSE) | Copyright 2018– The Hugging Face team. Apache-2.0. The replay installs the pinned upstream source as an external dependency. Preserve applicable notices if redistributing it. |
| [StreamingBench](https://huggingface.co/datasets/mjuicem/StreamingBench) | Junming Lin and colleagues. The dataset card does not specify a license in its metadata. No general redistribution permission is assumed. Obtain media from the original provider and observe source and rights-holder terms. The repository MIT license does not grant rights to benchmark content. The [deposit manifest](paper/submission_package/zenodo_upload_manifest.md) excludes videos, stills and media bundles. |
| [DROID](https://droid-dataset.github.io/) | Khazatsky et al. and the DROID Dataset Team. Historical resized frames are described in the [protocol](<docs/reports/2026-11-27 droid natural history protocol.md>) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are outside the manuscript replay. |
| Elsevier | CAS class and common style retain their LPPL 1.3c-or-later notices. The bundled elsarticle-num bibliography style retains Elsevier's LPPL 1.3-or-later notice. See the headers in [the flat sources](paper/submission_package/em_source/). |

Fonts are external build prerequisites. The code license does not relicense articles, fonts, third-party assets or data. Use the manifest for the scoped Zenodo deposit rather than uploading the whole working tree.
