# GPS: Generalizable Predictive Prompt Selection



<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2602.01970-b31b1b.svg)](https://arxiv.org/pdf/2602.01970)
[![Team Page](https://img.shields.io/badge/Team-Page-blue)](https://www.thuidm.com/)
[![GitHub](https://img.shields.io/github/stars/thu-rllab/GPS?style=social)](https://github.com/thu-rllab/GPS)

</div>

**[2026/05] GPS has been accepted by ICML 2026!** 🎉

This repository contains code for **Generalizable Predictive Prompt Selection (GPS)**, a novel online prompt selection framework that designs a small generalizable prompt predictive model and crafts a principled batch acquisition strategy to steer efficient reinforcement learning (RL) post-training of Large Reasoning Models.


![GPS framework](assets/framework.png)

## 🔧 Installation

Ensure you have **CUDA ≥ 12.4**, then run:

```bash
conda create -n verl python=3.10 -y
conda activate verl
bash prepare.sh
```

This script installs all required packages and dependencies.

## 📦 Dataset Preparation

We support multiple reasoning tasks. Run the following scripts to preprocess each dataset:

```bash
# Mathematics dataset
python recipe/GPS/data_preprocess/deepscaler.py --local_dir='./data/deepscaler'

# Countdown
python recipe/GPS/data_preprocess/countdown.py --local_dir='./data/countdown3to4_20k'

python recipe/GPS/data_preprocess/countdown4.py --local_dir='./data/countdown4_20k'

python recipe/GPS/data_preprocess/merge_parquet.py --input_files ./data/countdown3to4_20k/test.parquet ./data/countdown4_20k/test.parquet --output_file ./data/countdown/test.parquet

cp ./data/countdown3to4_20k/train.parquet ./data/countdown/
```

## 📥 Download Pretrained Models

You can download models from [Hugging Face](https://huggingface.co/) as follows (example shown with DeepSeek-R1-Distill-Qwen-1.5B):

```bash
huggingface-cli download --resume-download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --local-dir models/DeepSeek-R1-Distill-Qwen-1.5B
```

> Tip: You can change `--local-dir` to your own model path. Be sure to match it with your training configs.

## 🚀 Training

Training scripts are located in:

```bash
recipe/GPS/scripts/
```

These include task-specific scripts for launching GPS and baseline methods with different backbones and datasets.

Below is an example of how to launch GPS training on the Countdown task with Qwen3-4B:


```bash
bash recipe/GPS/scripts/countdown/qwen3-4b/cd_verl_4b_gps.sh
```


## Citation

If you find our work useful, please consider citing:

```bibtex
@article{qu2026small,
  title={Small Generalizable Prompt Predictive Models Can Steer Efficient RL Post-Training of Large Reasoning Models},
  author={Qu, Yun and Wang, Qi and Mao, Yixiu and Zou, Heming and Jiang, Yuhang and Liu, Weijie and Bai, Clive and Yang, Kai and Chen, Yangkun and Yang, Saiyong and others},
  journal={arXiv preprint arXiv:2602.01970},
  year={2026}
}

@inproceedings{qu2026can,
  title={Can prompt difficulty be online predicted for accelerating rl finetuning of reasoning models?},
  author={Qu, Yun and Wang, Qi and Mao, Yixiu and Hu, Vincent Tao and Ommer, Bj{\"o}rn and Ji, Xiangyang},
  booktitle={Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1},
  pages={1240--1250},
  year={2026}
}
```


## Acknowledgements

This project is built upon [veRL](https://github.com/volcengine/verl). We thank the authors for their great work!
