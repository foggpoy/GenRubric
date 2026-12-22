# GenRubric: Self-Evolving Rubric Generation for Scalable LLM Evaluation

<p align="center">
  <a href="https://arxiv.org/abs/2608.29856"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?logo=arxiv" alt="Paper"></a>
  <a href="https://huggingface.co/chenyifan0929/GenRubric-4B"><img src="https://img.shields.io/badge/Model-GenRubric--4B-yellow?logo=huggingface" alt="GenRubric-4B"></a>
  <a href="https://huggingface.co/chenyifan0929/GenRubric-8B"><img src="https://img.shields.io/badge/Model-GenRubric--8B-yellow?logo=huggingface" alt="GenRubric-8B"></a>
  <a href="https://huggingface.co/chenyifan0929/GenRubric-14B"><img src="https://img.shields.io/badge/Model-GenRubric--14B-yellow?logo=huggingface" alt="GenRubric-14B"></a>
</p>

<p align="center">
  <img src="figure/framework.png" width="95%">
</p>

## Introduction

**GenRubric** is a family of models for **query-specific rubric generation**, designed to support scalable and fine-grained evaluation of large language models on open-ended tasks. Instead of relying on manually constructed rubrics or additional human annotations, GenRubric improves rubric generation through **self-evolution**. Experiments across multiple domains show that GenRubric generates rubrics whose induced evaluations better align with expert-written rubrics, while also generalizing well to domains not seen during training.

## Acknowledgements

Our training implementation is based on [verl](https://github.com/verl-project/verl).
We sincerely thank the authors and contributors for open-sourcing their work.

## Citation

If you find GenRubric useful in your research, please consider citing our paper:

```bibtex
@misc{chen2026genrubricselfevolvingrubricgeneration,
      title={GenRubric: Self-Evolving Rubric Generation for Scalable LLM Evaluation}, 
      author={Yifan Chen and Haitao Li and Qingyao Ai and Fengbin Zhu and Tat-Seng Chua and Min Zhang and Yiqun Liu},
      year={2026},
      eprint={2608.29856},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.29856}, 
}
```
