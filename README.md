
# Right to Be Forgotten, Right to Remain Usable: Content-Selective Unlearning for Vision-Language Models (FOCUS)


## About The Project
**FOCUS** is a machine unlearning (MU) method for Vision Language Models (VLMs).
Rather than applying coarse-grained unlearning updates over full multimodal sequences, FOCUS identifies sensitive text spans and use cross-attention maps to localize their semantically aligned visual tokens. To filter out the intertwined global contextual information inherent in these localized visual features, identifies further uses Singular Value Decomposition (SVD)-based decoupling on the selected embeddings, effectively minimizing interference with the model’s visual knowledge.

<br>

## Getting Started
### File Structure 
```
FOCUS-code
├── config
├── data_loader.py
├── data_module.py
├── utils.py
├── evaluate_util.py
├── Text Token Selection.py
├── Visual Token Selection.py
├── finetune.py
└── forget.py
```
There are several parts of the code:

- `data_loader.py` & `data_module.py` & `utils.py`: This file mainly contains the preprocessing of the dataset and model loading.
- `finetune.py`: This file contains the finetuning VLMs on FIUBench so that they learn fictitious entity-related knowledge.
- `Text Token Selection.py`: This file corresponds to Section 4.1 Sensitive Text Token Selection in the paper.
- `Visual Token Selection.py`: This file corresponds to Section 4.2 Sensitive Visual Token Selection in the paper.
- `forget.py`: The main unlearning process. 
- `evaluate_util.py`: The main evaluating process. 

<br>

### Requirements

* python 3.10.18 
* [pytorch](https://pytorch.org/get-started/locally/) 2.2.2 
* CUDA 12.1 and above are recommended (this is for GPU users)
* numpy 1.26.4
* transformers 4.57.0

Before running the project, make sure you have set up the right environment and installed the above required packages.

<br>

### Hyper-parameters 

For details, see the `config` folder.

<br>

### Run
1. Finetune VLMs on FIUBench so that they learn fictitious entity-related knowledge

```python
$ python finetune.py 
```

2. Unlearning 
```python
$ python Text Token Selection.py 
$ python Visual Token Selection.py 
$ python forget.py 
```
3. Evaluation
```python
$ python evaluate_util.py 
```
<br>

## Note
- This code is based on the original implementation of[FIUBench](https://github.com/SaFo-Lab/FIUBench).
- A GPU is not required, but we recommend using one to increase the running speed. 

<br>









