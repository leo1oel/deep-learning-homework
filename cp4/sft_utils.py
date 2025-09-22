# coding=utf-8
# Copyright 2024 The Numina Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from typing import Literal

from transformers import AutoTokenizer, PreTrainedTokenizer

CHAT_TEMPLATE = """<|begin_of_text|>{% for message in messages %}{% if message['role'] == 'system' %}<|start_header_id|>system<|end_header_id|>{{ message['content'] }}<|eot_id|>{% elif message['role'] == 'user' %}<|start_header_id|>user<|end_header_id|>{{ message['content'] }}<|eot_id|>{% elif message['role'] == 'assistant' %}<|start_header_id|>assistant<|end_header_id|>{{ message['content'] }}<|eot_id|>{% endif %}{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>{% endif %}"""


def apply_chat_template(
    example,
    tokenizer,
    task: Literal["sft", "generation"],
):
    if task in ["sft", "generation"]:
        messages = example["messages"]
        # We add an empty system message if there is none
        if messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": ""})
        example["text"] = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True if task == "generation" else False,
        )
    else:
        raise ValueError(
            f"Task {task} not supported, please ensure that the provided task is one of {['sft', 'generation']}"
        )
    return example


def get_tokenizer(
    model_name_or_path, set_pad_token: bool = True
) -> PreTrainedTokenizer:
    """Get the tokenizer for the model."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        revision="mains",
        trust_remote_code=False,
    )

    if set_pad_token is True and tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Set reasonable default for models without max length
    if tokenizer.model_max_length > 100_000:
        tokenizer.model_max_length = 2048

    tokenizer.chat_template = CHAT_TEMPLATE

    return tokenizer


def load_datasets(dataset_name_or_path):
    """
    加载训练数据集和评估数据集。

    参数:
        dataset_name_or_path (str): 数据集名称或路径

    返回:
        tuple: (train_dataset, eval_dataset)
    """
    # 检查路径是否存在
    import os

    from datasets import DatasetDict, load_from_disk

    # 首先尝试直接加载整个DatasetDict
    try:
        raw_datasets = load_from_disk(dataset_name_or_path)
        print(f"成功加载数据集字典: {dataset_name_or_path}")
        print(f"可用分割: {list(raw_datasets.keys())}")

        # 如果是DatasetDict，提取训练集和评估集
        if isinstance(raw_datasets, DatasetDict):
            train_key = (
                "train" if "train" in raw_datasets else next(iter(raw_datasets.keys()))
            )
            eval_key = (
                "test"
                if "test" in raw_datasets
                else "validation"
                if "validation" in raw_datasets
                else train_key
            )

            train_dataset = raw_datasets[train_key]
            eval_dataset = raw_datasets[eval_key]
            return train_dataset, eval_dataset
    except Exception as e:
        print(f"尝试直接加载失败: {e}")

    # 如果直接加载失败，尝试分别加载train和test子目录
    train_path = os.path.join(dataset_name_or_path, "train")
    test_path = os.path.join(dataset_name_or_path, "test")

    # 检查并加载训练集
    if os.path.exists(train_path):
        try:
            train_dataset = load_from_disk(train_path)
            print(f"成功加载训练集: {train_path}")
        except Exception as e:
            raise ValueError(f"无法加载训练集: {e}")
    else:
        raise FileNotFoundError(f"训练集路径不存在: {train_path}")

    # 检查并加载评估集
    if os.path.exists(test_path):
        try:
            eval_dataset = load_from_disk(test_path)
            print(f"成功加载评估集: {test_path}")
        except Exception as e:
            print(f"警告: 无法加载评估集: {e}")
            # 如果没有评估集，使用训练集的一小部分
            eval_dataset = train_dataset.select(range(min(100, len(train_dataset))))
            print("使用训练集的一小部分作为评估集")
    else:
        print(f"警告: 评估集路径不存在: {test_path}")
        # 如果没有评估集，使用训练集的一小部分
        eval_dataset = train_dataset.select(range(min(100, len(train_dataset))))
        print("使用训练集的一小部分作为评估集")

    # 打印数据集信息
    print(f"训练集大小: {len(train_dataset)}")
    print(f"评估集大小: {len(eval_dataset)}")

    return train_dataset, eval_dataset
