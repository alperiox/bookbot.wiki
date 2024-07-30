# Introduction

This project is a text generation system called "bookbot" that uses neural networks to generate text in the style of a given input file.

The project reads the given file in one of the following file types:

- PDF
- TXT

And then uses a neural network to generate text that resembles the style of the input.

This project is both an educational tool for understanding neural network-based text generation and a practical application for generating text in the style of given input documents.

It implements three types of neural network architectures purely in PyTorch:

- MLP (Multi-Layer Perceptron)
- Hierarchical MLP (inspired by WaveNet)
- GPT (Generative Pre-trained Transformer)

## Implementation details

The models are build from scratch using PyTorch, including custom implementations of layers like batch normalization and attention mechanism.

Potential future work includes improvements with different transformer-based techniques and different tokenizer approaches along with new optimization techniques. All of the techniques are implemented from scratch and explained in detail in the wiki.

Considering this project's context, all explanations are made by assuming the model is a text-generation one.

Every modeling requires a form of transformation to map the input text into a set of numbers. Currently, the project only supports character-level tokenizers. So we map every unique character to a unique number. 

For example, given an input data of "3+2=5;2+4=6", the mapping should look like this:

| Character | Token |
|-----------|-------|
| 3 | 0 |
| + | 1 | 
| 2 | 2 |
| = | 3 | 
| 5 | 4 | 
| ; | 5 |
| 4 | 6 | 
| 6 | 7 |

Once we construct this lookup table, we can then map any character given in this context to a natural number. Thus, our mathematical model can now process these as input vectors. (ex. `2+2=4` -> `2 1 2 3 6`)

### Multi-Layer Perceptron (MLP)

Work in progress. (I'm too lazy to explain it at the moment)

### Hierarchical Multi-Layer Perceptron

In the [WaveNet](https://arxiv.org/pdf/1609.03499)'s paper, authors used stacked dilated convolutions and skipped input values with certain steps. This approach made it possible to process multiple time steps simultaneously while preserving the input order.

![wavenet's hierarchical processing](https://i.imgur.com/Q3i9cSp.png)

In MLP, I implemented a simple model where the next token is predicted using the previous token. So it was processing just one previous token to predict the next one.

But of course, I needed a way to increase the receptive field of the model, so I would be able to process more tokens in one go.

To implement such an approach, the `FlattenConsecutive` layer is introduced in the `net.py` file. After the embeddings are received, they are flattened in such a way that the embeddings of the consecutive tokens are concatenated. This makes it possible for the next layers to process multiple consecutive tokens in one go, increasing the receptive field.

Such a description might not be as intuitive as I thought, so let's work through some numbers:

Let's assume the following setting; `N` samples, `4` context length, `V` vocabulary size and `6` as the embedding dimensions. We assume to process two tokens together. The data flow will be as in the below:

The inputs will be (N, 6), and the resulting shape after getting the embeddings is (N, 4, 6).

At this point, the data will be processed in the `FlattenConsecutive`. Due to PyTorch's way of storing the tensors, it's possible to use the `view` function and simply reorder the tensor's values.

The embeddings were (N, 4, 6), if we use the `view` function and reorder its values as (N, 4 / 2, 6 * 2), it automatically concatenates the consecutive embedding vectors.

We can see it better in the following example:

```py
import torch

torch.manual_seed(42)

# think of it as the embedding outputs for two samples.
# I generated random integers to see the reordering clearly.
emb_outs = torch.randint(0, 10, (2, 4, 6)) 

In : emb_outs
Out: tensor([[[2, 7, 6, 4, 6, 5],
            [0, 4, 0, 3, 8, 4],
            [0, 4, 1, 2, 5, 5],
            [7, 6, 9, 6, 3, 1]],

            [[9, 3, 1, 9, 7, 9],
            [2, 0, 5, 9, 3, 4],
            [9, 6, 2, 0, 6, 2],
            [7, 9, 7, 3, 3, 4]]])

In : emb_outs.view(2, 4 // 2, 2 * 6)
Out: tensor([[[2, 7, 6, 4, 6, 5, 0, 4, 0, 3, 8, 4],
            [0, 4, 1, 2, 5, 5, 7, 6, 9, 6, 3, 1]],

            [[9, 3, 1, 9, 7, 9, 2, 0, 5, 9, 3, 4],
            [9, 6, 2, 0, 6, 2, 7, 9, 7, 3, 3, 4]]])
```

As you can see in the example above, the consecutive vectors are concatenated automatically, making it possible for the model to process multiple tokens at once.

Other than this little trick, there's nothing different with MLP implementation.

### GPT

Work in progress (there's too much to explain and I need some visualizations first)

## Training

The system allows users to train models on input text using various configurable parameters such as embedding size, hidden layer size, context length (block size), batch size, learning rate, etc.

- [ ] Adam optimizer

## Generation

After training, users can generate new text by providing a context and specifying the number of tokens to generate.

## Tokenization

Currently, the only implemented tokenizer is a character-level tokenization for processing input text.

- [ ] GPT tokenizer

## Visualizations

The project also includes functions for visualizing model performance, including embedding weights, attention heatmaps, and layer output histograms.

- [ ] Move the visualization tools to the corresponding model's class.

## CLI Interface

It provides a command-line interface for training models and generating text, with numerous configurable options.

- [ ] Move the project to [Typer](https://typer.tiangolo.com/) (Optional)

## File Handling

Currently supports PDF and TXT file formats as input.

- [ ] Support for reading audio files (Optional)
