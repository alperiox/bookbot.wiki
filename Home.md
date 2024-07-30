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

The corresponding future TODOs are added to each subheading.

## Training

The system allows users to train models on input text using various configurable parameters such as embedding size, hidden layer size, context length (block size), batch size, learning rate, etc.

- [ ] Adam optimizer

## Generation

After training, users can generate new text by providing a context and specifying the number of tokens to generate.

## Tokenization

Currently the only implemented tokenizer is a character-level tokenization for processing input text.

- [ ] GPT tokenizer

## Visualizations

The project also includes functions for visualizing model performance, including embedding weights, attention heatmaps and layer output histograms.

- [ ] Move the visualization tools to the corresponding model's class
- [ ] graphs to check out the layer outputs' distributions.
- [ ] graphs to check the gradient flow
- [ ] summary of the training

## CLI Interface

It provides a command-line interface for training models and generating text, with numerous configurable options.

- [ ] Move the project to [Typer](https://typer.tiangolo.com/) (Optional)

## File Handling

Currently supports PDF and TXT file formats as input.

- [ ] Support for reading audio files (Optional)
