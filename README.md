# Speech-to-Text Pipeline with HuBERT

## Overview

This project implements an Automatic Speech Recognition (ASR) pipeline using a pretrained HuBERT model to transcribe speech samples from the Mozilla Common Voice dataset. The objective was to evaluate transcription quality and investigate how different text refinement strategies influence speech recognition performance.

## Features

- Speech-to-text transcription using HuBERT
- Audio preprocessing and resampling
- Word Error Rate (WER) evaluation
- Text refinement using DistilGPT-2
- Rule-based text normalization
- Comparative analysis of post-processing approaches

## Dataset

This project uses a subset of the Mozilla Common Voice dataset.

Each sample contains:

- Audio recordings
- Human-verified transcripts
- Metadata information

For experimentation, a subset of 30 validated English samples was selected.

## Model

The speech recognition system is based on **HuBERT (Hidden-Unit BERT)**, a self-supervised speech representation model developed by Meta AI.

Rather than training a model from scratch, this project uses a pretrained HuBERT checkpoint for inference-only evaluation.

## Pipeline Architecture

1. Audio Loading
2. Preprocessing and Resampling
3. HuBERT Inference
4. Text Decoding
5. Text Refinement
6. Word Error Rate Evaluation

## Text Refinement Approaches

### DistilGPT-2 Refinement

DistilGPT-2 was evaluated for punctuation restoration and sentence capitalization.

Results showed that the model frequently introduced hallucinated words and phrases, making it unsuitable for accurate ASR refinement.

### Rule-Based Normalization

The rule-based approach focused on:

- Sentence capitalization
- Punctuation insertion
- Whitespace cleanup

This method preserved transcription content while improving readability and producing more reliable WER measurements.

## Evaluation

Performance was assessed using **Word Error Rate (WER)** by comparing generated hypotheses against human-provided reference transcripts.

The experiments demonstrated that deterministic normalization methods provided more stable and trustworthy improvements than generative language models for speech transcription refinement.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- HuBERT
- DistilGPT-2
- Mozilla Common Voice
- Word Error Rate (WER)

## Key Takeaways

- Pretrained HuBERT models provide strong speech recognition performance with minimal setup.
- Generative language models may hallucinate content during transcription refinement.
- Rule-based normalization offers a lightweight and reliable alternative for improving readability.
- WER remains an effective metric for evaluating ASR systems.

## Future Improvements

Potential extensions include:

- Fine-tuning HuBERT on Common Voice
- Testing Whisper and Wav2Vec2 models
- Evaluating larger datasets
- Developing a real-time speech transcription interface

## Authors

Joshua Smith  
Zachary Harris  
Joshua Vach
