

https://github.com/user-attachments/assets/c88f6ec7-5e9e-42bc-ba80-46f4f0855ff8

# StotraVani — Custom-Trained Sanskrit Chanting Voice
**An AI-powered Sanskrit Stotra and Chanting Voice, fine-tuned on traditional recordings to preserve the authentic voice, pronunciation, rhythm, and depth of classical Sanskrit recitation.**

![StotraVani
Demo](https://github.com/user-attachments/assets/88201561-ef70-47a9-b494-f853e29c6263)

## 1. Project Overview

StotraVani is a custom-trained AI voice generation system designed to reproduce classical Sanskrit chanting in a natural, consistent, and authentic voice.

The project started with an existing Sanskrit chanting model that already understood classical Sanskrit pronunciation and *Anuṣṭubh* meter. Rather than building a voice model from scratch, I adapted this pretrained model using recordings of my father's chanting voice.

I fine-tuned all **337 million parameters** of the acoustic model using a carefully curated dataset of 33 clean recordings, preserving the model's existing Sanskrit knowledge while adapting its voice identity.

The initial generated audio had an unnatural raspy and buzzy quality. Instead of treating this as a model-training problem, I investigated the acoustic characteristics and identified a mismatch between the original vocoder and the target voice's natural pitch.

Replacing the original decoder with a universal 24 kHz neural vocoder (Vocos) significantly improved the output, preserving the natural depth and clarity of the approximately 105 Hz baritone voice.

The result is a personalized Sanskrit chanting voice capable of generating both familiar and previously unseen verses.

## 2. System Architecture

StotraVani follows an end-to-end text-to-speech pipeline combining a fine-tuned Diffusion Transformer (DiT) with a neural vocoder.

```mermaid
flowchart LR
    A["Sanskrit Text<br/>Devanagari"] --> B["Text Processing<br/>Tokenization & Alignment"]
    C["Reference Voice<br/>Clean Chant Recording"] --> D["Fine-Tuned DiT<br/>337M Parameters"]
    B --> D
    D --> E["100-Band<br/>24 kHz Mel Spectrogram"]
    E --> F["Vocos Neural Vocoder"]
    F --> G["24 kHz WAV Audio"]
    G --> H["Audio Quality Validation"]
    H --> I["Listen & Learn Application"]
```

### End-to-End Pipeline

| Stage | Implementation | Purpose |
| :--- | :--- | :--- |
| Dataset Preparation | 33 curated audio clips | Clean, aligned Sanskrit chanting samples |
| Model Initialization | Pretrained Sanskrit Chant DiT | Retain Sanskrit pronunciation and rhythmic knowledge |
| Model Fine-Tuning | Full-weight fine-tuning | Adapt the model to the target voice |
| Acoustic Generation | Diffusion Transformer | Generate 100-band log-mel spectrograms |
| Audio Reconstruction | Vocos | Convert spectrograms into 24 kHz audio |
| Quality Validation | Custom audio metrics | Detect noise, clipping, and pitch deviations |
| Application Integration | Listen & Learn | Deliver generated Sanskrit chants |

## 3. Core AI Components

### 3.1 Acoustic Model — Diffusion Transformer (DiT)

**The Brain of StotraVani**

- Approximately 337 million parameters.
- Initialized from a pretrained Sanskrit chanting DiT.
- Fine-tuned using 100% of the model's trainable weights.
- Accepts Sanskrit text in Devanagari along with a reference audio recording.
- Generates a 100-band, 24 kHz log-mel spectrogram.

The pretrained model provided an important foundation: Sanskrit character handling, conjunct pronunciation, and classical *Anuṣṭubh* chanting patterns.

Instead of training these capabilities from scratch, the fine-tuning process adapted the acoustic characteristics and voice identity to the target speaker.

### 3.2 Neural Vocoder — Vocos

**The Voice Reconstruction Engine**

The vocoder converts the generated mel spectrogram into an actual audio waveform.

The original bundled BigVGAN-v2 decoder produced unwanted raspiness when processing the target voice. The underlying issue was a mismatch between the original decoder's training characteristics and the target speaker's deeper vocal pitch.

I replaced it with:

`charactr/vocos-mel-24khz`

This decoder supports the same 100-band, 24 kHz mel representation and delivered substantially better harmonic clarity for the target baritone voice. This was one of the most important engineering breakthroughs in the project.

## 4. Experimentation: LoRA vs. Full-Weight Fine-Tuning

One of the key experiments was comparing parameter-efficient fine-tuning against full-weight model adaptation.

| Approach | Parameters Updated | Observed Result |
| :--- | :--- | :--- |
| LoRA (`r=16`) | 0.85% | Residual characteristics of the original voice remained, producing an unnatural voice blend. |
| Full-Weight Fine-Tuning | 100% (~337M) | Much stronger target voice identity while retaining Sanskrit pronunciation and rhythmic characteristics. |

**Why full-weight fine-tuning?**

The LoRA experiment did not sufficiently adapt the acoustic model to the target voice. Full-weight fine-tuning allowed the model to adjust its complete acoustic representation rather than relying on a small set of low-rank parameter updates. The 800-step checkpoint produced the best overall voice identity in the experiments.

## 5. Solving the Audio Quality Problem

After fine-tuning, the generated voice had the expected vocal identity but still exhibited an undesirable raspy and buzzy sound. I investigated two potential sources.

### Problem 1: Vocoder and Pitch Mismatch

The original BigVGAN-v2 decoder was associated with a higher-pitched voice profile, whereas the target speaker had a natural fundamental frequency around 105 Hz.

| Decoder / Measurement | HNR |
| :--- | :--- |
| Original BigVGAN-v2 output | 4.2 dB |
| Earlier clean-audio measurement | 11.7 dB |
| Vocos reconstruction | ~11.5 dB |

Replacing the decoder improved the harmonic-to-noise characteristics considerably.

### Problem 2: Reference Audio Quality

The reference audio also influenced the generated output. Two recordings were compared:

| Recording | High-Frequency Hiss |
| :--- | :--- |
| `vs_clip_011.wav` | 2.79% |
| `vs_clip_017.wav` | 0.04% |

The cleaner recording was selected as the default reference prompt. This reduced unwanted noise characteristics without relying on aggressive equalization or destructive denoising.

**Key learning:** Better voice generation is not always achieved by training a larger model or increasing training steps. Understanding the complete signal-generation pipeline is equally important.

## 6. Model Training Configuration

| Parameter | Configuration |
| :--- | :--- |
| Model Architecture | Diffusion Transformer |
| Model Size | ~337M parameters |
| Training Strategy | Full-Weight Fine-Tuning |
| Dataset | 33 curated audio recordings |
| Total Audio Duration | ~2.25 minutes |
| Optimizer | AdamW |
| Weight Decay | 0.01 |
| Initial Learning Rate | 3e-5 |
| Final Learning Rate | 5e-6 |
| Learning Rate Schedule | Cosine Decay |
| Warmup Steps | 50 |
| Training Steps | 800 |
| Batch Size | 2 |
| Gradient Accumulation | 4 |
| Effective Batch Size | 8 |
| Precision | FP16 |
| Training Environment | Google Colab T4 |
| Peak VRAM Usage | ~7.9 GB |
| Training Duration | ~10–14 minutes |

The pretrained checkpoint significantly reduced training requirements compared with training a Sanskrit voice model from scratch.

## 7. Production Inference Configuration

The following inference configuration was selected after experimentation.

| Parameter | Value |
| :--- | :--- |
| Acoustic Model | Fine-tuned DiT checkpoint |
| Vocoder | `charactr/vocos-mel-24khz` |
| Reference Audio | `vs_clip_017.wav` |
| Diffusion Steps (NFE) | 64 |
| Guidance Scale (CFG) | 3.5 |
| Generation Speed | 0.88 |
| Seconds per Syllable | 0.28 |
| Default Seed | 42 |
| Peak Amplitude Limit | 0.95 |
| Output Sample Rate | 24 kHz |

A deterministic seed is used for reproducibility, with alternate seeds available when a generated verse does not pass validation.

## 8. Audio Quality Validation

I implemented a custom audio evaluation pipeline to automatically measure the quality of generated audio before integrating it into the application. Each generated WAV file is evaluated using three primary metrics:

- **Harmonic-to-Noise Ratio (HNR):** Measures the relationship between harmonic components and background noise. Higher HNR generally indicates cleaner, more periodic voiced audio. **Acceptance threshold:** `≥ 10.5 dB`
- **Fundamental Frequency (F0):** Measures the fundamental vocal pitch. **Target voice range:** `100–112 Hz`
- **Clipping Detection:** Identifies samples that exceed the configured clipping threshold. **Acceptance requirement:** `0 clipped samples`

### Validation Results

| Generated Verse | Duration | HNR | Clipping | Result |
| :--- | :--- | :--- | :--- | :--- |
| Śuklāmbaradharam | 8.69 sec | 11.8 dB | 0 | Passed |
| Viśvaṁ Viṣṇur... (Unseen Verse) | 8.83 sec | 13.2 dB | 0 | Passed |
| Original BigVGAN-v2 Output | — | 4.2 dB | — | Failed |

The results demonstrate that the fine-tuned model can generate previously unseen Sanskrit verses while maintaining the desired voice characteristics.

## 9. Repository and Model Artifacts

The repository contains the application code, inference configuration, reference assets, and supporting scripts. The large custom-trained model checkpoint is maintained separately rather than committed to Git.

| Component | Approximate Size | Storage |
| :--- | :--- | :--- |
| Source Code, Scripts and Configuration | ~1 MB | Git Repository |
| Fine-Tuned DiT Weights | ~1.3 GB | Private Weight Store |
| Vocos Decoder | ~54 MB | Public Model Repository |

## 10. Future Enhancements

The current training dataset focuses primarily on classical *Anuṣṭubh* chanting. Potential improvements include:

- Expanding the dataset with additional Sanskrit verses and chanting styles.
- Supporting Vedic pitch accents: *Udātta, Anudātta,* and *Svarita*.
- Extending support to Rudram and Purusha Suktam.
- Improving word-level alignment and synchronized text highlighting.
- Adding pronunciation evaluation and verse-level quality scoring.
- Exploring speaker adaptation across different chanting styles.

## 11. Key Engineering Learnings

This project provided practical experience across multiple areas of applied AI engineering:

1. **Transfer Learning:** Leveraging pretrained models instead of training large models from scratch.
2. **Full-Weight Fine-Tuning:** Understanding when LoRA is insufficient for a particular adaptation task.
3. **Audio Signal Processing:** Investigating harmonicity, fundamental frequency, noise, and clipping.
4. **Neural Vocoders:** Understanding the relationship between acoustic representations and waveform reconstruction.
5. **Model Evaluation:** Building automated quality gates instead of relying exclusively on subjective listening.
6. **GPU Optimization:** Fine-tuning a 337M-parameter model within the memory constraints of a Google Colab T4.
7. **Production Engineering:** Separating large model artifacts from application source code and maintaining reproducible inference configurations.

---

## Try StotraVani

**Experience personalized Sanskrit chanting generated using a custom-trained AI voice.**

- [🌐 Launch StotraVani](https://stotravani.pages.dev/)
