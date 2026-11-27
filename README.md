\# Multi-Speaker Identification and Separation



AI-based system for multi-speaker identification, speaker counting, diarization, voice activity detection, speaker embedding, clustering, and source separation from mixed audio recordings.



\## Main Features



\- Voice Activity Detection (VAD)

\- Speaker Counting

\- Speaker Identification and Grouping

\- Speaker Diarization

\- ECAPA-TDNN Speaker Embeddings

\- Speaker Similarity Analysis

\- Speaker Clustering

\- Overlap Speech Analysis

\- Audio Preprocessing with FFmpeg

\- Batch Audio Analysis

\- Source Separation Experiments



\## Technologies



\- Python

\- SpeechBrain

\- ECAPA-TDNN

\- pyannote.audio

\- WavLM

\- SepFormer

\- scikit-learn

\- FFmpeg



\## Current Approach



The current speaker-counting prototype uses one-second analysis points with approximately five seconds of surrounding audio context.



ECAPA-TDNN generates speaker embeddings, cosine similarity is calculated between embeddings, and clustering is used to estimate the number of distinct speakers.



\## Initial Results



| Recording | Estimated Speakers | Expected | Result |

|---|---:|---:|---|

| new(2).mp3 | 7 | 7 | Correct |

| new.mp3 | 3 | 3 | Correct |

| SLR162\_audio\_1.wav | 2 | 2 | Correct |

| WhatsApp short recording | 2 | 3 | Incorrect |



Initial validation: \*\*3/4 correct\*\* on the tested recordings.



These are preliminary prototype results, not a final benchmark.



\## Dataset



The project includes experiments with the OpenSLR SLR162 multi-speaker audio dataset.



Audio recordings, datasets, model weights, and generated processing files are excluded from the Git repository where appropriate.



\## Project Status



\*\*Research / Prototype\*\*



Speaker counting and speaker grouping are currently functional and have produced promising results on initial recordings.



Robust multi-speaker source separation and overlap handling are still under development.



\## Future Work



\- Improve speaker-count accuracy

\- Improve overlapping-speech handling

\- Reduce background noise and music

\- Improve multi-speaker source separation

\- Evaluate on a larger dataset

\- Add quantitative evaluation metrics

\- Improve the user interface

\- Build a more robust end-to-end pipeline



\## Installation



```powershell

py -3.12 -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

pip install -r requirements.txt

