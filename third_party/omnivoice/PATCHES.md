# Local patches on VoiceStudio OmniVoice 0.6.3

Vendored from https://github.com/debpalash/VoiceStudio tag `v0.6.3`
(`omnivoice/`, Apache-2.0 model code by Han Zhu; VoiceStudio app is AGPL-3.0).

Intel Mac cannot install torch newer than 2.2.2, and transformers 5.x refuses
that torch. Changes kept to the minimum needed for CPU inference:

1. `omnivoice/models/omnivoice.py`: import `flex_attention` only when torch
   provides it (training path). Inference does not use it.
2. Same file: load `HiggsAudioV2TokenizerModel` from the vendored
   `higgs_audio_v2_tokenizer/` package (transformers 5.3, Apache-2.0), adapted
   to transformers 4.57 APIs.
3. Same file: if `AutoFeatureExtractor` cannot load the Higgs extractor, use
   the tokenizer `sample_rate` (OmniVoice only reads that field).

The Higgs sources keep their Apache-2.0 headers. See `LICENSE-APACHE-2.0` and
`LICENSE-AGPL-3.0`.
