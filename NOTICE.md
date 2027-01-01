# Atribución

El código de esta app (glue Gradio / desktop) es MIT (ver `LICENSE`).
Los modelos y bibliotecas de terceros **no** son MIT de Lucas Tomasi.

| Pieza | Uso | Origen |
|---|---|---|
| `third_party/vc` | Convertir y entrenar | Applio / RVC |
| HuBERT / ContentVec, RMVPE, f0G/D 40k (48k opcional) | Entrenar / convertir | Hugging Face `lj1995/VoiceConversionWebUI` (gratis) |
| FCPE | F0 en Convertir | `torchfcpe` (pesos empaquetados, MIT) |
| Chatterbox multilingual ONNX q4 | Clon zero-shot | `onnx-community/chatterbox-multilingual-ONNX` (MIT) |
| Piper es_AR daniela | TTS de respaldo | `rhasspy/piper-voices` (MIT) |
| UVR MDX ONNX | Separar | TRvlvr `all_public_uvr_models` (gratis, GitHub Releases) |
| yt-dlp | YouTube | yt-dlp |
| ACE-Step 1.5 (opcional) | Generar canción | ACE-Music/ACE-Step-1.5 (MIT). Pesos `ACE-Step/Ace-Step1.5`. No van en el zip. |
| VoiceStudio / OmniVoice (opcional) | Motor remoto de uso personal | Servidor propio. OmniVoice en español **no es comercial**. Apagado por defecto. |
| Autograpp (opcional) | Registrar autoría | https://autogr.app — solo huella SHA-256 y metadatos, opt-in. |

Internet se usa para acelerar o para cuotas gratis. Si no hay red, lo que ya está en disco sigue andando.
