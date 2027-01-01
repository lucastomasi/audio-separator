# Atribución y uso comercial

El código de esta app (glue Gradio / desktop) es MIT (ver `LICENSE`).
Los modelos y bibliotecas de terceros **no** son MIT de Lucas Tomasi.

Auditoría para vender Premium (uso comercial de la App). No es asesoramiento legal:
manda la licencia de cada origen. Donde el autor no publicó términos claros, lo
marcamos y **no** lo presentamos como habilitado para uso comercial.

| Pieza | Licencia | ¿Uso comercial en Premium? | Notas |
|---|---|---|---|
| UVR MDX `UVR-MDX-NET-Voc_FT`, `UVR_MDXNET_KARA_2`, `UVR-MDX-NET-Inst_HQ_4` | MIT + crédito a UVR (Anjok07 y aufr33), según el README de Ultimate Vocal Remover | Sí, con crédito | El repo `TRvlvr/model_repo` no trae LICENSE; la base es la declaración del README de UVR. No uses el nombre/logo UVR como si fuera esta App. |
| `Reverb_HQ_By_FoxJoy.onnx` | Tercero (FoxJoy). UVR lo distribuye; **no hay licencia publicada** | No confirmado | “Quitar reverb” usa este peso. Hasta tener confirmación escrita, tratalo como **solo uso personal**. |
| Applio / RVC (`third_party/vc`) | MIT (Applio y RVC). Términos de uso de Applio: derechos sobre el audio, no suplantar | Sí, MIT + términos | Pedimos no usar voces ajenas sin permiso. |
| HuBERT / ContentVec | HuBERT `facebook/hubert-base-ls960`: Apache-2.0. ContentVec: MIT | Sí | Pesos vía `lj1995/VoiceConversionWebUI`. |
| RMVPE | Código Apache-2.0 (Dream-High/RMVPE). El espejo `lj1995` no redeclara el peso | Sí, con crédito; el peso conviene confirmarlo | Usado en Convertir / Entrenar. |
| FCPE (`torchfcpe`) | MIT (CN_ChiTu), pesos empaquetados | Sí | |
| Pretrained RVC f0G/D 40k (48k opcional) | MIT del proyecto RVC (declaración habitual de redistribuidores; crédito a los autores) | Sí, con crédito | |
| Chatterbox multilingual ONNX q4 | MIT (Resemble AI), código y pesos | Sí | Motor TTS comercial de Cambiar letra. |
| Piper `es_AR-daniela-high` | Dataset CC BY-SA 4.0, **fine-tune desde Lessac**. Piper lo deja fuera de la lista de uso comercial | **No** | Respaldo **solo uso personal**. Premium usa Chatterbox. |
| faster-whisper tiny / small / medium | MIT (SYSTRAN). Whisper original: MIT (OpenAI), código y pesos | Sí | small es el predeterminado. |
| ACE-Step 1.5 | Código MIT. Pesos `ACE-Step/Ace-Step1.5` declaran MIT en la ficha; la ficha dice que la música generada puede usarse comercialmente | Sí, según ficha MIT | El encoder `Qwen3-Embedding-0.6B` es Apache-2.0. Opcional, no va en el DMG. |
| VoiceStudio / OmniVoice | App AGPL; pesos OmniVoice **CC-BY-NC** | **No** | Opt-in, apagado, **solo uso personal**. |
| yt-dlp | Unlicense | Sí | YouTube es Premium y opcional. |
| ffmpeg / ffprobe (imageio-ffmpeg o copia en el `.app`) | GPL/LGPL según el build | Invocado como proceso aparte | No enlazamos ffmpeg. Conservá los avisos si redistribuís el binario. |
| Fuentes | Sistema: SF Pro / Helvetica Neue / ui-monospace | Sí (fuentes del SO) | No empaquetamos webfonts de terceros. |
| Íconos | `assets/app_icon.*` propios de Audio Separator | Sí | |
| Autograpp | Servicio opt-in; solo huella SHA-256 | Sí, opt-in | El audio no se sube. |

Internet se usa para cobrar Premium, renovar la clave, y para bajar modelos la primera vez.
Si no hay red, lo que ya está en disco sigue andando. Completar instalación es el único
lugar que baja pesos UVR/RVC faltantes.
