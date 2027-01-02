import os
import gradio as gr

from uvr_runtime import (
    IS_COLAB,
    IS_ZERO_GPU,
    sound_separate,
    unlock_run_button,
)
from ui_widgets import (
    url_media_conf,
    url_button_conf,
    audio_conf,
    out_audio,
    out_file,
    stem_conf,
    main_conf,
    dereverb_conf,
    vocal_effects_conf,
    background_effects_conf,
    vocal_reverb_room_size_conf,
    vocal_reverb_damping_conf,
    vocal_reverb_wet_level_conf,
    vocal_reverb_dryness_level_conf,
    vocal_delay_seconds_conf,
    vocal_delay_mix_conf,
    vocal_compressor_threshold_db_conf,
    vocal_compressor_ratio_conf,
    vocal_compressor_attack_ms_conf,
    vocal_compressor_release_ms_conf,
    vocal_gain_db_conf,
    background_highpass_freq_conf,
    background_lowpass_freq_conf,
    background_reverb_room_size_conf,
    background_reverb_damping_conf,
    background_reverb_wet_level_conf,
    background_compressor_threshold_db_conf,
    background_compressor_ratio_conf,
    background_compressor_attack_ms_conf,
    background_compressor_release_ms_conf,
    background_gain_db_conf,
    button_conf,
    output_conf,
    show_vocal_components,
    format_conf,
)
from app_jobs import (
    IDLE_STATUS,
    DEMO_SONG,
    DEMO_STATUS,
    READY_STATUS,
    demo_song_path,
    ensure_demo_voice,
    servable_media,
    load_demo_bundle,
    install_rvc_job,
    audio_downloader,
    clip_for_clone,
    on_audio_ready,
    reset_job,
    refresh_library_ui,
    load_support_weights,
    load_voice_into_library,
    train_rvc_job,
    rvc_job,
    rename_voice_job,
    delete_voice_job,
    import_voice_url_job,
    apply_convert_preset_job,
    save_convert_preset_job,
    suggest_pitch_job,
    preview_rvc_job,
    analyze_train_dataset_job,
    apply_train_preset_job,
    test_trained_voice_job,
    remix_job,
    remux_job,
    cover_job,
    lock_download_button,
    lock_install_button,
    lock_separate_button,
    lock_convert_button,
    lock_train_button,
    lock_join_button,
    lock_clip_button,
    lock_chords_button,
    unlock_chords_button,
    unlock_train_button,
    chords_job,
    lock_lyric_button,
    lyric_job,
    preview_lyric_original_job,
    preview_lyric_new_job,
    regenerate_lyric_line_job,
    keep_lyric_line_job,
    undo_lyric_line_job,
    lyric_quick_train_job,
    lock_tts_install_button,
    install_tts_job,
    tts_status_text,
    lock_asr_install_button,
    install_asr_job,
    asr_status_text,
    transcribe_lyrics_job,
    update_version_text,
    update_detail_idle,
    lock_check_updates_button,
    check_updates_job,
    lock_apply_update_button,
    apply_update_job,
    repair_train_deps_job,
    boot_train_deps_job,
    batch_separate_job,
    license_status_markdown,
    license_badge_markdown,
    activate_license_job,
    deactivate_license_job,
    buy_premium_job,
    manage_subscription_job,
    restore_purchase_job,
    refresh_license_job,
    dismiss_welcome_job,
    refresh_license_chrome,
    probe_voicestudio_job,
    install_omni_job,
    lock_omni_install_button,
    clone_voicestudio_job,
    speak_voicestudio_job,
    voicestudio_status_text,
    save_autograpp_job,
    autograpp_file_job,
    autograpp_lyrics_job,
    _gradio_path,
    _install_status_line,
)
from song_jobs import (
    GEN_LABEL,
    INSTALL_LABEL,
    LANGUAGES as SONG_LANGUAGES,
    install_song_job,
    lock_song_button,
    lock_song_install_button,
    song_job,
)

APP_THEME = gr.themes.Soft(
    primary_hue="stone",
    secondary_hue="stone",
    neutral_hue="stone",
    radius_size=gr.themes.sizes.radius_md,
    font=["-apple-system", "BlinkMacSystemFont", "SF Pro Text", "Helvetica Neue", "sans-serif"],
).set(
    button_primary_background_fill="#1C1915",
    button_primary_background_fill_hover="#2C2822",
    button_primary_text_color="#F6F1E6",
    button_secondary_background_fill="#EFEBE3",
    button_secondary_background_fill_hover="#E4DDD0",
    button_secondary_text_color="#1C1915",
    block_background_fill="#FFFCF7",
    block_border_color="#D9D2C5",
    block_label_text_color="#1C1915",
    block_title_text_color="#1C1915",
    body_text_color="#1C1915",
    body_text_color_subdued="#4A453C",
    background_fill_primary="#F4F2EC",
    background_fill_secondary="#FFFCF7",
    border_color_primary="#D9D2C5",
    input_background_fill="#FFFFFF",
    checkbox_label_text_weight="500",
    shadow_drop="0 10px 28px rgba(28,25,21,0.06)",
)

_UI_DIR = os.path.dirname(os.path.abspath(__file__))
UI_CSS_PATH = os.path.join(_UI_DIR, "ui.css")
with open(UI_CSS_PATH, encoding="utf-8") as css_file:
    UI_CSS = css_file.read()
UI_JS_PATH = os.path.join(_UI_DIR, "ui.js")
with open(UI_JS_PATH, encoding="utf-8") as js_file:
    UI_JS = js_file.read()

BRAND_HTML = """
<div class="brand-lockup">
  <img class="brand-mark" src="/pwa/icon-192.png" width="46" height="46" alt="">
  <div class="brand-text">
    <div class="brand-name">Audio Separator</div>
    <div class="brand-lede">Separá, cambiá la voz y uní. Todo corre en esta Mac.</div>
  </div>
</div>
"""


def _convert_interactive():
    from occupancy import HOLD_TRAIN, snapshot

    occ = snapshot()
    on = not (occ is not None and occ.holder == HOLD_TRAIN)
    return gr.update(interactive=on)


def _join_ready(voice, inst):
    voice_path = _gradio_path(voice)
    inst_path = _gradio_path(inst)
    has_voice = bool(voice_path and os.path.isfile(str(voice_path)))
    has_inst = bool(inst_path and os.path.isfile(str(inst_path)))
    if has_voice and has_inst:
        text = "Listo para unir."
    elif not has_voice and not has_inst:
        text = "Falta la voz y el instrumental."
    elif not has_voice:
        text = "Falta la voz."
    else:
        text = "Falta el instrumental."
    return text, gr.update(interactive=has_voice and has_inst)


def _use_recent(path):
    import os

    from ui_status import KIND_ERROR, KIND_OK, status_update

    if not path or not os.path.isfile(str(path)):
        return gr.update(), status_update(KIND_ERROR, "Ese archivo ya no está.")
    return [path], status_update(
        KIND_OK, f"Elegido: {os.path.basename(str(path))}"
    )


def _continue_last():
    import os

    from train_run import latest_job
    from ui_status import KIND_ERROR, KIND_OK, status_update

    job = latest_job()
    if not job:
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            status_update(KIND_ERROR, "No hay un entrenamiento anterior."),
        )
    files = [path for path in job.get("files") or [] if os.path.isfile(path)]
    if not files:
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            status_update(KIND_ERROR, "El último entrenamiento no tiene archivos."),
        )
    epochs = int(job.get("epochs") or 10)
    return (
        job["exp"],
        files,
        epochs,
        status_update(KIND_OK, f"Último: {job['exp']}. Apretá Entrenar para seguir."),
    )


def _on_train(name, dataset, epochs, preset=None, already_vocal=False, progress=gr.Progress()):
    name_s = (name or "").strip()
    if isinstance(dataset, (list, tuple)):
        files = [item for item in dataset if item]
    elif dataset:
        files = [dataset]
    else:
        files = []
    unlock = unlock_train_button()
    if not name_s or not files:
        from ui_status import KIND_ERROR, status_update

        if not name_s and not files:
            text = "Poné un nombre y subí al menos un audio de la voz."
        elif not name_s:
            text = "Poné un nombre para la voz."
        else:
            text = "Subí al menos un audio de la voz a entrenar."
        rvc_upd = refresh_library_ui()
        rvc_btn = _convert_interactive()
        return (
            rvc_upd,
            status_update(KIND_ERROR, text),
            rvc_btn,
            unlock,
        )
    rvc_upd, bar, train_btn = train_rvc_job(
        name_s,
        files,
        epochs,
        False,
        None,
        progress,
        preset=preset,
        already_vocal=already_vocal,
    )
    rvc_btn = _convert_interactive()
    return rvc_upd, bar, rvc_btn, train_btn


def get_gui():
    with gr.Blocks(
        title="Audio Separator",
        fill_width=True,
        fill_height=True,
        delete_cache=(3200, 10800),
    ) as app:
        with gr.Row(elem_classes=["app-chrome"]):
            with gr.Column(scale=1, min_width=220):
                gr.HTML(BRAND_HTML, elem_classes=["app-header"])
            license_badge = gr.Markdown(
                license_badge_markdown(),
                elem_classes=["premium-badge"],
            )
        welcome = gr.Group(
            visible=True,
            elem_classes=["welcome-card"],
        )
        with welcome:
            welcome_copy = gr.Markdown(
                "### Bienvenido a Audio Separator\n\n"
                "Separá voz e instrumental en esta Mac, sin subir el audio a ningún lado.",
                elem_classes=["welcome-copy"],
            )
            with gr.Row(elem_classes=["action-row"]):
                welcome_btn = gr.Button(
                    "Empezar",
                    variant="primary",
                    elem_id="welcome-btn",
                )
        status = gr.Markdown(_install_status_line(), elem_id="job-status")
        job_toast = gr.HTML("", elem_id="job-toast")
        job_cancel_btn = gr.Button(
            "Cancelar",
            variant="secondary",
            elem_id="job-cancel-btn",
            visible=True,
        )
        import library as _lib_ui

        _lib_ui.ensure_dirs()
        ensure_demo_voice()
        _rvc_choices = _lib_ui.dropdown_choices(_lib_ui.list_rvc_voices())
        _rvc_value = _rvc_choices[0][1] if _rvc_choices else None
        try:
            from install_rvc_assets import first_install_ready as _ready

            _need_install = not _ready()
        except Exception:
            _need_install = True


        last_video = gr.State(value=None)
        with gr.Tabs(
            elem_id="main-tabs",
            selected="ajustes" if _need_install else "cancion",
        ):
            with gr.Tab("1 Canción", id="cancion"):
                with gr.Group(elem_classes=["step"]):
                    gr.Markdown("Canción", elem_classes=["panel-title"])
                    gr.Markdown(
                        "Cargá el audio o el demo para empezar.",
                        elem_classes=["hint", "panel-subtitle"],
                    )
                    with gr.Tabs(elem_id="song-source-tabs"):
                        with gr.Tab("Archivo"):
                            gr.Markdown(
                                "Arrastrá el audio o cargá el demo.",
                                elem_classes=["hint"],
                            )
                            with gr.Row(
                                elem_classes=["desk-split"], equal_height=False
                            ):
                                with gr.Column(
                                    scale=7,
                                    min_width=280,
                                    elem_classes=["desk-pane"],
                                ):
                                    aud = audio_conf()
                                with gr.Column(
                                    scale=5,
                                    min_width=260,
                                    elem_classes=["desk-pane"],
                                ):
                                    with gr.Row(
                                        elem_classes=["clip-row"],
                                        equal_height=False,
                                    ):
                                        clip_start = gr.Textbox(
                                            label="Inicio (m:ss)",
                                            placeholder="0:15",
                                            lines=1,
                                            scale=1,
                                        )
                                        clip_end = gr.Textbox(
                                            label="Fin (m:ss)",
                                            placeholder="0:25",
                                            lines=1,
                                            scale=1,
                                        )
                                        clip_btn = gr.Button(
                                            "Recortar",
                                            variant="secondary",
                                            scale=0,
                                        )
                                    with gr.Row(elem_classes=["action-row"]):
                                        demo_btn = gr.Button(
                                            "Cargar demo", variant="secondary"
                                        )
                                        open_song_btn = gr.Button(
                                            "Abrir carpeta", variant="secondary"
                                        )
                        with gr.Tab("YouTube"):
                            youtube_upsell = gr.Markdown(
                                "",
                                elem_classes=["upsell-card"],
                            )
                            with gr.Row(
                                elem_classes=["desk-split"], equal_height=False
                            ):
                                with gr.Column(
                                    scale=6,
                                    min_width=280,
                                    elem_classes=["desk-pane", "desk-controls"],
                                ):
                                    with gr.Row(
                                        elem_classes=["yt-download-row", "clip-row"],
                                        equal_height=False,
                                    ):
                                        url_media_gui = url_media_conf()
                                        url_button_gui = url_button_conf()
                                    want_video = gr.Checkbox(
                                        True,
                                        label="También bajar el video",
                                    )
                                    gr.Markdown(
                                        "El audio y el video quedan en "
                                        "`~/Downloads/Audio Separator/<canción>/`.",
                                        elem_classes=["hint"],
                                    )
                                    with gr.Row(elem_classes=["action-row"]):
                                        open_yt_folder_btn = gr.Button(
                                            "Abrir carpeta",
                                            variant="secondary",
                                        )
                                with gr.Column(
                                    scale=6,
                                    min_width=280,
                                    elem_classes=["desk-pane", "desk-results"],
                                ):
                                    yt_video = gr.Video(
                                        label="Video descargado",
                                        interactive=False,
                                        buttons=[],
                                        elem_id="yt-video",
                                        height=240,
                                    )
                                    yt_files = out_file(
                                        "Archivos de YouTube", file_count="multiple"
                                    )
                                    yt_save_hint = gr.Markdown(
                                        "Todavía no hay archivos de YouTube. "
                                        "Cuando descargues, van a "
                                        "`~/Downloads/Audio Separator/<canción>/`.",
                                        elem_classes=["hint"],
                                    )

            with gr.Tab("2 Separar", id="separar"):
                with gr.Group(elem_classes=["step"]):
                    gr.Markdown("Separar", elem_classes=["panel-title"])
                    gr.Markdown(
                        "Saca voz e instrumental. En Intel tarda minutos.",
                        elem_classes=["hint", "panel-subtitle"],
                    )
                    free_limits_hint = gr.Markdown(
                        "",
                        elem_classes=["hint", "upsell-card"],
                    )
                    with gr.Row(
                        elem_classes=["desk-split"], equal_height=False
                    ):
                        with gr.Column(
                            scale=5,
                            min_width=280,
                            elem_classes=["desk-pane", "desk-controls"],
                        ):
                            with gr.Row(elem_classes=["field-row"]):
                                stem_gui = stem_conf()
                                target_format_gui = format_conf()
                            with gr.Accordion("Opciones avanzadas", open=False):
                                with gr.Row():
                                    main_gui = main_conf()
                                    dereverb_gui = dereverb_conf()
                                with gr.Row():
                                    vocal_effects_gui = vocal_effects_conf()
                                    background_effects_gui = (
                                        background_effects_conf()
                                    )
                                with gr.Accordion(
                                    "Efectos de voz", open=False, visible=False
                                ) as vocal_acc:
                                    with gr.Row():
                                        vocal_reverb_room_size_gui = (
                                            vocal_reverb_room_size_conf()
                                        )
                                        vocal_reverb_damping_gui = (
                                            vocal_reverb_damping_conf()
                                        )
                                    with gr.Row():
                                        vocal_reverb_dryness_gui = (
                                            vocal_reverb_dryness_level_conf()
                                        )
                                        vocal_reverb_wet_level_gui = (
                                            vocal_reverb_wet_level_conf()
                                        )
                                    with gr.Row():
                                        vocal_delay_seconds_gui = (
                                            vocal_delay_seconds_conf()
                                        )
                                        vocal_delay_mix_gui = (
                                            vocal_delay_mix_conf()
                                        )
                                    with gr.Row():
                                        vocal_gain_db_gui = vocal_gain_db_conf()
                                    with gr.Row():
                                        vocal_compressor_threshold_db_gui = (
                                            vocal_compressor_threshold_db_conf()
                                        )
                                        vocal_compressor_ratio_gui = (
                                            vocal_compressor_ratio_conf()
                                        )
                                    with gr.Row():
                                        vocal_compressor_attack_ms_gui = (
                                            vocal_compressor_attack_ms_conf()
                                        )
                                        vocal_compressor_release_ms_gui = (
                                            vocal_compressor_release_ms_conf()
                                        )
                                with gr.Accordion(
                                    "Efectos de instrumental",
                                    open=False,
                                    visible=False,
                                ) as background_acc:
                                    with gr.Row():
                                        background_highpass_freq_gui = (
                                            background_highpass_freq_conf()
                                        )
                                        background_lowpass_freq_gui = (
                                            background_lowpass_freq_conf()
                                        )
                                    with gr.Row():
                                        background_reverb_room_size_gui = (
                                            background_reverb_room_size_conf()
                                        )
                                        background_reverb_damping_gui = (
                                            background_reverb_damping_conf()
                                        )
                                    with gr.Row():
                                        background_reverb_wet_level_gui = (
                                            background_reverb_wet_level_conf()
                                        )
                                        background_gain_db_gui = (
                                            background_gain_db_conf()
                                        )
                                    with gr.Row():
                                        background_compressor_threshold_db_gui = (
                                            background_compressor_threshold_db_conf()
                                        )
                                        background_compressor_ratio_gui = (
                                            background_compressor_ratio_conf()
                                        )
                                    with gr.Row():
                                        background_compressor_attack_ms_gui = (
                                            background_compressor_attack_ms_conf()
                                        )
                                        background_compressor_release_ms_gui = (
                                            background_compressor_release_ms_conf()
                                        )
                            with gr.Row(elem_classes=["action-row"]):
                                button_base = button_conf()
                                cancel_btn = gr.Button(
                                    "Cancelar", variant="secondary"
                                )
                                nueva_btn = gr.Button(
                                    "Nueva canción", variant="secondary"
                                )
                        with gr.Column(
                            scale=6,
                            min_width=280,
                            elem_classes=["desk-pane", "desk-results"],
                        ):
                            with gr.Row(elem_classes=["field-row"]):
                                vocal_out = out_audio("Voz")
                                background_out = out_audio("Instrumental")
                            output_base = output_conf()
                            gr.Markdown(
                                "Salida en `~/Downloads/Audio Separator/<canción>/`. "
                                "Usá **Abrir carpeta**.",
                                elem_classes=["hint"],
                            )
                            with gr.Row(elem_classes=["action-row"]):
                                open_folder_btn = gr.Button(
                                    "Abrir carpeta", variant="secondary"
                                )
                    with gr.Accordion("Varias canciones (Premium)", open=False):
                        batch_upsell = gr.Markdown(
                            "",
                            elem_classes=["upsell-card"],
                        )
                        batch_files = gr.File(
                            label="Elegir canciones",
                            file_count="multiple",
                            file_types=[
                                ".wav",
                                ".mp3",
                                ".flac",
                                ".m4a",
                                ".mp4",
                            ],
                        )
                        with gr.Row(elem_classes=["action-row"]):
                            batch_btn = gr.Button(
                                "Separar lote",
                                variant="secondary",
                                elem_id="batch-btn",
                            )
                        batch_out = out_file(
                            "Archivos del lote", file_count="multiple"
                        )

            with gr.Tab("3 Convertir", id="convertir"):
                with gr.Group(elem_classes=["step"]):
                    gr.Markdown("Convertir", elem_classes=["panel-title"])
                    convert_upsell = gr.Markdown(
                        "",
                        elem_classes=["upsell-card"],
                    )
                    gr.Markdown(
                        "La voz separada entra sola. El modelo solo cambia el timbre.",
                        elem_classes=["hint", "panel-subtitle"],
                    )
                    with gr.Row(
                        elem_classes=["desk-split"], equal_height=False
                    ):
                        with gr.Column(
                            scale=6,
                            min_width=280,
                            elem_classes=["desk-pane", "desk-controls"],
                        ):
                            rvc_in = gr.Audio(
                                label="Audio a convertir",
                                type="filepath",
                                sources=["upload"],
                                buttons=[],
                            )
                            with gr.Row(
                                elem_classes=["field-row"], equal_height=False
                            ):
                                rvc_pick = gr.Dropdown(
                                    label="Modelo",
                                    choices=_rvc_choices,
                                    value=_rvc_value,
                                    info="Elegí una voz existente o cargá un .pth abajo.",
                                    elem_classes=["model-search"],
                                    filterable=True,
                                    scale=4,
                                )
                                refresh_lib_btn = gr.Button(
                                    "↻ Actualizar",
                                    variant="secondary",
                                    scale=1,
                                )
                            rvc_preset = gr.Radio(
                                choices=["Natural", "Fiel", "Creativo"],
                                value="Fiel",
                                label="Preset",
                            )
                            rvc_pitch = gr.Slider(
                                -12,
                                12,
                                value=0,
                                step=1,
                                label="Tono (semitonos)",
                            )
                            rvc_auto_pitch = gr.Checkbox(
                                False,
                                label="Sugerir tono según el modelo",
                            )
                            with gr.Accordion("Ajustes de conversión", open=False):
                                rvc_f0 = gr.Dropdown(
                                    choices=["hybrid", "rmvpe", "fcpe"],
                                    value="hybrid",
                                    label="Extractor de tono (F0)",
                                    info="hybrid mezcla RMVPE y FCPE. Los dos corren en CPU.",
                                )
                                rvc_index_rate = gr.Slider(
                                    0.0,
                                    1.0,
                                    value=0.75,
                                    step=0.05,
                                    label="Índice (index_rate)",
                                    info="Más alto: más parecido al modelo. Sin .index no se usa.",
                                )
                                rvc_protect = gr.Slider(
                                    0.0,
                                    0.5,
                                    value=0.33,
                                    step=0.01,
                                    label="Protección (protect)",
                                    info="Protege consonantes y respiraciones.",
                                )
                                rvc_rms = gr.Slider(
                                    0.0,
                                    1.0,
                                    value=0.25,
                                    step=0.05,
                                    label="Mezcla de volumen (rms_mix_rate)",
                                    info="0 = volumen del modelo. 1 = volumen de la voz original.",
                                )
                                rvc_formant = gr.Slider(
                                    -4,
                                    4,
                                    value=0,
                                    step=0.5,
                                    label="Formante (semitonos)",
                                )
                                rvc_post = gr.Checkbox(
                                    True,
                                    label="Pulir salida (de-ess, compresión, aire, volumen)",
                                )
                            with gr.Row(elem_classes=["action-row"]):
                                rvc_preview_btn = gr.Button(
                                    "Probar 8 segundos",
                                    variant="secondary",
                                )
                                rvc_btn = gr.Button(
                                    "Convertir voz",
                                    variant="primary",
                                    elem_id="rvc-btn",
                                )
                                rvc_cancel_btn = gr.Button(
                                    "Cancelar", variant="secondary"
                                )
                            with gr.Accordion(
                                "Cargar modelo (.pth / .index / .zip)",
                                open=(not bool(_rvc_choices)),
                            ):
                                with gr.Row():
                                    rvc_model = gr.File(
                                        label="Modelo .pth o zip",
                                        file_types=[".pth", ".pt", ".zip"],
                                    )
                                    rvc_index = gr.File(
                                        label="Índice .index (opcional)",
                                        file_types=[".index"],
                                    )
                                rvc_url = gr.Textbox(
                                    label="O pegá una URL (.pth / .index / .zip)",
                                    lines=1,
                                )
                                with gr.Row(elem_classes=["action-row"]):
                                    load_rvc_btn = gr.Button(
                                        "Cargar en biblioteca",
                                        variant="secondary",
                                    )
                                    load_rvc_url_btn = gr.Button(
                                        "Importar URL",
                                        variant="secondary",
                                    )
                                with gr.Row():
                                    rvc_rename = gr.Textbox(
                                        label="Nuevo nombre", lines=1
                                    )
                                    rename_rvc_btn = gr.Button(
                                        "Renombrar", variant="secondary"
                                    )
                                    delete_rvc_btn = gr.Button(
                                        "Borrar voz", variant="secondary"
                                    )
                                save_preset_btn = gr.Button(
                                    "Guardar preset de este modelo",
                                    variant="secondary",
                                )
                        with gr.Column(
                            scale=5,
                            min_width=280,
                            elem_classes=["desk-pane", "desk-results"],
                        ):
                            rvc_preview_src = out_audio("Original (8 s)")
                            rvc_audio = out_audio("Voz convertida")
                            with gr.Row(elem_classes=["action-row"]):
                                open_rvc_btn = gr.Button(
                                    "Abrir carpeta", variant="secondary"
                                )
                            with gr.Accordion("Si no trajo la voz", open=False):
                                use_sep_btn = gr.Button(
                                    "Usar voz separada", variant="secondary"
                                )
                                rvc_same = gr.Checkbox(
                                    False,
                                    label="Este archivo está en Entrenar",
                                )

            with gr.Tab("4 Unir", id="unir"):
                with gr.Group(elem_classes=["step"]):
                    gr.Markdown("Unir", elem_classes=["panel-title"])
                    gr.Markdown(
                        "Juntá la voz con el instrumental y abrí la carpeta.",
                        elem_classes=["hint", "panel-subtitle"],
                    )
                    with gr.Row(
                        elem_classes=["desk-split"], equal_height=False
                    ):
                        with gr.Column(
                            scale=6,
                            min_width=280,
                            elem_classes=["desk-pane", "desk-controls"],
                        ):
                            with gr.Row(elem_classes=["field-row"]):
                                remix_voice = gr.Audio(
                                    label="Voz",
                                    type="filepath",
                                    sources=["upload"],
                                    buttons=[],
                                )
                                remix_inst = gr.Audio(
                                    label="Instrumental",
                                    type="filepath",
                                    sources=["upload"],
                                    buttons=[],
                                )
                            join_ready = gr.Markdown(
                                "Falta la voz y el instrumental.",
                                elem_classes=["hint"],
                            )
                            with gr.Row(elem_classes=["field-row"]):
                                remix_delay = gr.Slider(
                                    -2000,
                                    2000,
                                    value=0,
                                    step=10,
                                    label="Retraso de la voz (ms)",
                                )
                                remix_match = gr.Checkbox(
                                    False,
                                    label="Igualar duración al instrumental",
                                )
                            with gr.Row(elem_classes=["field-row"]):
                                remix_voice_db = gr.Slider(
                                    -20,
                                    12,
                                    value=0,
                                    step=1,
                                    label="Volumen voz (dB)",
                                )
                                remix_inst_db = gr.Slider(
                                    -20,
                                    12,
                                    value=0,
                                    step=1,
                                    label="Volumen instrumental (dB)",
                                )
                            with gr.Row(elem_classes=["action-row"]):
                                remix_btn = gr.Button(
                                    "Unir",
                                    variant="primary",
                                    elem_id="join-btn",
                                    interactive=False,
                                )
                        with gr.Column(
                            scale=5,
                            min_width=280,
                            elem_classes=["desk-pane", "desk-results"],
                        ):
                            remix_audio = out_audio("Unión")
                            remix_file = out_file("Archivo unido")
                            with gr.Row(elem_classes=["action-row"]):
                                open_join_btn = gr.Button(
                                    "Abrir carpeta", variant="secondary"
                                )
                            with gr.Accordion("Video y portada", open=False):
                                with gr.Row(elem_classes=["field-row"]):
                                    remux_video_in = gr.File(
                                        label="Video o imagen",
                                        file_types=[
                                            ".mp4",
                                            ".mov",
                                            ".mkv",
                                            ".webm",
                                            ".avi",
                                            ".jpg",
                                            ".jpeg",
                                            ".png",
                                            ".webp",
                                            ".gif",
                                            ".bmp",
                                        ],
                                    )
                                    remux_audio_in = gr.Audio(
                                        label="Audio nuevo",
                                        type="filepath",
                                        sources=["upload"],
                                        buttons=[],
                                    )
                                with gr.Row(elem_classes=["action-row"]):
                                    remux_btn = gr.Button(
                                        "Pegar audio al video o a la imagen",
                                        variant="secondary",
                                    )
                                remux_file = out_file("MP4 unido")
                                with gr.Row(elem_classes=["field-row"]):
                                    cover_title = gr.Textbox(
                                        label="Título",
                                        placeholder="Nombre del tema",
                                        lines=1,
                                    )
                                    cover_artist = gr.Textbox(
                                        label="Artista",
                                        placeholder="Opcional",
                                        lines=1,
                                    )
                                with gr.Row(elem_classes=["action-row"]):
                                    cover_btn = gr.Button(
                                        "Portada local", variant="secondary"
                                    )
                                    cover_ai_btn = gr.Button(
                                        "Portada artística", variant="secondary"
                                    )
                                cover_preview = gr.Image(
                                    label="Portada",
                                    type="filepath",
                                    buttons=[],
                                )
                                with gr.Row(elem_classes=["action-row"]):
                                    open_remux_btn = gr.Button(
                                        "Abrir carpeta", variant="secondary"
                                    )

            with gr.Tab("Cambiar letra", id="letra"):
                with gr.Group(elem_classes=["step"]):
                    gr.Markdown("Cambiar letra", elem_classes=["panel-title"])
                    lyric_upsell = gr.Markdown(
                        "",
                        elem_classes=["upsell-card"],
                    )
                    gr.Markdown(
                        "La frase editada se canta sobre la melodía y el ritmo originales. "
                        "Las líneas que no cambian conservan la voz original.",
                        elem_classes=["hint", "panel-subtitle"],
                    )
                    lyric_tts_status = gr.Markdown(
                        tts_status_text(),
                        elem_classes=["hint"],
                    )
                    with gr.Row(
                        elem_classes=["desk-split"], equal_height=False
                    ):
                        with gr.Column(
                            scale=5,
                            min_width=280,
                            elem_classes=["desk-pane", "desk-controls"],
                        ):
                            lyric_song = gr.Audio(
                                label="Canción o instrumental",
                                type="filepath",
                                sources=["upload"],
                                buttons=[],
                            )
                            with gr.Row(elem_classes=["field-row"]):
                                lyric_vocal = gr.Audio(
                                    label="Voz separada (opcional)",
                                    type="filepath",
                                    sources=["upload"],
                                    buttons=[],
                                )
                                lyric_inst = gr.Audio(
                                    label="Instrumental (opcional)",
                                    type="filepath",
                                    sources=["upload"],
                                    buttons=[],
                                )
                            lyric_mode = gr.Radio(
                                choices=[
                                    "Clonar desde referencia (zero-shot)",
                                    "VoiceStudio (OmniVoice)",
                                    "Voz RVC de biblioteca",
                                ],
                                value="Clonar desde referencia (zero-shot)",
                                label="Modo de voz",
                            )
                            lyric_ref = gr.Audio(
                                label="Audio de referencia (si no, usa la voz separada)",
                                type="filepath",
                                sources=["upload"],
                                buttons=[],
                            )
                            lyric_rvc = gr.Dropdown(
                                label="Modelo RVC (.pth)",
                                choices=_rvc_choices,
                                value=_rvc_value,
                                filterable=True,
                                elem_classes=["model-search"],
                            )
                            lyric_quick_train_btn = gr.Button(
                                "Entrenar voz de esta canción",
                                variant="secondary",
                            )
                            gr.Markdown(
                                "Si no tenés un modelo RVC de este cantante, entrená uno rápido "
                                "con la voz separada. En Intel tarda; después elegí modo RVC.",
                                elem_classes=["hint"],
                            )
                        with gr.Column(
                            scale=6,
                            min_width=280,
                            elem_classes=["desk-pane", "desk-results"],
                        ):
                            lyric_original = gr.Textbox(
                                label="Letra original",
                                lines=12,
                                interactive=False,
                                placeholder="La letra original aparece acá, una frase por línea.",
                                elem_classes=["lyric-text"],
                            )
                            lyric_text = gr.Textbox(
                                label="Nueva letra",
                                lines=12,
                                placeholder="Se completa con la letra original. Editá solo lo que quieras cambiar.",
                                elem_classes=["lyric-text"],
                            )
                            with gr.Row(elem_classes=["action-row"]):
                                lyric_retranscribe_btn = gr.Button(
                                    "Volver a transcribir",
                                    variant="secondary",
                                    elem_id="lyric-retranscribe-btn",
                                )
                            with gr.Row(elem_classes=["field-row"]):
                                lyric_lang = gr.Dropdown(
                                    choices=["es", "en", "pt", "fr", "it"],
                                    value="es",
                                    label="Idioma",
                                )
                                lyric_pitch = gr.Slider(
                                    -12,
                                    12,
                                    value=0,
                                    step=1,
                                    label="Tono (semitonos)",
                                )
                            with gr.Row(elem_classes=["action-row"]):
                                lyric_btn = gr.Button(
                                    "Cambiar letra",
                                    variant="primary",
                                    elem_id="lyric-btn",
                                )
                                lyric_cancel_btn = gr.Button(
                                    "Cancelar", variant="secondary"
                                )
                            with gr.Accordion("Ajustes de mezcla", open=False):
                                lyric_melody = gr.Slider(
                                    0.0,
                                    1.0,
                                    value=0.75,
                                    step=0.05,
                                    label="Fuerza de melodía original",
                                )
                                with gr.Row(elem_classes=["field-row"]):
                                    lyric_voice_db = gr.Slider(
                                        -20,
                                        12,
                                        value=0,
                                        step=1,
                                        label="Volumen voz (dB)",
                                    )
                                    lyric_inst_db = gr.Slider(
                                        -20,
                                        12,
                                        value=0,
                                        step=1,
                                        label="Volumen base (dB)",
                                    )
                                    lyric_fmt = gr.Radio(
                                        choices=["wav", "mp3"],
                                        value="wav",
                                        label="Formato",
                                    )
                            with gr.Row(elem_classes=["field-row"]):
                                lyric_voice_out = out_audio("Voz nueva")
                                lyric_final_out = out_audio("Canción final")
                            lyric_file = out_file("Archivo descargable")
                            with gr.Accordion("Frase por frase", open=False):
                                lyric_line = gr.Number(
                                    value=1,
                                    precision=0,
                                    label="Número de frase",
                                )
                                with gr.Row(elem_classes=["field-row"]):
                                    lyric_preview_orig = out_audio("Original")
                                    lyric_preview_new = out_audio("Nueva")
                                with gr.Row(elem_classes=["action-row"]):
                                    lyric_ab_orig_btn = gr.Button(
                                        "Escuchar original", variant="secondary"
                                    )
                                    lyric_ab_new_btn = gr.Button(
                                        "Escuchar nueva", variant="secondary"
                                    )
                                with gr.Row(elem_classes=["action-row"]):
                                    lyric_regen_btn = gr.Button(
                                        "Regenerar esta frase", variant="secondary"
                                    )
                                    lyric_keep_btn = gr.Button(
                                        "Dejar original", variant="secondary"
                                    )
                                    lyric_undo_btn = gr.Button(
                                        "Deshacer frase", variant="secondary"
                                    )
                            with gr.Row(elem_classes=["action-row"]):
                                open_lyric_btn = gr.Button(
                                    "Abrir carpeta", variant="secondary"
                                )
                                lyric_autograpp_btn = gr.Button(
                                    "Registrar autoría en Autograpp",
                                    variant="secondary",
                                )

            with gr.Tab("Generar canción", id="generar"):
                with gr.Group(elem_classes=["step"]):
                    gr.Markdown("Generar canción", elem_classes=["panel-title"])
                    song_upsell = gr.Markdown(
                        "",
                        elem_classes=["upsell-card"],
                    )
                    gr.Markdown(
                        "Crea una canción nueva a partir de una descripción, "
                        "en este Mac, con ACE-Step 1.5 en CPU. Tarda varios "
                        "minutos y usa mucha memoria (16 GB recomendados). "
                        "La primera vez pulsá Instalar generador en "
                        "Ajustes → Instalación. Después genera sin internet.",
                        elem_classes=["hint", "panel-subtitle"],
                    )
                    with gr.Row(
                        elem_classes=["desk-split"], equal_height=False
                    ):
                        with gr.Column(
                            scale=6,
                            min_width=280,
                            elem_classes=["desk-pane", "desk-controls"],
                        ):
                            song_caption = gr.Textbox(
                                label="Descripción (estilo, instrumentos, voz, ánimo)",
                                placeholder="rock alternativo, guitarras, voz femenina, enérgico",
                                lines=2,
                                max_lines=4,
                            )
                            song_lyrics = gr.Textbox(
                                label="Letra (opcional)",
                                placeholder="[verse]\n...\n[chorus]\n...",
                                lines=6,
                                max_lines=16,
                            )
                            with gr.Row(elem_classes=["field-row"]):
                                song_instrumental = gr.Checkbox(
                                    label="Instrumental (sin voz)", value=False
                                )
                                song_duration = gr.Slider(
                                    10,
                                    120,
                                    value=30,
                                    step=5,
                                    label="Duración (segundos)",
                                )
                            with gr.Accordion("Opciones avanzadas", open=False):
                                with gr.Row(elem_classes=["field-row"]):
                                    song_bpm = gr.Number(
                                        label="BPM (0 = automático)",
                                        value=0,
                                        precision=0,
                                    )
                                    song_seed = gr.Number(
                                        label="Semilla (-1 = al azar)",
                                        value=-1,
                                        precision=0,
                                    )
                                    song_language = gr.Dropdown(
                                        label="Idioma de la voz",
                                        choices=SONG_LANGUAGES,
                                        value="unknown",
                                    )
                            song_btn = gr.Button(
                                GEN_LABEL,
                                variant="primary",
                                elem_id="song-btn",
                            )
                        with gr.Column(
                            scale=6,
                            min_width=280,
                            elem_classes=["desk-pane", "desk-results"],
                        ):
                            song_audio = out_audio("Canción")
                            song_file = out_file("Canción en Descargas")
                            with gr.Row(elem_classes=["action-row"]):
                                open_gen_btn = gr.Button(
                                    "Abrir carpeta", variant="secondary"
                                )
                                song_autograpp_btn = gr.Button(
                                    "Registrar autoría en Autograpp",
                                    variant="secondary",
                                )

            with gr.Tab("Acordes", id="acordes"):
                with gr.Group(elem_classes=["step"]):
                    gr.Markdown("Acordes", elem_classes=["panel-title"])
                    gr.Markdown(
                        "Estimación local: no es la tablatura de la grabación.",
                        elem_classes=["hint", "panel-subtitle"],
                    )
                    with gr.Row(elem_classes=["action-row"]):
                        chords_btn = gr.Button(
                            "Estimar acordes",
                            variant="primary",
                            elem_id="chords-btn",
                            interactive=False,
                        )
                    chords_out = gr.Textbox(
                        label="Acordes y tablatura",
                        placeholder="Los acordes y la tablatura aparecen acá después de estimar.",
                        interactive=False,
                        lines=22,
                        max_lines=36,
                        elem_id="chords-out",
                    )
                    chords_file = out_file("Texto en Descargas")
                    with gr.Row(elem_classes=["action-row"]):
                        open_chords_btn = gr.Button(
                            "Abrir carpeta", variant="secondary"
                        )

            with gr.Tab("Entrenar", id="entrenar") as entrenar_tab:
                with gr.Group(elem_classes=["step"]):
                    gr.Markdown("Entrenar", elem_classes=["panel-title"])
                    train_upsell = gr.Markdown(
                        "",
                        elem_classes=["upsell-card"],
                    )
                    gr.Markdown(
                        "El entrenamiento es en este Mac. Calidad usa 30 epochs. "
                        "En una CPU Intel cada epoch puede tardar unos 30 minutos "
                        "con unos 3–4 minutos de voz.",
                        elem_classes=["hint", "panel-subtitle"],
                    )
                    gr.Markdown(
                        "Separá solo la voz, sin quitar reverb. "
                        "Cerrar la ventana no corta el entrenamiento. "
                        "No lo compartas si la voz no es tuya.",
                        elem_classes=["hint"],
                    )
                    with gr.Row(
                        elem_classes=["desk-split"], equal_height=False
                    ):
                        with gr.Column(
                            scale=6,
                            min_width=280,
                            elem_classes=["desk-pane", "desk-controls"],
                        ):
                            train_name = gr.Textbox(
                                label="Nombre", placeholder="mi_voz", lines=1
                            )
                            _recent_choices = _lib_ui.recent_media()
                            train_recent = gr.Dropdown(
                                label="Últimos en esta Mac",
                                choices=_recent_choices,
                                value=_recent_choices[0][1]
                                if _recent_choices
                                else None,
                            )
                            with gr.Row(elem_classes=["action-row"]):
                                use_recent_btn = gr.Button(
                                    "Elegir este", variant="secondary"
                                )
                                use_vocal_btn = gr.Button(
                                    "Usar voz separada", variant="secondary"
                                )
                                continue_btn = gr.Button(
                                    "Continuar el último", variant="secondary"
                                )
                            train_preset = gr.Radio(
                                choices=["Rápido", "Calidad", "Máxima"],
                                value="Calidad",
                                label="Preset de entrenamiento",
                                info="Rápido 12 epochs · Calidad 30 · Máxima 60 (48 kHz si están los pesos).",
                            )
                            train_epochs = gr.Slider(
                                5,
                                80,
                                value=30,
                                step=1,
                                label="Epochs (CPU Intel)",
                            )
                            train_already_vocal = gr.Checkbox(
                                label="Ya es voz sola",
                                value=False,
                                info="Marcá esto si el archivo ya es una voz aislada. Así no se vuelve a separar.",
                            )
                            repair_btn = gr.Button(
                                "Reparar",
                                variant="secondary",
                                visible=False,
                                elem_id="repair-btn",
                            )
                            deps_banner = gr.Markdown(
                                "",
                                elem_id="deps-banner",
                                elem_classes=["hint"],
                            )
                            train_report = gr.Markdown(
                                "Subí audios para ver minutos útiles.",
                                elem_classes=["hint"],
                            )
                            with gr.Row(elem_classes=["action-row"]):
                                train_btn = gr.Button(
                                    "Entrenar",
                                    variant="primary",
                                    elem_id="train-btn",
                                )
                                train_test_btn = gr.Button(
                                    "Probar voz entrenada",
                                    variant="secondary",
                                )
                                train_cancel_btn = gr.Button(
                                    "Cancelar", variant="secondary"
                                )
                        with gr.Column(
                            scale=5,
                            min_width=280,
                            elem_classes=["desk-pane", "desk-results"],
                        ):
                            train_dataset = gr.File(
                                label="Elegir archivo",
                                file_count="multiple",
                                file_types=[
                                    ".wav",
                                    ".mp3",
                                    ".flac",
                                    ".m4a",
                                    ".mp4",
                                    ".mov",
                                    ".mkv",
                                    ".webm",
                                    ".avi",
                                ],
                            )

            with gr.Tab("Ajustes", id="ajustes"):
                with gr.Tabs(elem_id="settings-tabs"):
                    with gr.Tab("Licencia", id="licencia"):
                        with gr.Group(elem_classes=["step"]):
                            gr.Markdown("Licencia", elem_classes=["panel-title"])
                            license_status = gr.Markdown(
                                license_status_markdown(),
                                elem_id="license-status",
                            )
                            gr.Markdown(
                                "La clave se valida en esta Mac, sin internet. "
                                "Si hay red, Premium se renueva sola. "
                                "Guardala: las actualizaciones no la borran.",
                                elem_classes=["hint"],
                            )
                            license_key = gr.Textbox(
                                label="Clave Premium",
                                placeholder="AS1.…",
                                lines=2,
                            )
                            restore_email = gr.Textbox(
                                label="Email de la compra",
                                placeholder="tu@email.com",
                                lines=1,
                            )
                            with gr.Row(elem_classes=["action-row"]):
                                activate_btn = gr.Button(
                                    "Activar licencia",
                                    variant="primary",
                                    elem_id="activate-license-btn",
                                )
                                deactivate_btn = gr.Button(
                                    "Desactivar",
                                    variant="secondary",
                                )
                                buy_btn = gr.Button(
                                    "Comprar Premium",
                                    variant="secondary",
                                    elem_id="buy-premium-btn",
                                )
                            with gr.Row(elem_classes=["action-row"]):
                                manage_btn = gr.Button(
                                    "Gestionar suscripción",
                                    variant="secondary",
                                    elem_id="manage-subscription-btn",
                                )
                                restore_btn = gr.Button(
                                    "Restaurar compra",
                                    variant="secondary",
                                    elem_id="restore-purchase-btn",
                                )
                                refresh_btn = gr.Button(
                                    "Actualizar licencia",
                                    variant="secondary",
                                    elem_id="refresh-license-btn",
                                )
                    with gr.Tab("Acerca de", id="acerca"):
                        with gr.Group(elem_classes=["step"]):
                            about_copy = gr.Markdown(
                                "",
                                elem_id="about-copy",
                            )
                    with gr.Tab("Instalación"):
                        with gr.Group(elem_classes=["step"]):
                            gr.Markdown("Instalación", elem_classes=["panel-title"])
                            with gr.Row(
                                elem_classes=["desk-split"], equal_height=False
                            ):
                                with gr.Column(
                                    scale=1,
                                    min_width=280,
                                    elem_classes=["desk-pane"],
                                ):
                                    gr.Markdown(
                                        "Una vez: modelos UVR (ONNX) y pesos RVC. "
                                        "Solo baja lo que falte; si ya están en disco, no toca.",
                                        elem_classes=["hint"],
                                    )
                                    with gr.Row(elem_classes=["action-row"]):
                                        install_btn = gr.Button(
                                            "Completar instalación",
                                            variant="primary"
                                            if _need_install
                                            else "secondary",
                                            elem_id="install-btn",
                                        )
                                        install_repair_btn = gr.Button(
                                            "Reparar",
                                            variant="secondary",
                                            elem_id="install-repair-btn",
                                        )
                                    install_log = gr.Textbox(
                                        label="Registro de instalación",
                                        interactive=False,
                                        lines=6,
                                        max_lines=10,
                                        placeholder="Acá se ve qué está bajando.",
                                    )
                                with gr.Column(
                                    scale=1,
                                    min_width=280,
                                    elem_classes=["desk-pane"],
                                ):
                                    tts_install_status = gr.Markdown(
                                        tts_status_text(),
                                        elem_classes=["hint"],
                                    )
                                    gr.Markdown(
                                        "Chatterbox (MIT) es el TTS de Premium. "
                                        "Piper es_AR daniela **no está habilitada para uso comercial** "
                                        "(cadena Lessac): queda como respaldo de solo uso personal.",
                                        elem_classes=["hint"],
                                    )
                                    with gr.Row(elem_classes=["action-row"]):
                                        tts_install_btn = gr.Button(
                                            "Instalar voces TTS",
                                            variant="secondary",
                                            elem_id="tts-install-btn",
                                        )
                                    tts_install_log = gr.Textbox(
                                        label="Registro TTS",
                                        interactive=False,
                                        lines=6,
                                        max_lines=10,
                                    )
                                    asr_install_status = gr.Markdown(
                                        asr_status_text(),
                                        elem_classes=["hint"],
                                    )
                                    with gr.Row(elem_classes=["action-row"]):
                                        asr_install_btn = gr.Button(
                                            "Instalar transcriptor",
                                            variant="secondary",
                                            elem_id="asr-install-btn",
                                        )
                                    asr_install_log = gr.Textbox(
                                        label="Registro del transcriptor",
                                        interactive=False,
                                        lines=4,
                                        max_lines=8,
                                    )
                                    gr.Markdown(
                                        "Generador de canciones",
                                        elem_classes=["panel-title"],
                                    )
                                    gr.Markdown(
                                        "Una vez, con internet: motor ACE-Step 1.5 y sus modelos "
                                        "(varios GB). Después Generar canción funciona sin internet.",
                                        elem_classes=["hint"],
                                    )
                                    with gr.Row(elem_classes=["action-row"]):
                                        song_install_btn = gr.Button(
                                            INSTALL_LABEL,
                                            variant="secondary",
                                            elem_id="song-install-btn",
                                        )
                                    song_install_log = gr.Textbox(
                                        label="Registro del generador",
                                        interactive=False,
                                        lines=3,
                                        max_lines=6,
                                    )
                                    gr.Markdown(
                                        "Motor VoiceStudio",
                                        elem_classes=["panel-title"],
                                    )
                                    omni_install_status = gr.Markdown(
                                        "",
                                        elem_classes=["hint"],
                                    )
                                    gr.Markdown(
                                        "Una vez, con internet: motor OmniVoice y sus pesos "
                                        "(unos 2–3 GB). Después Clonar voz y Cambiar letra "
                                        "con VoiceStudio funcionan sin internet. Solo uso personal.",
                                        elem_classes=["hint"],
                                    )
                                    with gr.Row(elem_classes=["action-row"]):
                                        omni_install_btn = gr.Button(
                                            "Instalar motor VoiceStudio",
                                            variant="secondary",
                                            elem_id="omni-install-btn",
                                        )
                                    omni_install_log = gr.Textbox(
                                        label="Registro de VoiceStudio",
                                        interactive=False,
                                        lines=3,
                                        max_lines=6,
                                    )
                    with gr.Tab("VoiceStudio"):
                        with gr.Group(elem_classes=["step"]):
                            gr.Markdown("VoiceStudio", elem_classes=["panel-title"])
                            voicestudio_status = gr.Markdown(
                                "",
                                elem_id="voicestudio-status",
                            )
                            gr.Markdown(
                                "Motor local OmniVoice, **solo uso personal** (pesos CC-BY-NC). "
                                "La primera vez pulsá Instalar motor VoiceStudio en "
                                "Ajustes → Instalación. Después clona y habla sin internet.",
                                elem_classes=["hint"],
                            )
                            voicestudio_ref = gr.Audio(
                                label="Audio de referencia para clonar",
                                type="filepath",
                                sources=["upload"],
                                buttons=[],
                            )
                            voicestudio_text = gr.Textbox(
                                label="Texto a decir o cantar",
                                lines=3,
                                placeholder="Escribí lo que tiene que decir la voz clonada.",
                            )
                            voicestudio_instruct = gr.Textbox(
                                label="Diseño de voz (opcional, sin referencia)",
                                lines=1,
                                placeholder="female, low pitch",
                            )
                            voicestudio_audio = gr.Audio(
                                label="Resultado",
                                type="filepath",
                                buttons=[],
                            )
                            with gr.Row(elem_classes=["action-row"]):
                                voicestudio_clone_btn = gr.Button(
                                    "Clonar voz",
                                    variant="primary",
                                    elem_id="voicestudio-clone-btn",
                                )
                                voicestudio_speak_btn = gr.Button(
                                    "Hablar",
                                    variant="secondary",
                                )
                                voicestudio_probe_btn = gr.Button(
                                    "Probar motor",
                                    variant="secondary",
                                )
                    with gr.Tab("Autograpp"):
                        with gr.Group(elem_classes=["step"]):
                            gr.Markdown("Autograpp", elem_classes=["panel-title"])
                            gr.Markdown(
                                "Opcional y Premium. Calcula la huella SHA-256 en esta Mac "
                                "y manda solo el hash y metadatos. El archivo no se sube. "
                                "El sello se firma en autogr.app. La clave agr_… se guarda local.",
                                elem_classes=["hint"],
                            )
                            autograpp_key = gr.Textbox(
                                label="Clave Autograpp",
                                placeholder="agr_…",
                                type="password",
                                lines=1,
                            )
                            with gr.Row(elem_classes=["action-row"]):
                                autograpp_save_btn = gr.Button(
                                    "Guardar Autograpp",
                                    variant="secondary",
                                )
                    with gr.Tab("Biblioteca"):
                        with gr.Group(elem_classes=["step"]):
                            gr.Markdown("Biblioteca de soporte", elem_classes=["panel-title"])
                            gr.Markdown(
                                "Pesos base de RVC (hubert y rmvpe se instalan en Instalación). "
                                "Los modelos de voz (.pth) se cargan directamente en Convertir.",
                                elem_classes=["hint"],
                            )
                            with gr.Row(elem_classes=["field-row"]):
                                rvc_hubert = gr.File(
                                    label="hubert (.pt o carpeta zip)",
                                    file_types=[".pt", ".pth"],
                                )
                                rvc_rmvpe = gr.File(
                                    label="rmvpe.pt", file_types=[".pt", ".pth"]
                                )
                            with gr.Row(elem_classes=["field-row"]):
                                rvc_g = gr.File(
                                    label="f0G40k.pth", file_types=[".pth", ".pt"]
                                )
                                rvc_d = gr.File(
                                    label="f0D40k.pth", file_types=[".pth", ".pt"]
                                )
                            with gr.Row(elem_classes=["action-row"]):
                                load_support_btn = gr.Button(
                                    "Cargar pesos de soporte", variant="secondary"
                                )
                    with gr.Tab("Actualizaciones"):
                        with gr.Group(elem_classes=["step"]):
                            gr.Markdown("Actualizaciones", elem_classes=["panel-title"])
                            with gr.Row(
                                elem_classes=["desk-split"], equal_height=False
                            ):
                                with gr.Column(
                                    scale=1,
                                    min_width=280,
                                    elem_classes=["desk-pane"],
                                ):
                                    gr.Markdown(
                                        "Buscá si hay una versión nueva y actualizá "
                                        "con un clic. Los modelos y tus archivos no se tocan.",
                                        elem_classes=["hint"],
                                    )
                                    update_version = gr.Markdown(
                                        update_version_text(),
                                        elem_id="update-version",
                                    )
                                    with gr.Row(elem_classes=["action-row"]):
                                        check_updates_btn = gr.Button(
                                            "Buscar actualizaciones",
                                            variant="secondary",
                                            elem_id="check-updates-btn",
                                        )
                                        apply_update_btn = gr.Button(
                                            "Actualizar app",
                                            variant="primary",
                                            elem_id="apply-update-btn",
                                        )
                                with gr.Column(
                                    scale=1,
                                    min_width=280,
                                    elem_classes=["desk-pane"],
                                ):
                                    update_detail = gr.Markdown(
                                        update_detail_idle(),
                                        elem_id="update-detail",
                                    )
                                    gr.Markdown(
                                        "Cuando termine, cerrá y volvé a abrir la app "
                                        "para aplicar los cambios.",
                                        elem_classes=["hint"],
                                    )

        install_lock = install_btn.click(
            lock_install_button,
            outputs=[install_btn, status],
        )
        install_event = install_lock.then(
            install_rvc_job,
            inputs=[aud],
            outputs=[
                status,
                install_log,
                aud,
                button_base,
                rvc_pick,
                install_btn,
                chords_btn,
            ],
            show_progress="full",
            concurrency_limit=1,
        )
        demo_btn.click(
            load_demo_bundle,
            outputs=[
                aud,
                button_base,
                rvc_pick,
                status,
                chords_btn,
                last_video,
                remux_video_in,
            ],
        )
        download_lock = url_button_gui.click(
            lock_download_button,
            outputs=[url_button_gui, status],
        )
        download_event = download_lock.then(
            audio_downloader,
            [url_media_gui, want_video],
            [
                aud,
                last_video,
                button_base,
                status,
                url_button_gui,
                chords_btn,
                yt_save_hint,
                yt_files,
            ],
            show_progress="full",
            concurrency_limit=1,
        )
        last_video.change(
            lambda p: p,
            last_video,
            remux_video_in,
            show_progress="hidden",
        )
        last_video.change(
            lambda p: p,
            last_video,
            yt_video,
            show_progress="hidden",
        )
        aud.change(
            on_audio_ready,
            aud,
            [aud, button_base, status, chords_btn, last_video, remux_video_in],
            show_progress="hidden",
        )
        stem_gui.change(
            show_vocal_components,
            [stem_gui],
            [main_gui, dereverb_gui, vocal_effects_gui, background_effects_gui],
        )
        vocal_effects_gui.change(
            lambda active: gr.update(visible=active),
            vocal_effects_gui,
            vocal_acc,
        )
        background_effects_gui.change(
            lambda active: gr.update(visible=active),
            background_effects_gui,
            background_acc,
        )
        def _open_folder():
            from app_jobs import open_folder_status

            return open_folder_status()

        open_folder_btn.click(
            _open_folder,
            outputs=[status],
        )
        open_song_btn.click(
            _open_folder,
            outputs=[status],
        )
        open_yt_folder_btn.click(
            _open_folder,
            outputs=[status],
        )
        open_rvc_btn.click(
            _open_folder,
            outputs=[status],
        )
        open_join_btn.click(
            _open_folder,
            outputs=[status],
        )
        open_remux_btn.click(
            _open_folder,
            outputs=[status],
        )
        open_chords_btn.click(
            _open_folder,
            outputs=[status],
        )
        open_lyric_btn.click(
            _open_folder,
            outputs=[status],
        )
        open_gen_btn.click(
            _open_folder,
            outputs=[status],
        )
        song_lock = song_btn.click(
            lock_song_button,
            outputs=[song_btn, status],
        )
        song_event = song_lock.then(
            song_job,
            inputs=[
                song_caption,
                song_lyrics,
                song_instrumental,
                song_duration,
                song_bpm,
                song_seed,
                song_language,
            ],
            outputs=[song_audio, song_file, status, song_btn],
            show_progress="full",
            concurrency_limit=1,
        )
        song_install_lock = song_install_btn.click(
            lock_song_install_button,
            outputs=[song_install_btn, status],
        )
        song_install_lock.then(
            install_song_job,
            outputs=[status, song_install_log, song_install_btn, song_btn],
            show_progress="full",
            concurrency_limit=1,
        )
        omni_install_lock = omni_install_btn.click(
            lock_omni_install_button,
            outputs=[omni_install_btn, status],
        )
        omni_install_lock.then(
            install_omni_job,
            outputs=[status, omni_install_log, omni_install_status, omni_install_btn],
            show_progress="full",
            concurrency_limit=1,
        )
        voicestudio_clone_btn.click(
            clone_voicestudio_job,
            inputs=[voicestudio_ref, voicestudio_text, voicestudio_instruct],
            outputs=[voicestudio_audio, status],
            show_progress="full",
            concurrency_limit=1,
        )
        voicestudio_speak_btn.click(
            speak_voicestudio_job,
            inputs=[voicestudio_text, voicestudio_instruct],
            outputs=[voicestudio_audio, status],
            show_progress="full",
            concurrency_limit=1,
        )
        voicestudio_probe_btn.click(
            probe_voicestudio_job,
            outputs=[status],
        )
        autograpp_save_btn.click(
            save_autograpp_job,
            inputs=[autograpp_key],
            outputs=[status],
        )
        song_autograpp_btn.click(
            autograpp_file_job,
            inputs=[song_file, song_caption],
            outputs=[status],
        )
        lyric_autograpp_btn.click(
            autograpp_lyrics_job,
            inputs=[lyric_text],
            outputs=[status],
        )
        nueva_btn.click(
            reset_job,
            outputs=[
                aud,
                vocal_out,
                background_out,
                output_base,
                status,
                button_base,
                url_media_gui,
                remix_inst,
                remix_voice,
                remix_audio,
                remix_file,
                rvc_audio,
                rvc_in,
                rvc_model,
                join_ready,
                remix_btn,
                chords_out,
                chords_file,
                chords_btn,
                last_video,
                remux_video_in,
                remux_audio_in,
                remux_file,
                cover_preview,
                clip_start,
                clip_end,
                lyric_song,
                lyric_vocal,
                lyric_inst,
                lyric_ref,
                lyric_voice_out,
                lyric_final_out,
                lyric_file,
                lyric_btn,
                yt_files,
                yt_save_hint,
                lyric_original,
                lyric_text,
            ],
        )
        clip_lock = clip_btn.click(
            lock_clip_button,
            outputs=[clip_btn, status],
        )
        clip_event = clip_lock.then(
            clip_for_clone,
            inputs=[aud, clip_start, clip_end],
            outputs=[aud, status, clip_btn],
            show_progress="full",
        )
        refresh_lib_btn.click(
            refresh_library_ui,
            outputs=[rvc_pick],
            show_progress="hidden",
        )
        vocal_out.change(
            lambda path: (path, path, path),
            vocal_out,
            [remix_voice, rvc_in, lyric_vocal],
            show_progress="hidden",
        )
        background_out.change(
            lambda path: (path, path),
            background_out,
            [remix_inst, lyric_inst],
            show_progress="hidden",
        )
        remix_voice.change(
            _join_ready,
            [remix_voice, remix_inst],
            [join_ready, remix_btn],
            show_progress="hidden",
        )
        remix_inst.change(
            _join_ready,
            [remix_voice, remix_inst],
            [join_ready, remix_btn],
            show_progress="hidden",
        )
        remix_audio.change(
            lambda path: path,
            remix_audio,
            remux_audio_in,
            show_progress="hidden",
        )
        remux_event = remux_btn.click(
            remux_job,
            inputs=[remux_video_in, remux_audio_in],
            outputs=[remux_file, status],
            show_progress="full",
            concurrency_limit=1,
        )
        cover_btn.click(
            lambda t, a, p: cover_job(t, a, p, False),
            inputs=[cover_title, cover_artist, remux_audio_in],
            outputs=[cover_preview, status],
        )
        cover_ai_btn.click(
            lambda t, a, p: cover_job(t, a, p, True),
            inputs=[cover_title, cover_artist, remux_audio_in],
            outputs=[cover_preview, status],
        )
        load_rvc_btn.click(
            load_voice_into_library,
            inputs=[rvc_model, rvc_index, rvc_pick],
            outputs=[rvc_pick, status, rvc_model, rvc_index],
        )
        load_rvc_url_btn.click(
            import_voice_url_job,
            inputs=[rvc_url, rvc_pick],
            outputs=[rvc_pick, status],
        )
        rename_rvc_btn.click(
            rename_voice_job,
            inputs=[rvc_pick, rvc_rename],
            outputs=[rvc_pick, status],
        )
        delete_rvc_btn.click(
            delete_voice_job,
            inputs=[rvc_pick],
            outputs=[rvc_pick, status],
        )
        rvc_preset.change(
            apply_convert_preset_job,
            inputs=[rvc_preset, rvc_pick],
            outputs=[rvc_index_rate, rvc_protect, rvc_rms, rvc_f0, rvc_post],
        )
        rvc_pick.change(
            apply_convert_preset_job,
            inputs=[rvc_preset, rvc_pick],
            outputs=[rvc_index_rate, rvc_protect, rvc_rms, rvc_f0, rvc_post],
        )
        save_preset_btn.click(
            save_convert_preset_job,
            inputs=[rvc_pick, rvc_index_rate, rvc_protect, rvc_rms, rvc_f0, rvc_post],
            outputs=[status],
        )
        rvc_auto_pitch.change(
            suggest_pitch_job,
            inputs=[rvc_in, rvc_pick],
            outputs=[rvc_pitch, status],
        )
        load_support_btn.click(
            load_support_weights,
            inputs=[rvc_hubert, rvc_rmvpe, rvc_g, rvc_d],
            outputs=[status],
        )
        def _pull_separated(vocal):
            from ui_status import KIND_ERROR, KIND_OK, status_update

            path = vocal.get("path") if isinstance(vocal, dict) else vocal
            if not path or not os.path.isfile(str(path)):
                return None, status_update(
                    KIND_ERROR, "Separar no tiene una voz para traer."
                )
            name = os.path.basename(str(path))
            return path, status_update(
                KIND_OK, f"Melodía: {name} (desde Separar)."
            )

        use_sep_btn.click(
            _pull_separated,
            inputs=[vocal_out],
            outputs=[rvc_in, status],
        )
        convert_lock = rvc_btn.click(
            lock_convert_button,
            outputs=[rvc_btn, status],
        )
        convert_event = convert_lock.then(
            rvc_job,
            inputs=[
                rvc_in,
                rvc_pick,
                train_dataset,
                rvc_same,
                rvc_pitch,
                rvc_index_rate,
                rvc_protect,
                rvc_rms,
                rvc_f0,
                rvc_auto_pitch,
                rvc_formant,
                rvc_post,
                rvc_preset,
            ],
            outputs=[rvc_audio, remix_voice, status, rvc_btn],
            show_progress="full",
            concurrency_limit=1,
        )
        preview_lock = rvc_preview_btn.click(
            lock_convert_button,
            outputs=[rvc_btn, status],
        )
        preview_event = preview_lock.then(
            preview_rvc_job,
            inputs=[
                rvc_in,
                rvc_pick,
                train_dataset,
                rvc_same,
                rvc_pitch,
                rvc_index_rate,
                rvc_protect,
                rvc_rms,
                rvc_f0,
                rvc_auto_pitch,
                rvc_formant,
                rvc_post,
                rvc_preset,
            ],
            outputs=[rvc_preview_src, rvc_audio, status, rvc_btn],
            show_progress="full",
            concurrency_limit=1,
        )
        def _refresh_train_recent():
            import library

            choices = library.recent_media()
            value = choices[0][1] if choices else None
            return gr.update(choices=choices, value=value)

        def _use_last_vocal():
            import library
            from ui_status import KIND_ERROR, KIND_OK, status_update

            meta = library.get_session_meta()
            path = meta.get("last_vocal_path")
            origin = meta.get("last_vocal_song")
            current = meta.get("last_song_stem")
            if origin and current and origin != current:
                path = None
            if not path or not os.path.isfile(str(path)):
                return gr.update(), status_update(
                    KIND_ERROR, "No hay una voz separada de esta canción."
                )
            return [path], status_update(
                KIND_OK, f"Voz separada: {os.path.basename(str(path))}"
            )

        use_recent_btn.click(
            _use_recent,
            inputs=[train_recent],
            outputs=[train_dataset, status],
        )
        use_vocal_btn.click(
            _use_last_vocal,
            outputs=[train_dataset, status],
        )
        entrenar_tab.select(
            _refresh_train_recent,
            outputs=[train_recent],
            show_progress="hidden",
        )
        continue_btn.click(
            _continue_last,
            outputs=[train_name, train_dataset, train_epochs, status],
        )
        train_lock = train_btn.click(
            lock_train_button,
            outputs=[train_btn, status],
        )
        train_preset.change(
            apply_train_preset_job,
            inputs=[train_preset],
            outputs=[train_epochs],
        )
        train_dataset.change(
            analyze_train_dataset_job,
            inputs=[train_dataset, train_epochs],
            outputs=[train_report],
        )
        train_epochs.change(
            analyze_train_dataset_job,
            inputs=[train_dataset, train_epochs],
            outputs=[train_report],
        )
        train_event = train_lock.then(
            _on_train,
            inputs=[
                train_name,
                train_dataset,
                train_epochs,
                train_preset,
                train_already_vocal,
            ],
            outputs=[rvc_pick, status, rvc_btn, train_btn],
            show_progress="full",
            concurrency_limit=1,
        )
        repair_btn.click(
            repair_train_deps_job,
            outputs=[status, repair_btn, deps_banner],
        )
        install_repair_btn.click(
            repair_train_deps_job,
            outputs=[status, repair_btn, deps_banner],
        )
        train_test_btn.click(
            test_trained_voice_job,
            inputs=[rvc_pick, rvc_in],
            outputs=[rvc_audio, remix_voice, status, rvc_btn],
        )
        def _boot_ui():
            import library

            meta = library.get_session_meta()
            last_vid = servable_media(meta.get("last_video_path"))
            last_audio = servable_media(meta.get("last_audio_path"))
            ensure_demo_voice()
            rvc_upd = refresh_library_ui()
            if meta.get("boot_empty"):
                song = None
                last_vid = None
            else:
                song = last_audio or demo_song_path()
            run = unlock_run_button() if song else gr.update()
            chords_on = unlock_chords_button() if song else gr.update(
                interactive=False, value="Estimar acordes"
            )
            from occupancy import HOLD_TRAIN, snapshot
            from ui_status import KIND_OK, KIND_RUN, RUN_TRAIN, status_update

            occ = snapshot()
            rvc_on = _convert_interactive()
            from train_run import boot_status

            persisted = boot_status()
            if occ is not None and occ.holder == HOLD_TRAIN:
                status_txt = status_update(KIND_RUN, persisted or RUN_TRAIN)
            elif persisted and persisted.startswith("Modelo listo:"):
                status_txt = status_update(KIND_OK, persisted)
            elif song and song == demo_song_path() and not last_audio:
                status_txt = status_update(KIND_OK, DEMO_STATUS)
            elif not song:
                status_txt = status_update(KIND_OK, _install_status_line())
            else:
                status_txt = status_update(KIND_OK, READY_STATUS)
            vocal = servable_media(meta.get("last_vocal_path"))
            inst = None
            if vocal:
                folder = os.path.dirname(vocal)
                stem_name = os.path.splitext(os.path.basename(vocal))[0]
                for candidate in (
                    os.path.join(folder, stem_name.replace("-voz", "-instrumental") + os.path.splitext(vocal)[1]),
                    os.path.join(folder, stem_name.replace("-voz", "-instrumental") + ".wav"),
                ):
                    if os.path.isfile(candidate):
                        inst = candidate
                        break
            return (
                rvc_upd,
                last_vid,
                last_vid,
                song,
                run,
                status_txt,
                rvc_on,
                chords_on,
                vocal,
                vocal,
                vocal,
                inst,
                inst,
                song,
            )

        app.load(
            _boot_ui,
            outputs=[
                rvc_pick,
                last_video,
                remux_video_in,
                aud,
                button_base,
                status,
                rvc_btn,
                chords_btn,
                rvc_in,
                remix_voice,
                lyric_vocal,
                remix_inst,
                lyric_inst,
                lyric_song,
            ],
        )
        app.load(
            refresh_license_chrome,
            outputs=[
                license_badge,
                welcome,
                welcome_copy,
                youtube_upsell,
                convert_upsell,
                lyric_upsell,
                train_upsell,
                batch_upsell,
                song_upsell,
                license_status,
                about_copy,
                free_limits_hint,
            ],
        )

        def _voicestudio_boot():
            import voicestudio

            text = voicestudio.status_markdown()
            return text, text

        app.load(
            _voicestudio_boot,
            outputs=[voicestudio_status, omni_install_status],
        )
        app.load(
            boot_train_deps_job,
            outputs=[repair_btn, deps_banner],
        )
        chords_lock = chords_btn.click(
            lock_chords_button,
            outputs=[chords_btn, status],
        )
        chords_event = chords_lock.then(
            chords_job,
            inputs=[aud],
            outputs=[chords_out, chords_file, status, chords_btn],
            show_progress="full",
            concurrency_limit=1,
        )
        join_lock = remix_btn.click(
            lock_join_button,
            outputs=[remix_btn, status],
        )
        join_event = join_lock.then(
            remix_job,
            inputs=[
                remix_voice,
                remix_inst,
                remix_delay,
                remix_match,
                remix_voice_db,
                remix_inst_db,
                target_format_gui,
            ],
            outputs=[remix_audio, remix_file, status, remix_btn],
            show_progress="full",
            concurrency_limit=1,
        )
        separate_lock = button_base.click(
            lock_separate_button,
            outputs=[button_base, status],
        )
        separate_event = separate_lock.then(
            sound_separate,
            inputs=[
                aud,
                stem_gui,
                main_gui,
                dereverb_gui,
                vocal_effects_gui,
                background_effects_gui,
                vocal_reverb_room_size_gui, vocal_reverb_damping_gui, vocal_reverb_dryness_gui, vocal_reverb_wet_level_gui,
                vocal_delay_seconds_gui, vocal_delay_mix_gui, vocal_compressor_threshold_db_gui, vocal_compressor_ratio_gui,
                vocal_compressor_attack_ms_gui, vocal_compressor_release_ms_gui, vocal_gain_db_gui,
                background_highpass_freq_gui, background_lowpass_freq_gui, background_reverb_room_size_gui,
                background_reverb_damping_gui, background_reverb_wet_level_gui, background_compressor_threshold_db_gui,
                background_compressor_ratio_gui, background_compressor_attack_ms_gui, background_compressor_release_ms_gui,
                background_gain_db_gui, target_format_gui,
            ],
            outputs=[vocal_out, background_out, output_base, status, button_base],
            show_progress="full",
            concurrency_limit=1,
        )
        separate_event.then(
            _refresh_train_recent,
            outputs=[train_recent],
            show_progress="hidden",
        )

        def _cancel_jobs():
            from ui_status import KIND_OK, status_update

            try:
                import occupancy

                occupancy.cancel_current()
            except Exception:
                pass
            try:
                from vc_runner import stop_vc_worker

                stop_vc_worker()
            except Exception:
                pass
            try:
                from omnivoice_runner import stop_omni_worker

                stop_omni_worker()
            except Exception:
                pass
            try:
                from job_progress import finish

                finish("Cancelado.", kind="ok")
            except Exception:
                pass
            return status_update(KIND_OK, "Cancelado.")

        tts_lock = tts_install_btn.click(
            lock_tts_install_button,
            outputs=[tts_install_btn, status],
        )
        tts_event = tts_lock.then(
            install_tts_job,
            outputs=[status, tts_install_log, tts_install_status, tts_install_btn],
            show_progress="full",
            concurrency_limit=1,
        )
        tts_event.then(
            tts_status_text,
            outputs=[lyric_tts_status],
            show_progress="hidden",
        )
        check_updates_lock = check_updates_btn.click(
            lock_check_updates_button,
            outputs=[check_updates_btn, status],
        )
        check_updates_lock.then(
            check_updates_job,
            outputs=[
                status,
                update_version,
                update_detail,
                check_updates_btn,
                apply_update_btn,
            ],
            show_progress="minimal",
            concurrency_limit=1,
        )
        apply_update_lock = apply_update_btn.click(
            lock_apply_update_button,
            outputs=[apply_update_btn, status],
        )
        apply_update_lock.then(
            apply_update_job,
            outputs=[
                status,
                update_version,
                update_detail,
                apply_update_btn,
            ],
            show_progress="full",
            concurrency_limit=1,
        )
        welcome_btn.click(
            dismiss_welcome_job,
            outputs=[welcome],
        )
        activate_btn.click(
            activate_license_job,
            inputs=[license_key],
            outputs=[license_status, license_badge, status, license_key],
        ).then(
            refresh_license_chrome,
            outputs=[
                license_badge,
                welcome,
                welcome_copy,
                youtube_upsell,
                convert_upsell,
                lyric_upsell,
                train_upsell,
                batch_upsell,
                song_upsell,
                license_status,
                about_copy,
                free_limits_hint,
            ],
        )
        deactivate_btn.click(
            deactivate_license_job,
            outputs=[license_status, license_badge, status, license_key],
        ).then(
            refresh_license_chrome,
            outputs=[
                license_badge,
                welcome,
                welcome_copy,
                youtube_upsell,
                convert_upsell,
                lyric_upsell,
                train_upsell,
                batch_upsell,
                song_upsell,
                license_status,
                about_copy,
                free_limits_hint,
            ],
        )
        buy_btn.click(
            buy_premium_job,
            outputs=[status],
        )
        manage_btn.click(
            manage_subscription_job,
            outputs=[status],
        )
        restore_btn.click(
            restore_purchase_job,
            inputs=[restore_email],
            outputs=[license_status, license_badge, status],
        ).then(
            refresh_license_chrome,
            outputs=[
                license_badge,
                welcome,
                welcome_copy,
                youtube_upsell,
                convert_upsell,
                lyric_upsell,
                train_upsell,
                batch_upsell,
                song_upsell,
                license_status,
                about_copy,
                free_limits_hint,
            ],
        )
        refresh_btn.click(
            refresh_license_job,
            outputs=[license_status, license_badge, status],
        ).then(
            refresh_license_chrome,
            outputs=[
                license_badge,
                welcome,
                welcome_copy,
                youtube_upsell,
                convert_upsell,
                lyric_upsell,
                train_upsell,
                batch_upsell,
                song_upsell,
                license_status,
                about_copy,
                free_limits_hint,
            ],
        )
        batch_btn.click(
            batch_separate_job,
            inputs=[batch_files, stem_gui, target_format_gui],
            outputs=[batch_out, status],
            show_progress="full",
            concurrency_limit=1,
        )
        lyric_lock = lyric_btn.click(
            lock_lyric_button,
            outputs=[lyric_btn, status],
        )
        lyric_event = lyric_lock.then(
            lyric_job,
            inputs=[
                lyric_song,
                lyric_vocal,
                lyric_inst,
                lyric_mode,
                lyric_ref,
                lyric_rvc,
                lyric_text,
                lyric_lang,
                lyric_melody,
                lyric_pitch,
                lyric_voice_db,
                lyric_inst_db,
                lyric_fmt,
            ],
            outputs=[
                lyric_voice_out,
                lyric_final_out,
                lyric_file,
                status,
                lyric_btn,
            ],
            show_progress="full",
            concurrency_limit=1,
        )
        aud.change(
            lambda path: path,
            aud,
            lyric_song,
            show_progress="hidden",
        )
        def _transcribe_after_vocal(song, vocal, inst, lang, progress=gr.Progress()):
            return transcribe_lyrics_job(
                song, vocal, inst, lang, progress=progress, quiet=True
            )

        lyric_transcribe_event = lyric_vocal.change(
            _transcribe_after_vocal,
            inputs=[lyric_song, lyric_vocal, lyric_inst, lyric_lang],
            outputs=[lyric_original, lyric_text, status],
            show_progress="full",
            concurrency_limit=1,
        )
        lyric_retranscribe_btn.click(
            lambda song, vocal, inst, lang: transcribe_lyrics_job(
                song, vocal, inst, lang, force=True
            ),
            inputs=[lyric_song, lyric_vocal, lyric_inst, lyric_lang],
            outputs=[lyric_original, lyric_text, status],
            show_progress="full",
            concurrency_limit=1,
        )
        asr_lock = asr_install_btn.click(
            lock_asr_install_button,
            outputs=[asr_install_btn, status],
        )
        asr_lock.then(
            install_asr_job,
            outputs=[status, asr_install_log, asr_install_status, asr_install_btn],
            show_progress="full",
            concurrency_limit=1,
        )

        job_cancel_btn.click(
            _cancel_jobs,
            outputs=[status],
            cancels=[
                install_event,
                download_event,
                clip_event,
                convert_event,
                preview_event,
                train_event,
                remux_event,
                chords_event,
                join_event,
                separate_event,
                lyric_event,
                lyric_transcribe_event,
                tts_event,
                song_event,
            ],
        )
        cancel_btn.click(
            _cancel_jobs,
            outputs=[status],
            cancels=[
                install_event,
                download_event,
                clip_event,
                convert_event,
                preview_event,
                train_event,
                remux_event,
                chords_event,
                join_event,
                separate_event,
                lyric_event,
                lyric_transcribe_event,
                tts_event,
                song_event,
            ],
        )
        rvc_cancel_btn.click(
            _cancel_jobs,
            outputs=[status],
            cancels=[convert_event, preview_event],
        )
        train_cancel_btn.click(
            _cancel_jobs,
            outputs=[status],
            cancels=[train_event],
        )
        lyric_cancel_btn.click(
            _cancel_jobs,
            outputs=[status],
            cancels=[lyric_event],
        )
        lyric_ab_orig_btn.click(
            preview_lyric_original_job,
            inputs=[lyric_line],
            outputs=[lyric_preview_orig, status],
            show_progress="minimal",
        )
        lyric_ab_new_btn.click(
            preview_lyric_new_job,
            inputs=[lyric_line],
            outputs=[lyric_preview_new, status],
            show_progress="minimal",
        )
        lyric_regen_btn.click(
            regenerate_lyric_line_job,
            inputs=[
                lyric_line,
                lyric_text,
                lyric_mode,
                lyric_rvc,
                lyric_ref,
                lyric_lang,
                lyric_melody,
                lyric_pitch,
            ],
            outputs=[lyric_voice_out, lyric_final_out, lyric_file, status],
            show_progress="full",
            concurrency_limit=1,
        )
        lyric_keep_btn.click(
            keep_lyric_line_job,
            inputs=[lyric_line],
            outputs=[lyric_voice_out, lyric_final_out, lyric_file, status],
            show_progress="minimal",
        )
        lyric_undo_btn.click(
            undo_lyric_line_job,
            inputs=[lyric_line],
            outputs=[lyric_voice_out, lyric_final_out, lyric_file, status],
            show_progress="minimal",
        )
        lyric_quick_train_btn.click(
            lyric_quick_train_job,
            inputs=[lyric_song, lyric_vocal, lyric_inst],
            outputs=[lyric_rvc, status],
            show_progress="full",
            concurrency_limit=1,
        )

    return app


HEAVY_HANDLERS = {
    "install_rvc_job",
    "audio_downloader",
    "song_job",
    "install_song_job",
    "clip_for_clone",
    "remux_job",
    "rvc_job",
    "preview_rvc_job",
    "_on_train",
    "train_rvc_job",
    "test_trained_voice_job",
    "chords_job",
    "remix_job",
    "sound_separate",
    "batch_separate_job",
    "lyric_job",
    "transcribe_lyrics_job",
    "_transcribe_after_vocal",
    "install_tts_job",
    "install_asr_job",
    "apply_update_job",
    "regenerate_lyric_line_job",
    "lyric_quick_train_job",
    "cover_job",
    "install_omni_job",
    "clone_voicestudio_job",
    "speak_voicestudio_job",
}


def apply_queue_policy(demo):
    """Light UI never waits behind a CPU job. Heavy jobs share one slot."""
    import inspect

    from ui_queue import HEAVY_CONCURRENCY_ID, LIGHT_CONCURRENCY_ID

    cancelled = set()
    for dep in demo.fns.values():
        cancelled.update(dep.cancels or [])
    for index, fn in demo.fns.items():
        name = ""
        if fn.fn is not None:
            name = getattr(fn.fn, "__name__", "") or ""
        generator = bool(fn.fn) and inspect.isgeneratorfunction(fn.fn)
        heavy = name in HEAVY_HANDLERS or generator or index in cancelled
        if heavy:
            fn.concurrency_id = HEAVY_CONCURRENCY_ID
            fn.concurrency_limit = 1
            fn.queue = True
        else:
            fn.queue = False
            fn.concurrency_id = LIGHT_CONCURRENCY_ID
            if getattr(fn, "concurrency_limit", None) in (None, 1):
                fn.concurrency_limit = 8
    return demo


def build_server():
    demo = get_gui()
    apply_queue_policy(demo)
    from ui_queue import queue_kwargs

    demo.queue(**queue_kwargs())
    return demo


def _allowed_paths():
    import app_security

    return app_security.allowed_paths()


def _blocked_paths():
    import app_security

    return app_security.blocked_paths()


def auth_dependency(request):
    import app_security

    return app_security.auth_dependency(request)


def _ui_error(exc):
    import app_security

    return app_security.ui_error(exc)


def _mdx_config(model_path, session):
    import app_security

    return app_security.mdx_config(model_path, session)


TOKEN_ENV = "AUDIO_SEPARATOR_TOKEN"
TOKEN_HEADER = "x-audio-separator-token"
TOKEN_QUERY = "access_token"


def launch_kwargs(**overrides):
    import inspect

    import app_security

    settings = dict(
        max_threads=4,
        share=False,
        show_error=False,
        quiet=False,
        debug=IS_COLAB,
        ssr_mode=False,
        theme=APP_THEME,
        css=UI_CSS,
        js=UI_JS,
        head=app_security._HEAD_TOKEN_JS + "<script>" + UI_JS + "</script>",
        favicon_path=os.path.join(os.path.dirname(__file__), "pwa", "icon-192.png"),
        footer_links=[],
        inbrowser=False,
        server_name=__import__("app_env").host(),
        server_port=int(
            os.environ.get("AUDIO_SEPARATOR_PORT")
            or __import__("app_env").preferred_port()
        ),
        allowed_paths=app_security.allowed_paths(),
        blocked_paths=app_security.blocked_paths(),
        max_file_size=app_security.MAX_UPLOAD,
        strict_cors=True,
        enable_monitoring=False,
        mcp_server=False,
        auth_dependency=auth_dependency,
        app_kwargs={
            "docs_url": None,
            "redoc_url": None,
            "openapi_url": None,
        },
    )
    settings.update(overrides)
    supported = set(inspect.signature(gr.Blocks.launch).parameters)
    return {key: value for key, value in settings.items() if key in supported}


def launch_app(**overrides):
    """Start Gradio with the tags Safari needs for Add to Home Screen."""
    from pwa_server import launch_with_pwa

    return launch_with_pwa(build_server(), launch_kwargs(**overrides))


def _print_open_url(token):
    from app_env import host as bind_host

    bind = bind_host()
    port = os.environ.get("AUDIO_SEPARATOR_PORT") or "7860"
    if bind.lower() in {"0.0.0.0", "::"}:
        print(
            "Abrí esta URL en Safari del iPhone, con la IP de esta computadora:\n"
            f"http://<ip>:{port}/?access_token={token}"
        )
        return
    print(f"http://{bind}:{port}/?access_token={token}")


if __name__ == "__main__":
    import argparse

    import app_security

    parser = argparse.ArgumentParser(description="Run Audio Separator locally")
    parser.add_argument("--theme", type=str, default=None)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    token = app_security.ensure_token()
    _print_open_url(token)
    launch_app(inbrowser=args.open)
