# MemeMorph integration

The local source originated from [RipLiquid/MemeMorph](https://github.com/RipLiquid/MemeMorph) at commit `aa411d7` (MIT, © 2026 Daniyal Tauseef). Its reaction rules, neutral calibration, hand/pose tracking, and configuration are reused here. See the bundled `LICENSE` for the original terms.

The original reaction GIFs were excluded from the source repository. This integration supplies its own animated reaction graphics. To use GIFs you have permission to redistribute or display, place them in `meme_effects/assets/reactions` or specify a separate directory via the processor's `assets_dir` parameter. Use the filenames listed in `reaction_engine.py`. Missing or unreadable GIFs fall back to the built-in graphics.

The MediaPipe face, hand, and pose model files live in the project's ignored `models/` directory. The existing local thresholds are in `config/reaction_defaults.json`. Optional Azure App Configuration is available by initializing the processor with `use_azure=True`; the default runs locally.
