# Project requirements

- Do not add Silero VAD or Demucs. The user explicitly excluded these implementations. Keep the existing VAD native.
- Feature algorithms must be implemented locally in this project. Do not wrap third-party feature algorithms or pretrained models, including noisereduce and CLAP. The user explicitly chose locally written feature algorithms while keeping existing foundational dependencies.
- Narrow user-authorized exception: speech_pitch explicitly uses the local librosa.pyin backend through an optional pitch extra. Keep this optional, identify its ISC license, and do not extend this exception to other feature backends.
- Before introducing or reusing any third-party audio-processing algorithm, ML function, or pretrained model, explicitly notify the user of its name, purpose, and role in the feature. Do not silently present an external implementation as a native algorithm.
- Existing foundational dependencies such as NumPy and SoundFile are already part of the project; distinguish them from feature-level integrations.
- Verify the licenses of dependencies and any reused code, preserve required notices, and avoid code with unknown or incompatible permissions. Do not promise zero legal risk or describe copyrighted open-source code as unprotected.
