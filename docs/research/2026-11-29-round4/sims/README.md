# 第四轮仿真脚本（只作证据，不是产品代码）

- `sim_lens.py`：用 Gyroflow lens_profiles 的真实镜头参数，仿真畸变对球场角点精度的影响。用法：`python3 sim_lens.py <lens_profiles 仓库目录>`，结果写到 `sim_results.json`。相机俯仰角由脚本里的 look-at 点决定（2 m/3 m/4 m 机位分别看向中线上 y = 6.0/6.5/7.0 m），结果对俯仰角敏感。
- `check_lens_independent.py`：核查时从零重写的独立版本，用法 `python3 check_lens_independent.py <profile.json>`。在相同俯仰下与 `sim_lens.py` 的数字一致到 0.1 cm。
- `flicker.py` / `run_flicker_check.py`：卷帘频闪合成（BurstDeflicker 的 Retinex 模型）和逐行增益去闪烁。`run_flicker_check.py <flicker.py 所在目录>`。模型是纯乘性、单相位、无噪声，真实球馆效果需要用自家视频测。
- `codec_toy_lowc.py`：x264 压缩对低对比度小球的玩具实验，需要 ffmpeg（libx264 是 GPL，只在内部离线使用）。分数是 RGB 三通道差之和（0–765）。

这些脚本由调研时的子任务编写，未经代码评审，不要直接引入 `rallyiq/`。
