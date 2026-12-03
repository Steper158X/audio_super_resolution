"""All user-facing text of the web UI, in Thai (th) and English (en)."""

LANGUAGES = [("English", "en"), ("ไทย", "th")]
DEFAULT_LANG = "en"

TEXT: dict[str, dict[str, str]] = {
    # ------------------------------------------------------------------ Thai
    "th": {
        "title": "# 🎧 AudioSR — เพิ่มความละเอียดเสียงเป็น 48 kHz",
        "subtitle": "อัปโหลดเสียงพูด เพลง หรือเสียงเอฟเฟกต์ ที่ sample rate ใดก็ได้ แล้วโมเดลจะสร้างย่านความถี่สูง"
                    "ที่หายไปกลับคืนมา (ส่วนความถี่ต่ำของต้นฉบับเก็บไว้ตามเดิม) · กดปุ่ม ⓘ ในแต่ละการ์ดเพื่อดูคำอธิบาย",
        "card_input": "### 🎵 ไฟล์เสียง",
        "card_model": "### 🧠 โมเดล",
        "card_sampling": "### 🎚️ การสร้างเสียง",
        "card_seed": "### 🎲 Seed และ Cutoff",
        "card_advanced": "### ⚙️ ตั้งค่าขั้นสูง",
        "card_output": "### 📊 ผลลัพธ์",
        "input_label": "ไฟล์เสียงต้นฉบับ",
        "model_label": "โมเดล",
        "model_info": "basic = เสียงทั่วไป/เพลง, speech = เสียงพูด",
        "weights_label": "Weights",
        "weights_info": "raw = แบบต้นฉบับ",
        "steps_label": "DDIM steps",
        "steps_info": "มาก = ละเอียดขึ้นแต่ช้าลง",
        "guidance_label": "Guidance scale",
        "guidance_info": "แนะนำ 2.5–4",
        "seed_label": "Seed (-1 = สุ่ม)",
        "cutoff_label": "Cutoff (kHz, 0 = อัตโนมัติ)",
        "cutoff_info": "ไฟล์ MP3 ลองใส่ 16",
        "precision_label": "Precision",
        "precision_info": "bf16/fp16 เร็วกว่าและใช้ VRAM น้อยกว่า",
        "batch_label": "Batch size",
        "batch_info": "จำนวนคู่ช่วงเสียงและช่องเสียงที่ประมวลผลพร้อมกัน",
        "chunk_label": "ความยาวช่วง (วินาที)",
        "overlap_label": "ช่วงซ้อนทับ / crossfade (วินาที)",
        "link_label": "ล็อก noise ระหว่างช่องเสียง (รักษาภาพสเตอริโอ)",
        "run_button": "🚀 เริ่มประมวลผล",
        "output_label": "ผลลัพธ์ 48 kHz",
        "spec_in_label": "Spectrogram ก่อน (0–24 kHz)",
        "spec_out_label": "Spectrogram หลัง (0–24 kHz)",
        "close": "ปิด",
        "settings_title": "## ⚙️ การตั้งค่า",
        "language_label": "ภาษา / Language",
        # run messages
        "err_no_file": "กรุณาอัปโหลดไฟล์เสียงก่อน",
        "err_read": "อ่านไฟล์เสียงไม่ได้: {e}",
        "err_busy": "กำลังประมวลผลไฟล์อื่นอยู่ กรุณารอสักครู่",
        "err_oom": "หน่วยความจำการ์ดจอไม่พอ ลองลด Batch size หรือใช้ Precision = bf16/fp16",
        "loading": "กำลังโหลดโมเดล (ครั้งแรกอาจดาวน์โหลด ~6 GB, ครั้งถัดไป ~5 วินาที)...",
        "diffusion": "กำลังสร้างเสียง {done}/{total} steps",
        "info_file": "ไฟล์",
        "info_source": "ต้นฉบับ",
        "info_channels": "ช่องเสียง",
        "info_seconds": "วินาที",
        "info_bandwidth": "แบนด์วิดท์ที่ตรวจพบ",
        "info_forced": "ใช้ค่าที่กำหนด",
        "info_result": "ผลลัพธ์",
        "info_time": "เวลาประมวลผล",
        "info_device": "อุปกรณ์",
        "info_saved": "บันทึกไว้ที่",
        "warn_fullband": "⚠️ ไฟล์นี้มีความถี่สูงครบแล้ว (เต็ม 24 kHz) จึงแค่แปลงเป็น 48 kHz โดยไม่สร้างความถี่เพิ่ม",
        "warn_cpu": "⚠️ กำลังรันบน CPU (ช้ามาก) — PyTorch ที่ติดตั้งใช้การ์ดจอไม่ได้ ดูวิธีแก้ใน README",
        # help popups
        "help_input": """## 🎵 ไฟล์เสียงต้นฉบับ

**รูปแบบไฟล์ที่รองรับ**
- WAV, FLAC, MP3, OGG, AIFF — อ่านได้โดยตรง
- M4A, AAC, MP4, WEBM, OPUS — อ่านผ่าน ffmpeg (ต้องติดตั้ง ffmpeg ไว้ในเครื่อง)
- อัดเสียงจากไมโครโฟนได้ โดยกดไอคอน 🎤 ใต้กล่องอัปโหลด

**Sample rate และช่องเสียง**
- ใช้ sample rate ใดก็ได้ (เช่น 8, 16, 22.05, 44.1 kHz) ระบบแปลงเป็น 48 kHz ให้เอง ผลลัพธ์เป็น **48 kHz เสมอ**
- รองรับโมโน สเตอริโอ และหลายช่อง ประมวลผลทุกช่อง

**ความยาว**
- ไม่จำกัดความยาว ไฟล์ที่ยาวกว่า 10.24 วินาทีจะถูกแบ่งเป็นช่วง แล้วต่อกลับด้วย crossfade (ดู "ตั้งค่าขั้นสูง")
- เวลาประมวลผลเพิ่มตามความยาวไฟล์ บน RTX 3080 Ti ใช้ประมาณ 0.4–0.5 เท่าของความยาวเสียง ที่ 50 steps

**ใช้ได้ดีกับ**
- เสียงที่ความถี่สูงหายไป เช่น อัดด้วย sample rate ต่ำ, เสียงโทรศัพท์ หรือไฟล์ที่ถูกลด bandwidth

**ข้อจำกัด**
- โมเดลไม่ได้ลบ noise หรือเสียงก้อง ถ้าต้นฉบับมีสิ่งเหล่านี้มาก ผลจะแย่ลง
- ถ้าไฟล์มีความถี่ครบถึง 24 kHz อยู่แล้ว ระบบจะแค่แปลงเป็น 48 kHz โดยไม่สร้างอะไรเพิ่ม""",
        "help_model": """## 🧠 โมเดลและ Weights

**โมเดล**
- **`basic`** — ฝึกกับเสียงทุกประเภท ทั้งเพลง เสียงพูด และเสียงเอฟเฟกต์ เหมาะเป็นค่าเริ่มต้น
- **`speech`** — ปรับจูนเฉพาะเสียงพูด ให้ผลดีกว่ากับเสียงคนพูด พอดแคสต์ หรือเสียงบรรยาย
- เปลี่ยนโมเดลครั้งแรกต้องดาวน์โหลดประมาณ 6 GB ครั้งต่อไปโหลดจากเครื่องประมาณ 5–10 วินาที
- โหลดค้างไว้ได้ทีละหนึ่งโมเดล การเปลี่ยนไปมาจึงต้องโหลดใหม่

**Weights**
- **`raw`** — ชุด weights ที่โค้ดต้นฉบับใช้ (ค่าเริ่มต้น)
- **`ema`** — ค่าเฉลี่ยเคลื่อนที่ของ weights ระหว่างฝึก (Exponential Moving Average) ซึ่งเก็บอยู่ใน checkpoint แต่โค้ดต้นฉบับไม่เคยนำมาใช้ โดยทั่วไปมักให้ผลเรียบและเสถียรกว่าเล็กน้อย ลองฟังเทียบกันได้ (ยังไม่ได้วัดผลเชิงตัวเลข)""",
        "help_sampling": """## 🎚️ DDIM steps และ Guidance scale

**DDIM steps** — จำนวนรอบที่โมเดลค่อย ๆ ขจัด noise เพื่อสร้างย่านความถี่สูง
- เวลาประมวลผลแปรผันตรงกับค่านี้ (100 steps ช้ากว่า 50 steps ประมาณ 2 เท่า)
- **50** (ค่าเริ่มต้น) — สมดุลระหว่างคุณภาพและความเร็ว
- **20–30** — เร็วขึ้น รายละเอียดลดลงเล็กน้อย เหมาะสำหรับลองฟังก่อน
- **100 ขึ้นไป** — ได้คุณภาพเพิ่มน้อยมากเมื่อเทียบกับเวลาที่เสียไป

**Guidance scale** (classifier-free guidance) — กำหนดว่าโมเดลยึดตามเสียงต้นฉบับมากแค่ไหน
- **1.0** — ไม่ใช้ guidance คำนวณรอบเดียวจึงเร็วกว่าประมาณ 2 เท่า แต่ความถี่สูงมักไม่ชัด
- **2.5–4** — ช่วงที่แนะนำ (ค่าเริ่มต้น 3.5)
- **มากกว่า 6** — ความถี่สูงอาจแข็ง หรือมีเสียงซ่าและ artifact""",
        "help_seed": """## 🎲 Seed และ Cutoff

**Seed** — ตัวกำหนดค่าสุ่มที่ใช้ในการสร้างเสียง
- seed เดียวกันกับการตั้งค่าเดียวกัน ให้ผลลัพธ์เหมือนเดิมทุกครั้ง
- แต่ละ seed ให้ผลต่างกันเล็กน้อย ลองหลาย seed แล้วเลือกอันที่ฟังดีที่สุด (ผู้พัฒนาต้นฉบับแนะนำ)
- **-1** = สุ่มใหม่ทุกครั้ง

**Cutoff (kHz)** — ความถี่สูงสุดที่เสียงต้นฉบับยังมีข้อมูลจริง
- **0** = ตรวจหาอัตโนมัติจากพลังงานของสเปกตรัม ค่าที่ตรวจพบแสดงในช่องผลลัพธ์
- **ต่ำกว่า cutoff** ใช้เสียงต้นฉบับตามเดิม ส่วน **สูงกว่า cutoff** โมเดลสร้างขึ้นใหม่
- ควรกำหนดเองเมื่อ:
  - ไฟล์ MP3/AAC ซึ่งมักตัดที่ 16 kHz และมี "รู" ในสเปกตรัม ให้ใส่ต่ำกว่าจุดตัดจริงเล็กน้อย เช่น **15–16**
  - ค่าที่ตรวจพบดูไม่สมเหตุสมผล เช่น เสียงที่เงียบมากหรือมี noise สูง
- ใส่**ต่ำ**ไป: ทิ้งรายละเอียดเดิมบางส่วนแล้วให้โมเดลสร้างแทน
- ใส่**สูง**ไป: ช่วงความถี่ที่ขาดหายจะไม่ถูกเติม""",
        "help_advanced": """## ⚙️ ตั้งค่าขั้นสูง

**Precision** — ความละเอียดตัวเลขที่ใช้คำนวณใน UNet
- **fp32** — แม่นยำที่สุด (ค่าเริ่มต้น)
- **bf16** — เร็วขึ้น ใช้ VRAM และไฟน้อยลง คุณภาพแทบไม่ต่าง แนะนำสำหรับการ์ด RTX 30 ขึ้นไป
- **fp16** — คล้าย bf16 ใช้กับการ์ดรุ่นเก่ากว่าได้

**Batch size** คือจำนวนคู่ช่วงเสียงและช่องเสียงที่ประมวลผลพร้อมกัน ตั้งเป็น 1 เพื่อประมวลผลสเตอริโอทีละช่อง ถ้า VRAM ยังไม่พอ ให้ลดความยาวช่วงเสียงด้วย

**ความยาวช่วง (วินาที)** — ความยาวของหน้าต่างที่โมเดลประมวลผลต่อครั้ง ต้องเป็นทวีคูณของ 5.12 วินาที
- **10.24** — ความยาวที่ใช้ตอนฝึกโมเดล แนะนำ
- ค่ายาวขึ้นใช้ VRAM มากขึ้น และอาจทำให้คุณภาพลดลง

**ช่วงซ้อนทับ / crossfade** — ความยาวที่หน้าต่างติดกันเหลื่อมกันและค่อย ๆ ผสมเข้าหากัน
- 1 วินาทีเพียงพอสำหรับไฟล์ส่วนใหญ่
- ตั้งเป็น 0 อาจได้ยินรอยต่อ

**ล็อก noise ระหว่างช่องเสียง**
- ใช้ noise ชุดเดียวกันกับทุกช่อง (ซ้าย/ขวา) ความถี่สูงที่สร้างขึ้นจึงสอดคล้องกันและภาพสเตอริโอนิ่ง
- ปิดเมื่อแต่ละช่องเป็นเสียงคนละแหล่งกันจริง ๆ""",
        "help_output": """## 📊 ผลลัพธ์และ Spectrogram

**ไฟล์ผลลัพธ์**
- WAV 48 kHz 24-bit ความยาวเท่าต้นฉบับ
- ความดังเท่าต้นฉบับ ไม่ normalize ใหม่เหมือนโค้ดเดิม
- ถ้ามีช่วงที่ดังเกิน 0 dBFS ระบบจะจำกัดเฉพาะช่วงสั้น ๆ นั้น (peak limiter) เพื่อไม่ให้เสียงแตก
- กดปุ่มดาวน์โหลดที่มุมของเครื่องเล่นเสียงเพื่อบันทึกไฟล์

**วิธีอ่าน Spectrogram**
- แกนตั้ง = ความถี่ จาก 0 Hz (ล่าง) ถึง 24 kHz (บน) มีเส้นประทุก 4 kHz
- แกนนอน = เวลา และสีที่สว่างกว่า = ดังกว่า
- ภาพ **"ก่อน"** จะเห็นเพดานความถี่ ส่วนด้านบนมืด
- ภาพ **"หลัง"** ควรมีพลังงานเติมขึ้นไปจนเกือบถึงด้านบน ส่วนด้านล่างต้องเหมือนภาพ "ก่อน\"""",
    },
    # --------------------------------------------------------------- English
    "en": {
        "title": "# 🎧 AudioSR — Audio Super-Resolution to 48 kHz",
        "subtitle": "Upload speech, music or sound effects at any sample rate and the model regenerates the missing "
                    "high frequencies (the original low band is kept untouched) · Press ⓘ on any card for details",
        "card_input": "### 🎵 Audio",
        "card_model": "### 🧠 Model",
        "card_sampling": "### 🎚️ Generation",
        "card_seed": "### 🎲 Seed & Cutoff",
        "card_advanced": "### ⚙️ Advanced",
        "card_output": "### 📊 Result",
        "input_label": "Input audio",
        "model_label": "Model",
        "model_info": "basic = general audio/music, speech = voice",
        "weights_label": "Weights",
        "weights_info": "raw = original behaviour",
        "steps_label": "DDIM steps",
        "steps_info": "more = finer detail but slower",
        "guidance_label": "Guidance scale",
        "guidance_info": "recommended 2.5–4",
        "seed_label": "Seed (-1 = random)",
        "cutoff_label": "Cutoff (kHz, 0 = auto)",
        "cutoff_info": "for MP3 try 16",
        "precision_label": "Precision",
        "precision_info": "bf16/fp16 are faster and use less VRAM",
        "batch_label": "Batch size",
        "batch_info": "chunk/channel pairs processed in parallel",
        "chunk_label": "Window length (s)",
        "overlap_label": "Overlap / crossfade (s)",
        "link_label": "Link noise across channels (keeps the stereo image)",
        "run_button": "🚀 Process",
        "output_label": "Result 48 kHz",
        "spec_in_label": "Spectrogram before (0–24 kHz)",
        "spec_out_label": "Spectrogram after (0–24 kHz)",
        "close": "Close",
        "settings_title": "## ⚙️ Settings",
        "language_label": "Language",
        "err_no_file": "Please upload an audio file first",
        "err_read": "Cannot read the audio file: {e}",
        "err_busy": "Another file is being processed, please wait",
        "err_oom": "Out of GPU memory: lower the batch size or use precision bf16/fp16",
        "loading": "Loading model (first run downloads ~6 GB, afterwards ~5 s)...",
        "diffusion": "Generating {done}/{total} steps",
        "info_file": "File",
        "info_source": "Source",
        "info_channels": "channel(s)",
        "info_seconds": "s",
        "info_bandwidth": "Detected bandwidth",
        "info_forced": "using the value you set",
        "info_result": "Result",
        "info_time": "Processing time",
        "info_device": "Device",
        "info_saved": "Saved to",
        "warn_fullband": "⚠️ This file already has full 24 kHz bandwidth, so it was only resampled to 48 kHz.",
        "warn_cpu": "⚠️ Running on CPU (very slow) — the installed PyTorch cannot use the GPU, see the README.",
        "help_input": """## 🎵 Input audio

**Supported files**
- WAV, FLAC, MP3, OGG, AIFF — read directly
- M4A, AAC, MP4, WEBM, OPUS — decoded with ffmpeg (must be installed)
- Record from a microphone with the 🎤 icon below the upload box

**Sample rate & channels**
- Any sample rate works (8, 16, 22.05, 44.1 kHz ...). It is resampled internally and the result is **always 48 kHz**
- Mono, stereo and multichannel audio are supported; every channel is processed

**Length**
- No limit. Files longer than 10.24 s are split into windows and joined back with crossfades (see *Advanced*)
- Processing time grows with length. On an RTX 3080 Ti it takes about 0.4–0.5× the audio duration at 50 steps

**Works best for**
- Audio missing its high frequencies: low sample-rate recordings, telephone audio, bandwidth-limited files

**Limitations**
- The model does not remove noise or reverb; heavy noise or reverb degrades the result
- Files that already reach 24 kHz are only resampled to 48 kHz""",
        "help_model": """## 🧠 Model & weights

**Model**
- **`basic`** — trained on all kinds of audio (music, speech, effects). A good default
- **`speech`** — fine-tuned for speech; better on voices, podcasts and narration
- The first use of a model downloads ~6 GB; afterwards it loads from disk in ~5–10 s
- One model is kept in memory at a time, so switching reloads it

**Weights**
- **`raw`** — the weights the original code uses (default)
- **`ema`** — the Exponential Moving Average of the weights from training. It is stored in the checkpoint but was never used by the original code. EMA weights are often slightly smoother and more stable; compare by ear (not measured objectively yet)""",
        "help_sampling": """## 🎚️ DDIM steps & guidance scale

**DDIM steps** — how many denoising iterations are used to generate the high band
- Processing time is proportional to this value (100 steps take ~2× as long as 50)
- **50** (default) — good balance of quality and speed
- **20–30** — faster with slightly less detail; good for a quick preview
- **100+** — very small gains for the extra time

**Guidance scale** (classifier-free guidance) — how strongly the model follows the input
- **1.0** — no guidance: a single pass, ~2× faster, but the high band is often blurry
- **2.5–4** — recommended range (default 3.5)
- **above 6** — the high band can become harsh, hissy or show artifacts""",
        "help_seed": """## 🎲 Seed & cutoff

**Seed** — controls the randomness of the generation
- The same seed with the same settings always gives the same result
- Different seeds give slightly different results. Try a few and keep the best one (the original authors recommend this)
- **-1** = a new random seed every run

**Cutoff (kHz)** — the highest frequency that still contains real information in the input
- **0** = detected automatically from the spectral energy; the detected value is shown in the result panel
- **Below the cutoff** the original audio is kept as is; **above it** the model generates new content
- Set it manually when:
  - the file is an MP3/AAC, which is often cut at 16 kHz with spectral holes. Use a value slightly below the real cutoff, e.g. **15–16**
  - the detected value looks wrong, e.g. on very quiet or noisy material
- Too **low**: some original detail is discarded and regenerated instead
- Too **high**: the missing band will not be filled""",
        "help_advanced": """## ⚙️ Advanced settings

**Precision** — number format used inside the UNet
- **fp32** — most accurate (default)
- **bf16** — faster, less VRAM and power, practically the same quality. Recommended for RTX 30 series and newer
- **fp16** — similar to bf16; works on older GPUs

**Batch size** is the number of chunk/channel pairs processed at once. Set it to 1 to process stereo one channel at a time. If you still run out of VRAM, reduce the window length.

**Window length (s)** — audio length the model sees per pass; must be a multiple of 5.12 s
- **10.24** — the training length, recommended
- Longer windows need more VRAM and may reduce quality

**Overlap / crossfade** — how much consecutive windows overlap and are blended
- 1 s is enough for most material
- 0 may make seams audible

**Link noise across channels**
- Uses the same noise for every channel (left/right), so the generated highs stay coherent and the stereo image is stable
- Turn it off only if the channels carry genuinely unrelated sources""",
        "help_output": """## 📊 Result & spectrograms

**Output file**
- WAV, 48 kHz, 24-bit, same length as the input
- Same loudness as the input; it is not re-normalised like the original code did
- Brief overs above 0 dBFS are caught by a peak limiter to prevent clipping
- Use the download button on the audio player to save the file

**Reading the spectrograms**
- Vertical axis = frequency, from 0 Hz (bottom) to 24 kHz (top), with a dotted line every 4 kHz
- Horizontal axis = time; brighter colour = louder
- **Before** shows a frequency ceiling with a dark area above it
- **After** should show energy filled in up to near the top, while the lower part stays identical to *before*""",
    },
}


def t(lang: str, key: str, **fmt) -> str:
    s = TEXT.get(lang, TEXT[DEFAULT_LANG]).get(key) or TEXT[DEFAULT_LANG][key]
    return s.format(**fmt) if fmt else s
