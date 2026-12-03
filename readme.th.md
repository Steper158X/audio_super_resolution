# audio_super_resolution

[English](README.md) · ภาษาไทย

เครื่องมือใช้โมเดลที่ฝึกไว้แล้วเพื่อเติมย่านความถี่สูงที่หายไปจากเสียงพูด เพลง และเอฟเฟกต์เสียง รองรับไฟล์ต้นฉบับหลายอัตราสุ่มและส่งออกที่ **48 kHz** โมเดลจะสร้างย่านเสียงที่ขาดขึ้นใหม่ จึงไม่รับประกันว่าจะตรงกับเสียงก่อนถูกบีบอัดหรือตัดความถี่

## ใช้บน Google Colab โดยไม่ต้องติดตั้งในเครื่อง

[![เปิด Colab ภาษาไทย](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Steper158X/audio_super_resolution/blob/main/AudioSR_Colab_TH.ipynb) · [Open English Colab](https://colab.research.google.com/github/Steper158X/audio_super_resolution/blob/main/AudioSR_Colab.ipynb)

เปิด [`AudioSR_Colab_TH.ipynb`](AudioSR_Colab_TH.ipynb) เลือก GPU ใน **Runtime → Change runtime type** แล้วรันเซลล์จากบนลงล่าง

1. **เตรียมระบบ** ดาวน์โหลดโปรเจกต์และติดตั้งแพ็กเกจ
2. **โหลดโมเดล** ดาวน์โหลดโมเดลประมาณ 6 GB หากยังไม่มีในแคช
3. **ประมวลผลเสียง** อัปโหลดไฟล์หนึ่งไฟล์หรือหลายไฟล์ ปรับค่า แล้วฟังและดูสเปกโตรแกรมเปรียบเทียบก่อนดาวน์โหลดผลลัพธ์
4. **เปิด Web UI** เป็นขั้นตอนเสริมที่ใช้โมเดลที่โหลดไว้แล้ว บน Colab ต้องเปิด `share_publicly` เองเพื่อสร้างลิงก์สาธารณะ `gradio.live` หากไม่ต้องการแชร์ ให้ใช้เซลล์ที่ 3

ในเซลล์แรก เปิด `save_to_drive` เพื่อเก็บผลลัพธ์ใน `MyDrive/AudioSR/output` และเปิด `cache_model_in_drive` เพื่อเก็บโมเดลไว้ใช้ในเซสชันถัดไป ไฟล์ใน `/content` จะหายเมื่อเซสชันสิ้นสุด

รันโน้ตบุ๊กด้วย Jupyter ในโฟลเดอร์โปรเจกต์ได้เช่นกัน ฟังก์ชันเชื่อม Google Drive และอัปโหลดไฟล์ในโน้ตบุ๊กใช้ได้เฉพาะบน Colab

### เลือก GPU อย่างไรให้คุ้ม

| ลักษณะงาน | คำแนะนำ |
|---|---|
| ใช้นาน ๆ ครั้ง หรืออยากลองก่อนจ่าย | เริ่มที่ **T4 ฟรี** ถ้ามีให้เลือก ตั้ง `precision=fp16`, `batch_size=1` ถ้า VRAM ไม่พอให้ลด `chunk_seconds` เป็น `5.12` |
| มี Pro อยู่แล้วและประมวลผลบ่อย | ลอง **L4** กับ `bf16` เป็นตัวแรก |
| ทำไฟล์จำนวนมากหรือต้องส่งงานเร็ว | พิจารณา **A100** ถ้ามี ส่วน **H100** เหมาะเมื่อเวลาที่ประหยัดได้คุ้มกับ Compute Units ที่ใช้เพิ่ม |

Colab ไม่รับประกันรุ่น GPU แม้สมัคร Pro และอัตราการใช้ Compute Units เปลี่ยนได้ ให้ลองไฟล์เดียวกันด้วยการตั้งค่าเดียวกัน แล้วเทียบเวลาที่ใช้และจำนวนหน่วยที่ถูกหักก่อนเลือก GPU

## สิ่งที่ต้องมี

| รายการ | ขั้นต่ำ | แนะนำ |
|---|---|---|
| ระบบปฏิบัติการ | Windows 10/11 64 บิต, Linux x86_64 หรือ macOS 12 ขึ้นไป (Apple Silicon) | Windows 11 หรือ Linux |
| Python | 3.10 ถึง 3.14 แบบ 64 บิต | 3.12 |
| GPU | ไม่จำเป็น แต่ใช้ CPU แล้วช้ากว่ามาก | NVIDIA GTX 10 ซีรีส์ขึ้นไป และ VRAM อย่างน้อย 8 GB หากมี 6 GB ให้ลอง `bf16` หรือ `fp16` ตามที่การ์ดรองรับ และตั้ง batch size เป็น 1 |
| ไดรเวอร์ NVIDIA | รุ่น 560 ขึ้นไป (RTX 50 ซีรีส์ใช้รุ่น 570 ขึ้นไป) | รุ่นล่าสุดจาก [nvidia.com/drivers](https://www.nvidia.com/drivers) |
| RAM | 16 GB | 32 GB |
| พื้นที่ว่าง | ประมาณ 12 GB สำหรับแพ็กเกจและโมเดล | SSD |
| อินเทอร์เน็ต | ใช้ติดตั้งแพ็กเกจและดาวน์โหลดโมเดลครั้งแรก | |
| FFmpeg | ใช้กับ M4A, AAC หรือวิดีโอ ไม่จำเป็นสำหรับ WAV, FLAC, OGG และ MP3 | |

ดาวน์โหลด [Python](https://www.python.org/downloads/) หากติดตั้งบน Windows ให้เลือก **Add python.exe to PATH** สำหรับ NVIDIA ให้อัปเดตไดรเวอร์ ไม่ต้องลง CUDA หรือ cuDNN แยก เพราะ PyTorch รุ่น CUDA มีไลบรารีที่จำเป็นมาให้แล้ว

หากต้องใช้ FFmpeg ให้รัน `winget install Gyan.FFmpeg` บน Windows, `sudo apt install ffmpeg` บน Ubuntu หรือ `brew install ffmpeg` บน macOS

## ติดตั้งในเครื่อง

### Windows

1. วางโปรเจกต์ในพาธสั้น ๆ เช่น `C:\AudioSR` เพื่อหลีกเลี่ยงปัญหาพาธยาวตอนติดตั้ง PyTorch หากย้ายมาจากเครื่องอื่น ไม่ต้องคัดลอก `.venv` ส่วน `output/` เป็นไฟล์ผลลัพธ์ ให้คัดลอกเฉพาะไฟล์ที่ต้องการเก็บ
2. ดับเบิลคลิก `install.bat` สคริปต์จะสร้าง `.venv` ติดตั้ง PyTorch กับ Web UI ตรวจว่าใช้ GPU ได้หรือไม่ และให้เลือกดาวน์โหลดโมเดลล่วงหน้า
3. ดับเบิลคลิก `run_ui.bat` เพื่อเปิด Web UI

ใช้ `install.bat --cpu` หากต้องการติดตั้ง PyTorch รุ่น CPU โดยเฉพาะ หากต้องการเลือกรุ่น PyTorch เอง ให้ตั้ง `TORCH_INDEX` ใน Command Prompt ก่อนรันสคริปต์ เช่น `set TORCH_INDEX=https://download.pytorch.org/whl/cu130` รัน `install.bat` ซ้ำได้โดยใช้สภาพแวดล้อมเดิม

### Linux และ macOS

```bash
chmod +x install.sh run_ui.sh
./install.sh
./run_ui.sh
```

บน Linux ให้เลือก PyTorch ให้ตรงกับ GPU ของเครื่อง หากใช้ Mac ที่เป็น Apple Silicon โปรแกรมรองรับการประมวลผลผ่าน MPS

### ติดตั้งเอง

```bash
python -m venv .venv
# Windows (Command Prompt): .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
# ตัวอย่างการติดตั้ง PyTorch สำหรับ Windows + NVIDIA
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[app]"
python -c "import torch; print(torch.cuda.is_available())"
```

ถ้าใช้ CPU, macOS หรือการ์ดที่ต้องใช้ CUDA รุ่นอื่น ให้เลือกคำสั่งจาก [pytorch.org](https://pytorch.org/get-started/locally/) แทนบรรทัดติดตั้ง `torch` ส่วนคำสั่งตรวจ CUDA ควรได้ `True` หากตั้งใจใช้ NVIDIA ผ่าน CUDA

โปรเจกต์ไม่กำหนด `torch` ใน `pyproject.toml` เพื่อให้เลือกแพ็กเกจได้ตรงกับเครื่อง ครั้งแรกที่ใช้โมเดล ระบบจะดาวน์โหลดไฟล์ประมาณ 6 GB จาก Hugging Face ไปยังแคช `~/.cache/huggingface` ตามค่าเริ่มต้น จากนั้นใช้ไฟล์ที่แคชไว้ได้โดยไม่ต้องดาวน์โหลดซ้ำ

### แก้ปัญหาเบื้องต้น

| อาการ | วิธีแก้ |
|---|---|
| สคริปต์หา Python ไม่เจอ | ติดตั้ง Python พร้อมเลือก **Add python.exe to PATH** แล้วเปิดหน้าต่างใหม่ก่อนรัน `install.bat` อีกครั้ง |
| ติดตั้งไม่ผ่านเพราะพาธยาว | ย้ายโปรเจกต์ไปที่ `C:\AudioSR` หรือ [เปิดการรองรับพาธยาวใน Windows](https://pip.pypa.io/warnings/enable-long-paths) |
| มีการ์ด NVIDIA แต่โปรแกรมแสดงว่าใช้ CPU | อัปเดตไดรเวอร์แล้วรัน `install.bat` อีกครั้ง |
| `CUDA out of memory` | ลด batch size เป็น 1 ลดความยาว chunk หรือเลือก `bf16` ถ้าการ์ดรองรับ สำหรับ GTX หรือ RTX 20 ซีรีส์ให้ลอง `fp16` |
| อ่าน M4A, AAC หรือวิดีโอไม่ได้ | ติดตั้ง FFmpeg ให้เรียกได้จาก `PATH` |
| ดาวน์โหลดโมเดลขาดช่วง | รันอีกครั้งเพื่อให้ตัวดาวน์โหลดทำงานต่อ |
| พอร์ต 7860 ถูกใช้อยู่ | ใช้ `run_ui.bat --port 7861` หรือ `python app.py --port 7861` |

## ใช้ผ่าน Web UI

เปิด `run_ui.bat` บน Windows, `./run_ui.sh` บน Linux/macOS หรือรันคำสั่งนี้หลังเปิด `.venv`

```bash
python app.py
```

ไปที่ <http://127.0.0.1:7860> อัปโหลดไฟล์หรือบันทึกเสียงจากไมค์ ปรับค่า แล้วกด **Start** หรือปุ่มเริ่มตามภาษาที่เลือก จากนั้นฟังผลลัพธ์ เทียบสเปกโตรแกรม และดาวน์โหลด WAV 24 บิตได้

- ปุ่ม **ⓘ** อธิบายตัวเลือกในแต่ละส่วน ปิดด้วยปุ่มปิด กด Esc หรือคลิกด้านนอก
- ปุ่ม **⚙️** มุมขวาบนใช้สลับภาษาอังกฤษกับภาษาไทย เบราว์เซอร์จะจำภาษาที่เลือก ข้อความของ UI อยู่ใน [`ui_text.py`](ui_text.py)
- โปรแกรมบันทึกผลอัตโนมัติใน `output/` ข้าง `app.py` เป็น `<ชื่อไฟล์>_SR48k.wav` หากชื่อซ้ำจะเติม `_2`, `_3` ตามลำดับ

Web UI ไม่เปิดให้ดาวน์โหลดไฟล์จากโฟลเดอร์เก็บผลลัพธ์โดยตรง แต่จะส่งสำเนาแยกของผลลัพธ์ที่เพิ่งสร้าง ไม่ควรเปิดแชร์สาธารณะเมื่อทำงานกับเสียงที่เป็นข้อมูลส่วนตัว

ตัวเลือกตอนเปิดโปรแกรม ได้แก่ `--port 7861`, `--device cpu`, `--no-browser` และ `--output-dir D:\my_results` ใช้ `--share` เฉพาะเมื่อพร้อมให้ผู้ที่มีลิงก์เข้าถึง UI ผ่านอินเทอร์เน็ต

## ใช้ผ่านบรรทัดคำสั่ง

```bash
# ไฟล์เดียว
python -m audio_sr input.wav -o output

# หลายไฟล์ โฟลเดอร์ หรือไฟล์รายการ
python -m audio_sr song.mp3 voice.flac my_folder/ -o output
python -m audio_sr -l batch.lst -o output

# ลดการใช้ VRAM หาก GPU รองรับ bf16
python -m audio_sr input.wav --precision bf16 --batch-size 1

# ระบุว่าต้นฉบับถูกตัดความถี่ที่ 16 kHz
python -m audio_sr input.mp3 --cutoff-hz 16000
```

เมื่อรันหลายไฟล์ในคำสั่งเดียว โปรแกรมตั้งชื่อผลลัพธ์ให้ต่างกันแม้ชื่อไฟล์ต้นฉบับซ้ำกัน ค่า batch size นับแยกตามช่วงและช่องเสียง ตั้ง `--batch-size 1` เพื่อประมวลผลสเตอริโอทีละช่อง

ดูตัวเลือกทั้งหมดด้วย `python -m audio_sr -h`

| ตัวเลือก | ค่าเริ่มต้น | ใช้ทำอะไร |
|---|---|---|
| `--model` | `basic` | เลือก `basic` สำหรับเสียงทั่วไป, `speech` สำหรับเสียงพูด หรือระบุพาธไฟล์ `.bin` |
| `--steps` | `50` | จำนวนขั้น DDIM |
| `-g` / `--guidance-scale` | `3.5` | กำหนดระดับ classifier-free guidance |
| `--seed` | `42` | ใช้ seed เดิมเพื่อทำซ้ำ หรือ `-1` เพื่อสุ่ม |
| `--chunk-seconds` / `--overlap-seconds` | `10.24` / `1.0` | ความยาวของช่วงประมวลผลและช่วงซ้อนทับ หน่วยเป็นวินาที |
| `--cutoff-hz` | อัตโนมัติ | จุดตัดของย่านเสียงต้นฉบับ หน่วยเป็น Hz |
| `--weights` | `raw` | ใช้ `ema` เพื่อเลือกน้ำหนัก EMA จากไฟล์โมเดล |
| `--precision` | `fp32` | เลือก `fp16` หรือ `bf16` สำหรับการคำนวณใน UNet |

## ใช้จาก Python

```python
from audio_sr import AudioSR

sr = AudioSR("basic")
sr.enhance_file("in.wav", "out.wav")

# audio เป็น NumPy array รูปทรง [จำนวนช่อง, จำนวนตัวอย่าง]
# sample_rate คืออัตราสุ่มของต้นฉบับ ผลลัพธ์มีอัตราสุ่ม 48 kHz
out = sr.enhance(audio, sample_rate)
```

## โปรแกรมประมวลผลเสียงอย่างไร

- **สเตอริโอและหลายช่อง** ประมวลผลทุกช่องโดยใช้ noise ชุดเดียวกันในแต่ละ chunk เพื่อช่วยรักษาตำแหน่งเสียงซ้ายขวา
- **ไฟล์ยาว** แบ่งเป็นช่วงซ้อนทับ ประมวลผลทีละ batch แล้วไล่ระดับเสียงตรงรอยต่อด้วย raised-cosine crossfade
- **ย่านความถี่** ประเมินจุดตัดจากทั้งไฟล์หนึ่งครั้ง ใช้เสียงต้นฉบับในย่านต่ำ และผสมย่านสูงที่โมเดลสร้างขึ้นเข้ามาเหนือจุดตัด
- **ระดับเสียง** คืนเกนของแต่ละช่วงและใช้ limiter ลดพีกที่อาจคลิป แทนการปรับพีกของทุกไฟล์ให้เท่ากัน

ถ้าผลจาก MP3 ฟังไม่ดี ให้ลองตั้ง `--cutoff-hz` ต่ำกว่าจุดตัดจริงเล็กน้อย หรือเปลี่ยน `--seed` แล้วฟังเทียบกัน

## โครงสร้างโปรเจกต์

| พาธ | หน้าที่ |
|---|---|
| `audio_sr/audio.py` | อ่านและเขียนไฟล์ เปลี่ยนอัตราสุ่ม และประมวลผลสัญญาณ |
| `audio_sr/pipeline.py` | แบ่งช่วง จัด batch ประมวลผลหลายช่อง และประกอบผลลัพธ์ |
| `audio_sr/cli.py` | อินเทอร์เฟซบรรทัดคำสั่ง |
| `audio_sr/models/` | UNet, VAE, vocoder และการโหลดโมเดล diffusion |
| `app.py`, `ui_text.py` | Web UI และข้อความภาษาอังกฤษกับภาษาไทย |
| `AudioSR_Colab_TH.ipynb`, `AudioSR_Colab.ipynb` | โน้ตบุ๊กภาษาไทยและอังกฤษสำหรับ Colab และ Jupyter |
| `tests/` | ชุดทดสอบด้วย `pytest` ไม่ต้องดาวน์โหลดโมเดล |

สัญญาอนุญาต [MIT](LICENSE)
