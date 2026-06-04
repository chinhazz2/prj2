import gradio as gr
from pyannote.audio import Pipeline
import soundfile as sf
import torch
import warnings

# Suppress torchcodec/FFmpeg warning vì code đã dùng soundfile thay thế
warnings.filterwarnings("ignore", message="torchcodec is not installed correctly")

# 🔥 DÁN TOKEN CỦA BÁC VÀO ĐÂY
HUGGINGFACE_TOKEN = "DÁN TOKEN CỦA BẠN VÀO ĐÂY"

print("Đang khởi tạo cấu hình bypass hệ thống âm thanh...")

# Bộ não Pyannote 3.1
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    token=HUGGINGFACE_TOKEN
)


if torch.cuda.is_available():
    pipeline.to(torch.device("cuda"))
    print("🚀 Đang chạy bằng GPU!")
else:
    print("🐢 Đang chạy bằng CPU.")

def analyze_audio(audio_path):
    if audio_path is None:
        return "Vui lòng tải lên file âm thanh hoặc thu âm!"
    
    print(f"Đang bóc tách file: {audio_path}")
    
    try:
        # Dùng soundfile đọc trực tiếp PCM thô từ file (Né sạch 100% FFmpeg / TorchCodec)
        data, sample_rate = sf.read(audio_path)
        
        # Nếu là âm thanh Stereo (2 kênh), ép về Mono (1 kênh) cho chuẩn Diarization
        if len(data.shape) > 1:
            data = data.mean(axis=1)
            
        # Chuyển đổi mảng numpy sang PyTorch Tensor theo dạng (channels, time)
        waveform = torch.FloatTensor(data).unsqueeze(0)
        
        # Ép cấu trúc bộ nhớ In-memory Dict đúng chuẩn đề xuất của thông báo lỗi
        audio_in_memory = {
            "waveform": waveform,
            "sample_rate": sample_rate
        }
        
        # Kích nổ Pipeline nhận diện
        diarization_output = pipeline(audio_in_memory)
        
        # pyannote 3.1+ trả về DiarizeOutput thay vì Annotation trực tiếp
        # Cần truy cập qua .speaker_diarization để lấy đúng Annotation object
        if hasattr(diarization_output, 'speaker_diarization'):
            annotation = diarization_output.speaker_diarization
        elif hasattr(diarization_output, 'itertracks'):
            annotation = diarization_output  # Fallback cho phiên bản cũ
        else:
            raise ValueError(f"Không nhận ra kiểu output từ pipeline: {type(diarization_output)}")
        
        result = "📋 KẾT QUẢ PHÂN TÁCH NGƯỜI NÓI (DIARIZATION):\n=======================================\n"
        
        unique_speakers = set()
        segments_output = ""
        
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            unique_speakers.add(speaker)
            segments_output += f"⏳ [{turn.start:.1f}s - {turn.end:.1f}s] ->  {speaker}\n"
            
        result += f"👥 Phát hiện tổng số: {len(unique_speakers)} người nói khác nhau.\n\n"
        result += segments_output
        return result

    except Exception as e:
        return f"❌ Lỗi xử lý âm thanh: {str(e)}\nHãy chắc chắn file của bạn là định dạng WAV hoặc MP3 chuẩn."

# Giao diện Gradio
demo = gr.Interface(
    fn=analyze_audio,
    inputs=gr.Audio(
        sources=["microphone", "upload"],   # 🎙️ Thu âm trực tiếp HOẶC tải file lên
        type="filepath",
        label="🎙️ Thu âm trực tiếp hoặc tải lên file WAV/MP3"
    ),
    outputs=gr.Textbox(label="📋 Biên bản phân chia người nói", lines=20),
    title="🎤 Hệ thống Speaker Diarization",
    description=(
        "**Cách dùng:** Nhấn nút 🎙️ Record để thu âm trực tiếp từ microphone, "
        "hoặc nhấn Upload để tải lên file WAV/MP3. "
        "Sau đó nhấn **Submit** để phân tích."
    ),
    flagging_mode="never"  # Gradio 4+ dùng flagging_mode thay allow_flagging
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)