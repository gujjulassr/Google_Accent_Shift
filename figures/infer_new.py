import IPython.display as ipd
import torch
from torch.utils.data import DataLoader

from utils.task import load_checkpoint
from utils.hparams import get_hparams_from_file
from data_utils import TextAudioSpeakerLoader, TextAudioSpeakerCollate
from model.models import SynthesizerTrn
from text.symbols import symbols
from text import tokenizer
from utils.task import load_vocab
import torchaudio


def get_text(text: str, hps) -> torch.LongTensor:
    vocab = load_vocab(hps.data.vocab_file)
    text_norm = tokenizer(text, vocab, hps.data.text_cleaners, language=hps.data.language)
    text_norm = torch.LongTensor(text_norm)
    return text_norm




model = "vctk_base"
# heckpoint = "/nlsasfs/home/nltm-st/srmurty/Multi_vits/vits2/datasets/vctk_base/logs/G_368000.pth"

hps = get_hparams_from_file(f"/raid/ai23mtech02001/vits_multi_dts/datasets/vctk_base/config.yaml")
filter_length = hps.data.n_mels if hps.data.use_mel else hps.data.n_fft // 2 + 1
segment_size = hps.train.segment_size // hps.data.hop_length
net_g = SynthesizerTrn(len(symbols), filter_length, segment_size, n_speakers=hps.data.n_speakers, **hps.model).cuda()
_ = net_g.eval()
_ = load_checkpoint(f"/raid/ai23mtech02001/vits_multi_dts/datasets/vctk_base/logs/G_90000.pth", net_g, None)


stn_tst = get_text("You can silence this warning by calling the following at the beginnign of your scripts", hps)
with torch.no_grad():
    x_tst = stn_tst.cuda().unsqueeze(0)
    x_tst_lengths = torch.LongTensor([stn_tst.size(0)]).cuda()
    sid = torch.LongTensor([2]).cuda()

    out = net_g.infer(x_tst, x_tst_lengths, sid=sid, noise_scale=0.667, noise_scale_w=0.8, length_scale=1)
    audio = out[0][0, 0].data.cpu().float().numpy()

# Convert numpy array to torch tensor and add batch/channel dimensions if needed
audio_tensor = torch.from_numpy(audio).unsqueeze(0)  # shape: (1, samples)
torchaudio.save("output_626.wav", audio_tensor, 22050)