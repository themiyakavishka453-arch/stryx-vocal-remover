// STRYX VOCAL REMOVER - Demucs (htdemucs) inference driver
//
// Uses sevagh/demucs.cpp (real Demucs v4 Hybrid Transformer inference in C++).
// Input:  16-bit PCM WAV, 44100 Hz, mono or stereo (we always feed 44100 Hz stereo from ffmpeg)
// Output: instrumental.wav (drums+bass+other) and vocals.wav, 16-bit PCM stereo 44100 Hz
//
// stdout protocol (parsed by the Node server):
//   PROGRESS <0..100> <message>
//   DONE
//   ERROR <message>

#include "dsp.hpp"
#include "model.hpp"
#include "tensor.hpp"

#include <Eigen/Core>
#include <Eigen/Dense>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace demucscpp;

static void emit_progress(float pct, const std::string &msg) {
    static std::chrono::steady_clock::time_point last_emit{};
    static int last_pct = -1;
    auto now = std::chrono::steady_clock::now();
    int ip = (int)pct;
    bool time_ok = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_emit).count() > 600;
    if (ip == last_pct && !time_ok) {
        return;
    }
    last_pct = ip;
    last_emit = now;
    std::cout << "PROGRESS " << pct << " " << msg << std::endl;
    std::cout.flush();
}

// Minimal WAV reader for 16-bit PCM (fmt 1) and 32-bit float (fmt 3).
struct WavData {
    int channels = 0;
    int sample_rate = 0;
    Eigen::MatrixXf audio; // 2 x N, normalized to [-1, 1]
    size_t input_samples = 0;
};

static inline float decode_sample(const unsigned char *p, bool is_pcm16);

static bool read_wav(const std::string &path, WavData &out, std::string &err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open input wav";
        return false;
    }
    char riff[12];
    f.read(riff, 12);
    if (!f || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) {
        err = "input is not a RIFF/WAVE file";
        return false;
    }
    int fmt_tag = 0, channels = 0, sample_rate = 0, bits = 0;
    bool have_fmt = false;
    std::vector<char> data;
    while (f) {
        char id[4];
        uint32_t size = 0;
        f.read(id, 4);
        f.read(reinterpret_cast<char *>(&size), 4);
        if (!f) break;
        if (std::memcmp(id, "fmt ", 4) == 0) {
            uint16_t tag16 = 0, ch16 = 0, align = 0, bps16 = 0, cb = 0;
            uint32_t sr = 0, brate = 0;
            f.read(reinterpret_cast<char *>(&tag16), 2);
            f.read(reinterpret_cast<char *>(&ch16), 2);
            f.read(reinterpret_cast<char *>(&sr), 4);
            f.read(reinterpret_cast<char *>(&brate), 4);
            f.read(reinterpret_cast<char *>(&align), 2);
            f.read(reinterpret_cast<char *>(&bps16), 2);
            fmt_tag = tag16;
            channels = ch16;
            sample_rate = (int)sr;
            bits = bps16;
            if (tag16 == 0xFFFE && size >= 40) {
                // WAVE_FORMAT_EXTENSIBLE: valid bits + channel mask + subformat GUID
                f.read(reinterpret_cast<char *>(&cb), 2);
                uint16_t valid = 0;
                f.read(reinterpret_cast<char *>(&valid), 2);
                uint32_t mask = 0;
                f.read(reinterpret_cast<char *>(&mask), 4);
                char guid[16];
                f.read(guid, 16);
                // first two bytes of GUID subformat are the actual format tag
                fmt_tag = (uint8_t)guid[0] | ((uint8_t)guid[1] << 8);
                if (size > 40) f.seekg(size - 40, std::ios::cur);
            } else if (size > 16) {
                f.seekg(size - 16, std::ios::cur);
            }
            have_fmt = true;
        } else if (std::memcmp(id, "data", 4) == 0) {
            if (!have_fmt) {
                err = "wav data chunk before fmt chunk";
                return false;
            }
            data.resize(size);
            f.read(data.data(), size);
            if (!f) {
                err = "truncated wav data chunk";
                return false;
            }
            break;
        } else {
            f.seekg(size + (size & 1), std::ios::cur);
        }
    }
    if (!have_fmt || data.empty()) {
        err = "wav missing fmt or data chunk";
        return false;
    }
    if (channels != 1 && channels != 2) {
        err = "wav must be mono or stereo";
        return false;
    }
    if (sample_rate != SUPPORTED_SAMPLE_RATE) {
        err = "wav must be 44100 Hz";
        return false;
    }
    bool is_pcm16 = (fmt_tag == 1 && bits == 16);
    bool is_float32 = (fmt_tag == 3 && bits == 32);
    if (!is_pcm16 && !is_float32) {
        err = "wav must be 16-bit PCM or 32-bit float";
        return false;
    }
    size_t bytes_per_sample = bits / 8;
    size_t frame_bytes = bytes_per_sample * (size_t)channels;
    size_t frames = data.size() / frame_bytes;
    out.channels = channels;
    out.sample_rate = sample_rate;
    out.input_samples = frames;
    out.audio.resize(2, (Eigen::Index)frames);
    const unsigned char *raw = reinterpret_cast<const unsigned char *>(data.data());
    for (size_t i = 0; i < frames; ++i) {
        float l, r;
        if (channels == 2) {
            l = decode_sample(raw + i * frame_bytes, is_pcm16);
            r = decode_sample(raw + i * frame_bytes + bytes_per_sample, is_pcm16);
        } else {
            l = decode_sample(raw + i * frame_bytes, is_pcm16);
            r = l;
        }
        out.audio(0, (Eigen::Index)i) = l;
        out.audio(1, (Eigen::Index)i) = r;
    }
    return true;
}

static inline float decode_sample(const unsigned char *p, bool is_pcm16) {
    if (is_pcm16) {
        int16_t v = (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
        return (float)v / 32768.0f;
    }
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(float));
    if (!(v == v)) v = 0.0f; // NaN guard
    return v;
}

static bool write_wav16(const std::string &path, const Eigen::MatrixXf &audio, std::string &err) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open output wav for writing";
        return false;
    }
    Eigen::Index n = audio.cols();
    uint32_t data_bytes = (uint32_t)(n * 4); // 2 ch * 2 bytes
    uint32_t riff_size = 36 + data_bytes;
    f.write("RIFF", 4);
    f.write(reinterpret_cast<const char *>(&riff_size), 4);
    f.write("WAVE", 4);
    f.write("fmt ", 4);
    uint32_t fmt_size = 16;
    f.write(reinterpret_cast<const char *>(&fmt_size), 4);
    uint16_t tag = 1, ch = 2;
    uint32_t sr = 44100, brate = 44100 * 4;
    uint16_t align = 4, bits = 16;
    f.write(reinterpret_cast<const char *>(&tag), 2);
    f.write(reinterpret_cast<const char *>(&ch), 2);
    f.write(reinterpret_cast<const char *>(&sr), 4);
    f.write(reinterpret_cast<const char *>(&brate), 4);
    f.write(reinterpret_cast<const char *>(&align), 2);
    f.write(reinterpret_cast<const char *>(&bits), 2);
    f.write("data", 4);
    f.write(reinterpret_cast<const char *>(&data_bytes), 4);
    std::vector<int16_t> buf((size_t)n * 2);
    for (Eigen::Index i = 0; i < n; ++i) {
        float l = audio(0, i);
        float r = audio(1, i);
        if (l > 1.0f) l = 1.0f;
        if (l < -1.0f) l = -1.0f;
        if (r > 1.0f) r = 1.0f;
        if (r < -1.0f) r = -1.0f;
        buf[(size_t)i * 2] = (int16_t)(l * 32767.0f);
        buf[(size_t)i * 2 + 1] = (int16_t)(r * 32767.0f);
    }
    f.write(reinterpret_cast<const char *>(buf.data()), (std::streamsize)(buf.size() * 2));
    f.flush();
    if (!f) {
        err = "failed writing output wav";
        return false;
    }
    return true;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        std::cerr << "ERROR usage: engine <model.bin> <input.wav> <out_dir>" << std::endl;
        return 2;
    }
    std::string model_file = argv[1];
    std::string wav_file = argv[2];
    std::string out_dir = argv[3];
    try {
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);

        WavData wav;
        std::string err;
        emit_progress(1.0f, "Reading audio");
        if (!read_wav(wav_file, wav, err)) {
            std::cout << "ERROR " << err << std::endl;
            return 1;
        }
        std::cout << "INFO input_samples " << wav.input_samples << std::endl;

        struct demucs_model model {};
        emit_progress(3.0f, "Loading Demucs model");
        if (!load_demucs_model(model_file, &model)) {
            std::cout << "ERROR failed to load Demucs model weights" << std::endl;
            return 3;
        }
        emit_progress(5.0f, "Running Demucs neural separation");

        demucscpp::ProgressCallback cb = [](float p, const std::string &msg) {
            emit_progress(5.0f + p * 90.0f, msg.empty() ? "Separating stems" : msg);
        };

        Eigen::Tensor3dXf out_targets = demucs_inference(model, wav.audio, cb);
        // release the input matrix now that inference is finished
        wav.audio.resize(0, 0);

        emit_progress(96.0f, "Writing separated tracks");
        Eigen::Index n = out_targets.dimension(2);
        Eigen::MatrixXf instrumental(2, n);
        Eigen::MatrixXf vocals(2, n);
        for (Eigen::Index c = 0; c < 2; ++c) {
            for (Eigen::Index i = 0; i < n; ++i) {
                // target 0=drums, 1=bass, 2=other, 3=vocals
                instrumental(c, i) = out_targets(0, c, i) + out_targets(1, c, i) + out_targets(2, c, i);
                vocals(c, i) = out_targets(3, c, i);
            }
        }
        if (!write_wav16(out_dir + "/instrumental.wav", instrumental, err)) {
            std::cout << "ERROR " << err << std::endl;
            return 4;
        }
        if (!write_wav16(out_dir + "/vocals.wav", vocals, err)) {
            std::cout << "ERROR " << err << std::endl;
            return 4;
        }
        std::cout << "INFO output_samples " << n << std::endl;
        emit_progress(100.0f, "Separation complete");
        std::cout << "DONE" << std::endl;
        std::cout.flush();
        return 0;
    } catch (const std::exception &e) {
        std::cout << "ERROR exception: " << e.what() << std::endl;
        return 5;
    } catch (...) {
        std::cout << "ERROR unknown engine error" << std::endl;
        return 5;
    }
}
