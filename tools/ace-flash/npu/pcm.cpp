#include "synthesis.h"

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("Usage: pcm spectrum.f32 output.wav");
    std::vector<float> values(4 * steps * bins);
    std::ifstream in(argv[1], std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(float)) ||
        in.peek() != EOF ||
        !std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Invalid spectrum");
    write_stereo(argv[2], inverse_audio(values));
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
