#ifndef VK_ACE_DECODER_H
#define VK_ACE_DECODER_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#if defined(_WIN32)
#  define VK_ACE_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#  define VK_ACE_EXPORT __attribute__((visibility("default")))
#else
#  define VK_ACE_EXPORT
#endif
#define VK_ACE_DECODER_ABI_VERSION 1u
#define VK_ACE_OK 0
#define VK_ACE_ERR_INVALID (-1)
#define VK_ACE_ERR_UNSUP (-2)
#define VK_ACE_ERR_RUNTIME (-3)
#define VK_ACE_DECODER_FRAMES 128u
#define VK_ACE_DECODER_LATENT_DIM 128u
#define VK_ACE_DECODER_LATENT_FLOATS (VK_ACE_DECODER_FRAMES * VK_ACE_DECODER_LATENT_DIM)
#define VK_ACE_DECODER_SPEC_FLOATS 4194304u /* 2 * 2 * 512 * 2048 */
#define VK_ACE_DECODER_FRAMES_256 256u
#define VK_ACE_DECODER_LATENT_FLOATS_256 (VK_ACE_DECODER_FRAMES_256 * VK_ACE_DECODER_LATENT_DIM)
#define VK_ACE_DECODER_SPEC_FLOATS_256 8388608u /* 2 * 2 * 1024 * 2048 */
#define VK_ACE_MODE_FP32 0
#define VK_ACE_MODE_MIX 1
#define VK_ACE_MODE_FP16 2
typedef struct VkAceDecoderHandle VkAceDecoderHandle;
VK_ACE_EXPORT uint32_t vk_ace_decoder_abi_version(void);
VK_ACE_EXPORT VkAceDecoderHandle* vk_ace_decoder_open_memory(
    const uint8_t* blob, size_t blob_bytes, int32_t mode, char* err_buf, size_t err_cap);
VK_ACE_EXPORT int32_t vk_ace_decoder_decode_128(
    VkAceDecoderHandle* handle, const float* latents, size_t latent_floats,
    float* spectrum_out, size_t spectrum_floats, char* err_buf, size_t err_cap);
VK_ACE_EXPORT int32_t vk_ace_decoder_decode_256(
    VkAceDecoderHandle* handle, const float* latents, size_t latent_floats,
    float* spectrum_out, size_t spectrum_floats, char* err_buf, size_t err_cap);
VK_ACE_EXPORT void vk_ace_decoder_close(VkAceDecoderHandle* handle);
#ifdef __cplusplus
}
#endif
#endif /* VK_ACE_DECODER_H */
