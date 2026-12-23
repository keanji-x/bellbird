#ifndef VK_ACE_DECODER_EXT_H
#define VK_ACE_DECODER_EXT_H

#include "vk_ace_decoder.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Optional incremental ABI extension (probed via dlsym; frozen vk_ace_decoder.h untouched). */
#define VK_ACE_DECODER_FRAMES_256 256u
#define VK_ACE_DECODER_LATENT_FLOATS_256 (VK_ACE_DECODER_FRAMES_256 * VK_ACE_DECODER_LATENT_DIM)
#define VK_ACE_DECODER_SPEC_FLOATS_256 8388608u /* 2 * 2 * 1024 * 2048 */

VK_ACE_EXPORT int32_t vk_ace_decoder_decode_256(
    VkAceDecoderHandle* handle, const float* latents, size_t latent_floats,
    float* spectrum_out, size_t spectrum_floats, char* err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* VK_ACE_DECODER_EXT_H */
