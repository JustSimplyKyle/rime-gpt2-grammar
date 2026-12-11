/* C ABI around Project Key's character-level GPT-2 sentence model, on one of two backends:
 *   projectkey  Project Key's own CPU code (core/engine/SentenceModel) on the PKSM file (sentence.bin)
 *   llama       llama.cpp on the GGUF tools/pksm2gguf.py makes (sentence.gguf), on any ggml device:
 *               Vulkan, SYCL, CUDA, ROCm, OpenVINO, Metal… or the CPU
 */
#ifndef PKSENTENCE_H_
#define PKSENTENCE_H_

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pk_model pk_model;

/* Opens a model. backend: "projectkey", "llama", or NULL/"" to choose by the file (GGUF → llama).
 * device (llama only): a ggml device name (Vulkan0, SYCL0, CUDA0, CPU…) or NULL/"auto": the first GPU, else
 * the first integrated GPU, else failure (on the CPU, the projectkey backend is faster). NULL on failure, with the reason in error[0..error_size) if given. */
pk_model* pk_open(const char* backend, const char* path, const char* device, char* error, size_t error_size);
/* pk_open(NULL, path, NULL, NULL, 0). */
pk_model* pk_load(const char* path);
void pk_free(pk_model* model);

/* Tokens the model reads at most, the start token included. */
int pk_context(const pk_model* model);
/* What runs the model, e.g. "Project Key CPU" or "llama.cpp on Vulkan0 (AMD Radeon RX 7900 XT)". */
const char* pk_describe(const pk_model* model);

/* log10 P(before + sentence, then its end) for each UTF-8 sentence, into out[0..n).
 *
 * `before` is the text already written (may be NULL). Like Project Key's Composer::setTextBefore, its last 62 Han
 * characters are kept, soft punctuation (，、「」…) is skipped and any other non-Han text marks a sentence break.
 * Its share of the score is the same for every sentence of one call, so only differences within a call matter.
 *
 * out[i] is NaN when sentence i is empty or has a character outside the model's vocabulary.
 * Returns how many sentences were scored, or -1 on bad arguments. */
int pk_score(pk_model* model, const char* before, const char* const* sentences, size_t n, double* out);

/* Between compositions: keeps the cache nodes the last call read and frees the rest. */
void pk_trim(pk_model* model);

/* llama backend: the ggml devices, one per line "name<TAB>type<TAB>description<TAB>memory", into buffer.
 * Returns the length the full text needs (without the NUL), or -1 without llama.cpp support. */
int pk_devices(char* buffer, size_t size);
/* llama backend: loads one more ggml backend library (libggml-openvino.so…) before pk_open. 0 on success. */
int pk_load_backend(const char* path);

#ifdef __cplusplus
}
#endif

#endif /* PKSENTENCE_H_ */
