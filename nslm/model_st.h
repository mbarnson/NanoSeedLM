// nslm/model_st.h - NanoSeedLM model folders: safetensors shards and model.safetensors.index.json.
//
// A logical tensor NAME.weight is stored as safetensors entries by encoding (lead = [slices] when slices > 1):
//   BF16     NAME.weight   BF16  lead + [rows, cols]   (any name; 1 x cols tensors are [cols])
//   Q8, Q4   NAME.weight   U32   lead + [rows, cols * bits / 32]   (MLX affine, group 64; the reader also takes Q4 group 32)
//            NAME.scales   BF16  lead + [rows, cols / group]
//            NAME.biases   BF16  lead + [rows, cols / group]
//            (a Q8 / Q4 tensor whose name does not end in .weight, as MLA's projections: codes as NAME, then
//            NAME.scales and NAME.biases)
//   SEED4    NAME.seeds    U16   [slices, rows, cols / 8]   (P = 3; lfsr.h)
//            NAME.nibbles  U16   [slices, rows, cols / 8]
//            NAME.exp_bias I32   [slices]
//   SEED4P4  NAME.seeds    U16   [slices, rows, cols / 8]   (P = 4; search4.h)
//            NAME.coefs    U16   [slices, rows, cols / 8]
//            NAME.exp_bias I32   [slices]
//            NAME.codes    U8    [slices, rows, cols / 16]   (4-bit exponent codes, low nibble first)
//   SEED6P8  as SEED4P4 with NAME.coefs U32 [slices, rows, cols / 8]   (P = 8; searchp.h)
//   MXFP4    NAME.weight       U8  [rows, cols / 2]    (E2M1 codes, the even element in the low nibble)
//            NAME.weight_scale U8  [rows, cols / 32]   (an E8M0 exponent for each 32 values: 2^(e - 127))
//            (Mistral Large 5's routed experts, plan nemochonk-nano)
//   TCQ      NAME.tcq_words  U32  [slices, rows, nslm_tq_row_words(cols, T, L, K)]   (trellis.h)
//            NAME.tcq_scales BF16 [slices, rows, ceil(cols / T)]
//            NAME.tcq_params I32  [4]: L, K, T, cols
//            NAME.tcq_err    F32  [2, slices]: each slice's relative error, plain and imatrix-weighted (not read)
// The writer pads each header so the data starts on a 16 KiB page and puts entries whose size is a page multiple
// first: those map into GPU buffers without a copy.
#pragma once
#include <stdint.h>

#include "format.h"

enum { NS_BF16 = 0, NS_SEED4 = 1, NS_Q8 = 2, NS_Q4 = 3, NS_SEED4P4 = 4, NS_SEED6P8 = 5 };   // = MF_* (engine/kernels_moe.metal)
#define NS_RAW 6   // writer only: a tensor copied as it is (ns_write_raw)
#define NS_SEEDS3 7   // reader only: a C = 12, P = 4 seed bank (ns_open_bank, nslm/moe.h); no pack or engine format yet
#define NS_TCQ 8      // reader only: trellis-coded rows (ns_open_bank, nslm/trellis.h); group = L | K << 8 | T << 16
#define NS_MXFP4 9    // reader only: MXFP4 rows, E2M1 codes and E8M0 scales (Mistral Large 5's experts)
#define NS_PAGE 16384

typedef struct {
    const uint8_t* p;      // data in the mapping
    uint64_t len;
    uint64_t off;          // file offset
    int shard;
} NsStream;

// Streams: BF16 0 values; Q8/Q4 0 packed words, 1 scales, 2 biases; SEED4 0 seeds, 1 nibble words, 2 exponent biases;
// SEED4P4 / SEED6P8 0 seeds, 1 coefficient words, 2 exponent biases, 3 exponent codes.
typedef struct {
    char name[96];
    int enc, slices, rows, cols;
    int group;             // Q8 / Q4: the affine group (64, or 32 for Q4); 0 for other encodings
    NsStream s[4];
} NsTensor;

typedef struct {
    StFile* sh;
    int nsh;
    NsTensor* t;
    int n;
} NsModel;

uint64_t ns_stream_len(int enc, int slices, int rows, int cols, int s);   // 0 = unused stream
// The shards of the folder's index (model.safetensors.index.json, else consolidated.safetensors.index.json), else its
// model*.safetensors, else its consolidated*.safetensors
int ns_open(NsModel* m, const char* dir, char* err, int errlen);
void ns_close(NsModel* m);
const NsTensor* ns_find(const NsModel* m, const char* name);
// The mapping that holds stream s can back a GPU buffer directly (page-aligned offset, padded length inside it).
int ns_mappable(const NsModel* m, const NsStream* s);

// Writer.  fill() is called once per stream, in tensor order and stream order 0..3.
typedef struct {
    const char* name;
    int enc, slices, rows, cols;
} NsSpec;
typedef struct {   // an NS_RAW tensor: copied as it is
    const char* dtype;
    int ndim;
    int64_t shape[8];
    uint64_t bytes;
} NsRaw;
typedef int (*NsFill)(void* ctx, int tensor, int stream, uint8_t* dst, uint64_t len);
// Shards of at most shard_bytes (a larger tensor gets its own shard) in dir, and the index.  meta: extra
// "__metadata__" string pairs as a JSON object body (e.g. "\"k\": \"v\""), or NULL.
int ns_write(const char* dir, const NsSpec* t, int n, uint64_t shard_bytes, const char* meta, NsFill fill, void* ctx,
             char* err, int errlen);
// ns_write with raw[i] describing each NS_RAW tensor t[i] (raw may be NULL when there is none).
int ns_write_raw(const char* dir, const NsSpec* t, const NsRaw* raw, int n, uint64_t shard_bytes, const char* meta, NsFill fill,
                 void* ctx, char* err, int errlen);
// One shard at path with every tensor of t (no index). 0, or -1 with err.
int ns_write_shard(const char* path, const NsSpec* t, const NsRaw* raw, int n, const char* meta, NsFill fill, void* ctx, char* err,
                   int errlen);
