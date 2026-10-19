#ifndef CODEC_X265_EXPORT_H
#define CODEC_X265_EXPORT_H
#include <stdint.h>
#include "x265.h"
struct CodecExportView {
    int width, height, ctuSize;
    const float* subcost;
    const int32_t* ctuCost;
    const int32_t* coding;
    const float* motion;
};
extern "C" int x265_codec_enable_export(x265_encoder* enc);
extern "C" int x265_codec_get_export(x265_encoder* enc, CodecExportView* view);
#endif
