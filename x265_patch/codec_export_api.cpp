#include "framedata.h"
#include "frame.h"
#include "codec_export.h"

extern "C" int x265_codec_enable_export(x265_encoder* enc)
{
    if (!enc)
        return -1;
    static_cast<X265_NS::Encoder*>(enc)->m_codecExport = true;
    return 0;
}

extern "C" int x265_codec_get_export(x265_encoder* enc, CodecExportView* view)
{
    X265_NS::Frame* frame = static_cast<X265_NS::Encoder*>(enc)->m_exportedPic;
    if (!frame || !frame->m_encData->m_codecSubcost)
        return -1;
    X265_NS::FrameData* data = frame->m_encData;
    const X265_NS::Slice* slice = data->m_slice;
    int width = data->m_param->sourceWidth;
    int height = data->m_param->sourceHeight;
    int cols = (width + 7) / 8;
    for (uint32_t addr = 0; addr < slice->m_sps->numCUsInFrame; addr++)
    {
        const X265_NS::CUData* ctu = data->getPicCTU(addr);
        for (uint32_t part = 0; part < ctu->m_numPartitions; part++)
        {
            int x = ctu->m_cuPelX + X265_NS::g_zscanToPelX[part];
            int y = ctu->m_cuPelY + X265_NS::g_zscanToPelY[part];
            if (x >= width || y >= height)
                continue;
            int size = 1 << ctu->m_log2CUSize[part];
            int32_t* coding = data->m_codecCoding + (y / 8 * cols + x / 8) * 5;
            coding[0] = x / size * size;
            coding[1] = y / size * size;
            coding[2] = coding[3] = size;
            coding[4] = ctu->isIntra(part) ? 1 : ctu->isSkipped(part) ? 2 : 0;
            if (ctu->isIntra(part))
                continue;
            for (int list = 0; list < 2; list++)
            {
                if (!(ctu->m_interDir[part] & (1 << list)))
                    continue;
                int ref = ctu->m_refIdx[list][part];
                if (ref < 0 || ref >= slice->m_numRefIdx[list])
                    continue;
                float dx = ctu->m_mv[list][part].x / 4.0f;
                float dy = ctu->m_mv[list][part].y / 4.0f;
                float dt = slice->m_poc - slice->m_refPOCList[list][ref];
                float* cell = data->m_codecMotion + (y / 8 * cols + x / 8) * 8 + list * 4;
                float scale = fabsf(dt) > 1e-6f ? fabsf(dt) : 1.0f;
                float oldScale = fabsf(cell[2]) > 1e-6f ? fabsf(cell[2]) : 1.0f;
                if (!cell[3] || (dx * dx + dy * dy) / (scale * scale) >=
                                   (cell[0] * cell[0] + cell[1] * cell[1]) / (oldScale * oldScale))
                {
                    cell[0] = dx;
                    cell[1] = dy;
                    cell[2] = dt;
                    cell[3] = 1;
                }
            }
        }
    }
    view->width = width;
    view->height = height;
    view->ctuSize = data->m_param->maxCUSize;
    view->subcost = data->m_codecSubcost;
    view->ctuCost = data->m_codecCtuCost;
    view->coding = data->m_codecCoding;
    view->motion = data->m_codecMotion;
    return 0;
}
